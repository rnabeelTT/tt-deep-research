"""Cohost fit for the qwen3.8-27b-QB2 DFlash2 bundle: no program compiled after trace capture.

tt-cohost `preload` hook (`ttdr_qwen38_fit:apply`), called in the LLM member's env before it is built.
Two serving paths built programs whose shapes depend on the request, so they compiled after capture
(each one can corrupt a parked trace of another member):

1. DFlash2DrafterTP.fill_context sliced a prompt chunk's K/V to its valid rows (whole blocks) before
   paged_fill_cache: a new program pair per (bucket, valid blocks). Here the chunk keeps its bucket
   shape and the page table's padding entries point at the drafter's scratch block, which the bundle
   already uses as the sink for invalid rows. The real blocks get the same bytes as before.
2. Qwen36Model.zero_state_blocks ran kv_block_zero over exactly the ids given: a new program per id
   count. Here the ids are padded to a power of two (repeating the last id: zeroing is idempotent) in
   chunks of at most ZERO_MAX, and every such size is built during the compile warmup.
3. Qwen36Model.copy_prefix_blocks (overlay: kv_block_copy over src/dst pairs) likewise built a program per pair
   count. The pairs are padded the same way by repeating the last pair (the same bytes to the same block).
"""

import os

ZERO_MAX = int(os.environ.get("TTDR_ZERO_MAX", "512"))
_SIZES = [1 << i for i in range(ZERO_MAX.bit_length()) if (1 << i) <= ZERO_MAX]


def _padded(ids):
    for i in range(0, len(ids), ZERO_MAX):
        part = ids[i:i + ZERO_MAX]
        n = next(s for s in _SIZES if s >= len(part))
        yield part + [part[-1]] * (n - len(part))


def apply():
    import torch
    import ttnn
    from loguru import logger
    from qwen38 import dflash2_tp, model as qmodel, qwen36_vllm
    from qwen38.attention.rope_tp import apply_partial_rope_prefill

    Drafter = dflash2_tp.DFlash2DrafterTP
    HD = dflash2_tp.HD

    def fill_context(self, taps_dev, chunk_start, phys=0, valid_len=None, *, user=None):
        assert self.kv is not None
        if user is not None:
            phys = user
        phys = int(phys)
        assert 0 <= phys < self.n_slots, f"slot {phys} of {self.n_slots}"
        S = taps_dev[0].shape[-2]
        bs = self.block_size
        assert S % bs == 0 and chunk_start % bs == 0
        nblk_tab = int(self.phys_tables.shape[-1])
        n_valid = S if valid_len is None else min(S, int(valid_len))
        nblk = -(-n_valid // bs)
        blk0 = chunk_start // bs
        if self.ring:
            assert nblk <= nblk_tab, f"a {nblk}-block chunk does not fit the {nblk_tab}-block ring"
            ids = [(blk0 + i) % nblk_tab for i in range(nblk)]
            tab = self.phys_tables[phys, ids].reshape(1, nblk)
        else:
            nblk = min(nblk, nblk_tab - blk0)
            tab = self.phys_tables[phys : phys + 1, blk0 : blk0 + nblk]
        assert nblk > 0
        width = S // bs   # the bucket's own table width: rows past the valid blocks go to the scratch block
        if width > nblk:
            tab = torch.cat([tab, torch.full((1, width - nblk), self.scratch_block, dtype=tab.dtype)], dim=1)
        hctx = self._hctx(taps_dev, S)
        cos, sin = dflash2_tp.rope_tables(self.theta, torch.arange(chunk_start, chunk_start + S))
        cos = self._dev(cos.reshape(1, 1, S, HD))
        sin = self._dev(sin.reshape(1, 1, S, HD))
        chunk_pt = self._rm(tab.contiguous())
        for li, lw in enumerate(self.layers):
            kc, vc = self.kv[li]
            k, v = self._ctx_kv(hctx, lw, S)
            kt = ttnn.transpose(k, 1, 2)
            ttnn.deallocate(k)
            k = apply_partial_rope_prefill(kt, cos, sin, self.NKVl, HD)
            ttnn.deallocate(kt)
            vt = ttnn.transpose(v, 1, 2)
            ttnn.deallocate(v)
            v = vt
            if k.dtype != self.kv_dtype:
                k = ttnn.typecast(k, self.kv_dtype)
                v = ttnn.typecast(v, self.kv_dtype)
            ttnn.experimental.paged_fill_cache(kc, k, chunk_pt, batch_idx=0)
            ttnn.experimental.paged_fill_cache(vc, v, chunk_pt, batch_idx=0)
            ttnn.deallocate(k)
            ttnn.deallocate(v)
        for t in (hctx, chunk_pt, cos, sin):
            ttnn.deallocate(t)

    Drafter.fill_context = fill_context

    Model = qmodel.Qwen36Model
    zero_orig = Model.zero_state_blocks

    def zero_state_blocks(self, block_ids):
        ids = [int(b) for b in block_ids]
        if not ids:
            return
        for part in _padded(ids):
            zero_orig(self, part)

    Model.zero_state_blocks = zero_state_blocks

    copy_orig = Model.copy_prefix_blocks

    def _kv_copy(m, pairs):
        from qwen38_v6_ops import kv_block_copy
        ids = m._overlay_ids([b for pair in pairs for b in pair])
        kv_block_copy(m._overlay_caches, ids, kernel_pages_per_block=m._overlay_kpb)
        ttnn.deallocate(ids)

    def copy_prefix_blocks(self, pairs):
        pairs = [(int(a), int(b)) for a, b in pairs]
        if self._overlay is None or not pairs:
            return copy_orig(self, pairs)
        if any(a == b for a, b in pairs) or len({b for _, b in pairs}) != len(pairs) or (
            {a for a, _ in pairs} & {b for _, b in pairs}
        ):
            raise ValueError(f"copy_prefix_blocks: overlay copies need distinct dsts that are no pair's src: {pairs}")
        for part in _padded(pairs):
            _kv_copy(self, part)

    Model.copy_prefix_blocks = copy_prefix_blocks

    Gen = qwen36_vllm.Qwen36ForCausalLM
    warm_orig = Gen.warmup_model_decode

    def warmup_model_decode(self, *args, **kwargs):
        if not kwargs.get("enable_trace") and not getattr(self, "_ttdr_zero_warmed", False):
            m = self.model[0]
            if getattr(m, "_overlay", None) is not None:
                for n in _SIZES:
                    zero_orig(m, [0] * n)   # no request holds a block yet
                    _kv_copy(m, [(0, 1)] * n)
                ttnn.synchronize_device(m.mesh_device)
                logger.info(f"ttdr fit: kv_block_zero and kv_block_copy built for {len(_SIZES)} id counts (1..{ZERO_MAX})")
            self._ttdr_zero_warmed = True
        return warm_orig(self, *args, **kwargs)

    Gen.warmup_model_decode = warmup_model_decode
    logger.info("ttdr fit: drafter fill_context keeps bucket shapes; kv_block_zero ids padded to powers of two")
