# Qwen3.8-27B DFlash2 cohost bundle

How `raahemnabeel/cohost-qwen38-27b-dflash-qwen3vl` is built (docs/LOG.md 2026-12-15). Not part of ttdr.

1. **Base image** (`Dockerfile`): `moconnor/qwen3.8-27b-QB2` (TTNN 0.81.1, DFlash2) installed by its own
   `install.sh` into `/opt/qwen38`, SFPI 7.89.0 (checksum-pinned), the compiler's runtime libraries, and
   `patch_plugin.py`, which lets tt-cohost's `RemoteExecutor` (a `UniProcExecutor` subclass) pass the TT
   plugin's block-output check. Stage the bundle files (no venv) into `bundle/` next to the Dockerfile, then
   `docker build -t tt-model/qwen3.8-27b-qb2-dflash:<id> .` and put that tag in `tt-model.yaml`.
2. **Member code** (`runtime.code` root, `../member-src`): `cohost_qwen3vl` and `models/autoports/qwen_qwen3_vl_*`
   from the Qwen3-VL cohost image, plus the tt-metal helpers they import (`models/common`, `models/tt_dit/utils`,
   `models/ttt_compat`, `models/tt_transformers`, `tt_py_test_utils_common`) copied from the
   `raahemnabeel/qwen3-vl-embedding-8b` image, and `ttdr_qwen38_fit.py` from here. The published bundle's `code/`
   holds exactly this tree.
3. **Fit** (`ttdr_qwen38_fit.py`, the LLM member's `preload`): no program compiled after trace capture. The drafter's
   prompt fill keeps its bucket shape (padding rows to the scratch block) and KV block zero/copy id lists are padded
   to powers of two and built during warmup.
4. `tt-model package --container tt-model.yaml --out out`, serve it, check, then `tt-model push out/<name>`.

Checks: `greedy.py` (greedy answers over 9 prompt lengths, plus a mixed-length sweep), `vprobe.py` (embedder and
reranker on page images), `bench.py` (decode speed), with the smoke and cohost probes used for the other bundles.
