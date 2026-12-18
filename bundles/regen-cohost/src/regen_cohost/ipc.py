"""IPC client for the bare-metal tt-lab Qwen3-VL cohost Unix domain socket."""

from __future__ import annotations

import json
import os
import socket
import struct
import threading
from typing import Callable, Iterable, List, Sequence, Tuple

import numpy as np

IPC_MAGIC = 0x5133564C  # "Q3VL"
OP_EMBED = 1
OP_RERANK = 2
OP_PING = 3

IMAGE_TOKEN_ID = 151655
VIDEO_TOKEN_ID = 151656

# Keep each IPC batch <= 2048 tokens so the 4-chip fused resident-hidden path stays active
# and the LLM's interleaved decode stays responsive.
MAX_TOKENS_PER_IPC = int(os.environ.get("COHOST_MAX_TOKENS_PER_IPC", "2048"))
MAX_BATCH_PER_IPC = int(os.environ.get("COHOST_MAX_BATCH_PER_IPC", "64"))
DEFAULT_SOCK_PATH = os.environ.get("COHOST_SOCK", "/tmp/regen-cohost.sock")


class CohostIpcError(RuntimeError):
    """Raised when the bare-metal cohost socket returns an error or disconnects."""


class Cancelled(CohostIpcError):
    """The caller went away, so the request's remaining batches were not run."""


def _never() -> bool:
    return False


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = sock.recv_into(view[got:])
        if chunk == 0:
            raise CohostIpcError(f"cohost IPC closed unexpectedly after {got}/{n} bytes")
        got += chunk
    return bytes(buf)


def _pack_batch(items: Sequence[object]) -> bytes:
    """Pack a batch of PairInputs into the Q3VL binary IPC payload."""
    seq_lens: List[int] = []
    all_ids: List[np.ndarray] = []
    all_p0: List[np.ndarray] = []
    all_p1: List[np.ndarray] = []
    all_p2: List[np.ndarray] = []
    all_vis: List[np.ndarray] = []
    frames: List[Tuple[int, int, bytes]] = []
    vis_row_cursor = 0

    for item in items:
        ids = item.input_ids.detach().cpu().numpy().astype("<i4", copy=False)
        pos = item.position_ids.detach().cpu().numpy().astype("<i4", copy=False)
        if pos.shape != (3, len(ids)):
            raise CohostIpcError(f"unexpected position_ids shape {pos.shape} for T={len(ids)}")

        seq_lens.append(len(ids))
        all_ids.append(ids)
        all_p0.append(pos[0])
        all_p1.append(pos[1])
        all_p2.append(pos[2])

        vis_idx = np.full(len(ids), -1, dtype="<i4")

        img_rows: List[int] = []
        if getattr(item, "pixel_values", None) is not None and getattr(item, "image_grid_thw", None) is not None:
            pv = item.pixel_values.detach().cpu().float().numpy().astype("<f4", copy=False)
            grid = item.image_grid_thw.detach().cpu().numpy()
            patch_cursor = 0
            for t, h, w in grid:
                t_i, h_i, w_i = int(t), int(h), int(w)
                np_frame = h_i * w_i
                n_merged = (h_i // 2) * (w_i // 2)
                for _ in range(t_i):
                    frame_pv = np.ascontiguousarray(pv[patch_cursor : patch_cursor + np_frame], dtype="<f4")
                    if frame_pv.shape != (np_frame, 1536):
                        raise CohostIpcError(f"unexpected image frame shape {frame_pv.shape}, expected ({np_frame}, 1536)")
                    frames.append((h_i, w_i, frame_pv.tobytes()))
                    img_rows.extend(range(vis_row_cursor, vis_row_cursor + n_merged))
                    vis_row_cursor += n_merged
                    patch_cursor += np_frame

        vid_rows: List[int] = []
        if getattr(item, "pixel_values_videos", None) is not None and getattr(item, "video_grid_thw", None) is not None:
            pv = item.pixel_values_videos.detach().cpu().float().numpy().astype("<f4", copy=False)
            grid = item.video_grid_thw.detach().cpu().numpy()
            patch_cursor = 0
            for t, h, w in grid:
                t_i, h_i, w_i = int(t), int(h), int(w)
                np_frame = h_i * w_i
                n_merged = (h_i // 2) * (w_i // 2)
                for _ in range(t_i):
                    frame_pv = np.ascontiguousarray(pv[patch_cursor : patch_cursor + np_frame], dtype="<f4")
                    if frame_pv.shape != (np_frame, 1536):
                        raise CohostIpcError(f"unexpected video frame shape {frame_pv.shape}, expected ({np_frame}, 1536)")
                    frames.append((h_i, w_i, frame_pv.tobytes()))
                    vid_rows.extend(range(vis_row_cursor, vis_row_cursor + n_merged))
                    vis_row_cursor += n_merged
                    patch_cursor += np_frame

        if img_rows:
            img_pos = np.flatnonzero(ids == IMAGE_TOKEN_ID)
            if len(img_pos) != len(img_rows):
                raise CohostIpcError(f"image token mismatch: {len(img_pos)} tokens vs {len(img_rows)} merged patches")
            vis_idx[img_pos] = np.asarray(img_rows, dtype="<i4")

        if vid_rows:
            vid_pos = np.flatnonzero(ids == VIDEO_TOKEN_ID)
            if len(vid_pos) != len(vid_rows):
                raise CohostIpcError(f"video token mismatch: {len(vid_pos)} tokens vs {len(vid_rows)} merged patches")
            vis_idx[vid_pos] = np.asarray(vid_rows, dtype="<i4")

        all_vis.append(vis_idx)

    B = len(seq_lens)
    T = sum(seq_lens)
    F = len(frames)

    parts = [
        struct.pack("<IIII", B, T, F, 0),
        np.asarray(seq_lens, dtype="<u4").tobytes(),
        np.concatenate(all_ids).astype("<i4", copy=False).tobytes(),
        np.concatenate(all_p0).astype("<i4", copy=False).tobytes(),
        np.concatenate(all_p1).astype("<i4", copy=False).tobytes(),
        np.concatenate(all_p2).astype("<i4", copy=False).tobytes(),
        np.concatenate(all_vis).astype("<i4", copy=False).tobytes(),
    ]
    for h_i, w_i, raw in frames:
        parts.append(struct.pack("<II", h_i, w_i))
        parts.append(raw)
    return b"".join(parts)


def _chunk_by_tokens(items: Sequence[object], max_tokens: int = MAX_TOKENS_PER_IPC, max_batch: int = MAX_BATCH_PER_IPC) -> Iterable[Sequence[object]]:
    """Group items into contiguous chunks with sum(length) <= max_tokens (single long items run solo)."""
    chunk: List[object] = []
    toks = 0
    for item in items:
        n = int(item.length)
        if chunk and (toks + n > max_tokens or len(chunk) >= max_batch):
            yield chunk
            chunk = [item]
            toks = n
        else:
            chunk.append(item)
            toks += n
    if chunk:
        yield chunk


class CohostIpcClient:
    """Thread-safe client for tt-lab's Q3VL Unix domain socket."""

    def __init__(self, sock_path: str = DEFAULT_SOCK_PATH, timeout_s: float = 300.0):
        self.sock_path = sock_path
        self.timeout_s = timeout_s
        self._lock = threading.Lock()

    def _call(self, op: int, payload: bytes = b"") -> Tuple[bytes, int]:
        hdr = struct.pack("<IIII", IPC_MAGIC, op, len(payload), 0)
        with self._lock:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(self.timeout_s)
            try:
                sock.connect(self.sock_path)
                sock.sendall(hdr)
                if payload:
                    sock.sendall(payload)
                resp_hdr = _recv_exact(sock, 16)
                magic, status, resp_len, elapsed_us = struct.unpack("<IIII", resp_hdr)
                if magic != IPC_MAGIC:
                    raise CohostIpcError(f"bad IPC magic 0x{magic:08x}")
                body = _recv_exact(sock, resp_len) if resp_len > 0 else b""
                if status != 0:
                    msg = body.decode("utf-8", errors="replace") if body else f"status={status}"
                    raise CohostIpcError(f"tt-lab cohost error (op={op}, status={status}): {msg}")
                return body, elapsed_us
            except OSError as exc:
                raise CohostIpcError(f"cohost IPC failed on {self.sock_path}: {exc}") from exc
            finally:
                sock.close()

    def ping(self) -> dict:
        body, elapsed_us = self._call(OP_PING)
        data = json.loads(body.decode("utf-8"))
        data["ping_us"] = elapsed_us
        return data

    def embed(self, items: Sequence[object], cancelled: Callable[[], bool] = _never) -> Tuple[np.ndarray, int]:
        """Run Qwen3-VL-Embedding-8B over PairInputs; returns ([N, 4096] float32, total_elapsed_us)."""
        if not items:
            return np.zeros((0, 4096), dtype=np.float32), 0
        outs: List[np.ndarray] = []
        total_us = 0
        for chunk in _chunk_by_tokens(items):
            if cancelled():
                raise Cancelled("embed request abandoned by its caller")
            payload = _pack_batch(chunk)
            body, elapsed_us = self._call(OP_EMBED, payload)
            arr = np.frombuffer(body, dtype="<f4").copy().reshape(len(chunk), 4096)
            outs.append(arr)
            total_us += elapsed_us
        return np.concatenate(outs, axis=0), total_us

    def rerank(self, items: Sequence[object], cancelled: Callable[[], bool] = _never) -> Tuple[List[float], int]:
        """Run Qwen3-VL-Reranker-8B over PairInputs; returns (raw yes-no logits, total_elapsed_us)."""
        if not items:
            return [], 0
        scores: List[float] = []
        total_us = 0
        for chunk in _chunk_by_tokens(items):
            if cancelled():
                raise Cancelled("rerank request abandoned by its caller")
            payload = _pack_batch(chunk)
            body, elapsed_us = self._call(OP_RERANK, payload)
            arr = np.frombuffer(body, dtype="<f4")
            scores.extend(float(x) for x in arr)
            total_us += elapsed_us
        return scores, total_us
