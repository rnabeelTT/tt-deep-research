"""Standalone input formatting for Qwen3-VL-Embedding-8B and Qwen3-VL-Reranker-8B."""

from __future__ import annotations

import os
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import torch
from PIL import Image

MAX_LENGTH_EMBED = 8192
MAX_LENGTH_RERANK = 10240
IMAGE_FACTOR = 32
MIN_PIXELS = 4 * IMAGE_FACTOR * IMAGE_FACTOR
MAX_PIXELS = 1800 * IMAGE_FACTOR * IMAGE_FACTOR
FPS = 1.0
MAX_FRAMES = 64
NUM_FRAMES = 64
FRAME_MAX_PIXELS = 768 * IMAGE_FACTOR * IMAGE_FACTOR
MAX_TOTAL_PIXELS = 10 * FRAME_MAX_PIXELS

DEFAULT_EMBED_INSTRUCTION = "Represent the user's input."
DEFAULT_RERANK_INSTRUCTION = "Given a search query, retrieve relevant candidates that answer the query."
SYSTEM_PROMPT_RERANK = (
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    'Note that the answer can only be "yes" or "no".'
)

MAX_VIDEO_SECONDS = float(os.environ.get("QWEN3VL_RERANKER_MAX_VIDEO_SECONDS", "1800"))


@dataclass
class PairInputs:
    """One formatted sequence (embedding input or rerank query+document pair)."""

    input_ids: torch.Tensor  # [T] int64
    position_ids: Optional[torch.Tensor]  # [3, T] int64 (MRoPE t/h/w)
    pixel_values: Optional[torch.Tensor] = None
    image_grid_thw: Optional[torch.Tensor] = None
    pixel_values_videos: Optional[torch.Tensor] = None
    video_grid_thw: Optional[torch.Tensor] = None
    mm_token_type_ids: Optional[torch.Tensor] = None
    extra: dict = field(default_factory=dict)

    @property
    def length(self) -> int:
        return int(self.input_ids.shape[-1])

    @property
    def has_vision(self) -> bool:
        return self.pixel_values is not None or self.pixel_values_videos is not None


def _read_video_pyav(ele: dict):
    import av
    from qwen_vl_utils import vision_process as vp

    path = ele["video"]
    path = path[7:] if path.startswith("file://") else path
    with av.open(path) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate or s.guessed_rate or 0) or 1.0
        total = sum(1 for pkt in c.demux(s) if pkt.size)
        if total <= 0:
            raise ValueError(f"no video frames in {path}")
        if total / fps > MAX_VIDEO_SECONDS:
            raise ValueError(f"video is {total / fps:.0f} s long; the limit is {MAX_VIDEO_SECONDS:.0f} s")
    n = vp.smart_nframes(ele, total_frames=total, video_fps=fps)
    idx = torch.linspace(0, total - 1, n).round().long()
    want: dict[int, list[int]] = {}
    for k, v in enumerate(idx.tolist()):
        want.setdefault(v, []).append(k)
    out = [None] * n
    with av.open(path) as c:
        for i, fr in enumerate(c.decode(video=0)):
            if i in want:
                a = torch.from_numpy(fr.to_ndarray(format="rgb24")).permute(2, 0, 1)
                for k in want[i]:
                    out[k] = a
            if i >= idx[-1]:
                break
    last = next((x for x in reversed(out) if x is not None), None)
    if last is None:
        raise ValueError(f"no frames decoded from {path}")
    out = [x if x is not None else last for x in out]
    meta = dict(fps=fps, frames_indices=idx, total_num_frames=total, video_backend="pyav")
    return torch.stack(out), meta, n / max(total, 1e-6) * fps


class VideoFile:
    def __init__(self, path: str, fps: float | None = None, owned: bool = True):
        self.path, self.fps, self.owned = path, fps, owned

    def __del__(self):
        if self.owned:
            try:
                os.unlink(self.path)
            except OSError:
                pass


def install_video_reader() -> None:
    from qwen_vl_utils import vision_process as vp

    vp.VIDEO_READER_BACKENDS["pyav"] = _read_video_pyav
    vp.get_video_reader_backend = lambda: "pyav"


def sample_frames_exact(frames, num_segments: int, max_segments: int):
    ids = np.linspace(0, len(frames) - 1, num_segments, dtype=int).tolist()
    out = [frames[i] for i in ids if i < len(frames)]
    while len(out) < num_segments:
        out.append(frames[ids[-1]])
    return out[:max_segments]


def _sample_frames(frames, max_segments: int):
    if len(frames) <= max_segments:
        return frames
    idx = np.linspace(0, len(frames) - 1, max_segments, dtype=int).tolist()
    return [frames[i] for i in idx]


def _as_list(x):
    if x is None:
        return []
    return list(x) if isinstance(x, (list, tuple)) else [x]


def _norm_image(img):
    if isinstance(img, Image.Image):
        return img
    if isinstance(img, str):
        return img if img.startswith(("http://", "https://", "file://", "data:")) else "file://" + img
    raise TypeError(f"unrecognized image type {type(img)}")


def normalize_instruction(instruction: str | None) -> str:
    if instruction:
        instruction = instruction.strip()
        if instruction and not unicodedata.category(instruction[-1]).startswith("P"):
            instruction += "."
    return instruction or DEFAULT_EMBED_INSTRUCTION


def rope_positions(config, p: PairInputs) -> torch.Tensor:
    """[3, T] MRoPE positions from HF's Qwen3VLModel.get_rope_index (config only, no weights)."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

    T = p.length
    if not p.has_vision:
        return torch.arange(T, dtype=torch.long)[None].expand(3, T).clone()
    mm = p.mm_token_type_ids
    if mm is None:
        mm = torch.zeros_like(p.input_ids)
        mm[p.input_ids == config.image_token_id] = 1
        mm[p.input_ids == config.video_token_id] = 2
    fake = Qwen3VLModel.__new__(Qwen3VLModel)
    fake.__dict__["config"] = config
    pos, _ = fake.get_rope_index(
        input_ids=p.input_ids[None],
        mm_token_type_ids=mm[None].int(),
        image_grid_thw=p.image_grid_thw,
        video_grid_thw=p.video_grid_thw.clone() if p.video_grid_thw is not None else None,
        attention_mask=torch.ones_like(p.input_ids)[None],
    )
    return pos[:, 0].long()


class EmbedFormatter:
    def __init__(self, model_path: str, max_length: int = MAX_LENGTH_EMBED):
        from transformers import AutoConfig, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_path, padding_side="right", local_files_only=True)
        self.config = AutoConfig.from_pretrained(model_path, local_files_only=True)
        self.max_length = max_length
        install_video_reader()

    def conversation(self, item, instruction: str | None = None) -> list:
        if isinstance(item, str):
            item = {"text": item}
        item = item or {}
        text, image, video = item.get("text"), item.get("image"), item.get("video")
        content = []
        conv = [
            {"role": "system", "content": [{"type": "text", "text": normalize_instruction(instruction)}]},
            {"role": "user", "content": content},
        ]
        if not text and not image and video is None:
            content.append({"type": "text", "text": "NULL"})
            return conv
        if video is not None:
            if isinstance(video, (str, VideoFile)):
                fps = getattr(video, "fps", None) or item.get("fps", FPS)
                v = video.path if isinstance(video, VideoFile) else video
                v = v if v.startswith(("http://", "https://", "file://")) else "file://" + v
                content.append(
                    {
                        "type": "video",
                        "video": v,
                        "fps": fps,
                        "max_frames": MAX_FRAMES,
                        "total_pixels": MAX_TOTAL_PIXELS,
                    }
                )
            else:
                frames = sample_frames_exact(list(video), NUM_FRAMES, MAX_FRAMES)
                frames = [("file://" + f if isinstance(f, str) else f) for f in frames]
                content.append({"type": "video", "video": frames, "total_pixels": MAX_TOTAL_PIXELS})
        for img in image if isinstance(image, list) else [image] if image is not None else []:
            content.append(
                {"type": "image", "image": _norm_image(img), "min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS}
            )
        if text:
            content.append({"type": "text", "text": "\n".join(text) if isinstance(text, list) else text})
        return conv

    def __call__(self, item, _unused=None, instruction: str | None = None) -> PairInputs:
        from qwen_vl_utils import process_vision_info

        conv = self.conversation(item, instruction)
        text = self.processor.apply_chat_template([conv], tokenize=False, add_generation_prompt=True)
        images, videos, video_kwargs = process_vision_info(
            [conv], image_patch_size=16, return_video_kwargs=True, return_video_metadata=True
        )
        metas = None
        if videos is not None:
            videos, metas = (list(x) for x in zip(*videos))
        enc = self.processor(
            text=text,
            images=images,
            videos=videos,
            video_metadata=metas,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            do_resize=False,
            return_tensors="pt",
            **video_kwargs,
        )
        ids = enc["input_ids"][0]
        merge2 = self.config.vision_config.spatial_merge_size**2
        for tok_id, grid, what in (
            (self.config.image_token_id, enc.get("image_grid_thw"), "image"),
            (self.config.video_token_id, enc.get("video_grid_thw"), "video"),
        ):
            want = 0 if grid is None else int(grid.prod(-1).sum()) // merge2
            if int((ids == tok_id).sum()) != want:
                raise ValueError(f"the input's {what} tokens do not fit the {self.max_length}-token limit")
        mm = enc.get("mm_token_type_ids")
        p = PairInputs(
            input_ids=ids.long(),
            position_ids=None,
            pixel_values=enc.get("pixel_values"),
            image_grid_thw=enc.get("image_grid_thw"),
            pixel_values_videos=enc.get("pixel_values_videos"),
            video_grid_thw=enc.get("video_grid_thw"),
            mm_token_type_ids=None if mm is None else mm[0],
        )
        p.position_ids = rope_positions(self.config, p)
        return p


class PairFormatter:
    def __init__(
        self,
        model_path: str,
        max_length: int = MAX_LENGTH_RERANK,
        min_pixels: int = MIN_PIXELS,
        max_pixels: int = MAX_PIXELS,
        total_pixels: int = MAX_TOTAL_PIXELS,
        fps: float = FPS,
        max_frames: int = MAX_FRAMES,
    ):
        from transformers import AutoConfig, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_path, padding_side="left", local_files_only=True)
        self.config = AutoConfig.from_pretrained(model_path, local_files_only=True)
        self.max_length = max_length
        self.min_pixels = min_pixels
        self.max_pixels = max_pixels
        self.total_pixels = total_pixels
        self.fps = fps
        self.max_frames = max_frames
        tok = self.processor.tokenizer
        self.special_ids = {i for i, a in tok.added_tokens_decoder.items() if a.special} | set(tok.all_special_ids)
        install_video_reader()

    def content(self, part: dict | str | None, prefix: str) -> list[dict[str, Any]]:
        if isinstance(part, str):
            part = {"text": part}
        part = part or {}
        texts = _as_list(part.get("text"))
        images = _as_list(part.get("image"))
        video = part.get("video")
        out: list[dict[str, Any]] = [{"type": "text", "text": prefix}]
        if not texts and not images and video is None:
            out.append({"type": "text", "text": "NULL"})
            return out
        if video is not None:
            if isinstance(video, (str, VideoFile)):
                fps = getattr(video, "fps", None) or part.get("fps", self.fps)
                v = video.path if isinstance(video, VideoFile) else video
                v = v if v.startswith(("http://", "https://", "file://")) else "file://" + v
                out.append(
                    {
                        "type": "video",
                        "video": v,
                        "fps": fps,
                        "max_frames": self.max_frames,
                        "total_pixels": self.total_pixels,
                    }
                )
            else:
                frames = _sample_frames(list(video), self.max_frames)
                frames = [("file://" + f if isinstance(f, str) else f) for f in frames]
                out.append({"type": "video", "video": frames, "total_pixels": self.total_pixels})
        for img in images:
            out.append(
                {
                    "type": "image",
                    "image": _norm_image(img),
                    "min_pixels": self.min_pixels,
                    "max_pixels": self.max_pixels,
                }
            )
        for t in texts:
            out.append({"type": "text", "text": t})
        return out

    def messages(self, query, document, instruction: Optional[str] = None) -> list[dict]:
        contents = [{"type": "text", "text": "<Instruct>: " + (instruction or DEFAULT_RERANK_INSTRUCTION)}]
        contents += self.content(query, "<Query>:")
        contents += self.content(document, "\n<Document>:")
        return [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT_RERANK}]},
            {"role": "user", "content": contents},
        ]

    def _truncate(self, ids: list[int]) -> list[int]:
        body, tail = ids[:-5], ids[-5:]
        if len(body) <= self.max_length:
            return ids
        n_special = sum(1 for t in body if t in self.special_ids)
        keep = self.max_length - n_special
        if keep <= 0:
            raise ValueError(
                f"the pair's images / video take {n_special} tokens, more than the {self.max_length}-token budget"
            )
        out, kept = [], 0
        for t in body:
            if t in self.special_ids:
                out.append(t)
            elif kept < keep:
                out.append(t)
                kept += 1
        return out + tail

    def __call__(self, query, document, instruction: Optional[str] = None) -> PairInputs:
        from qwen_vl_utils import process_vision_info

        msgs = self.messages(query, document, instruction)
        text = self.processor.apply_chat_template([msgs], tokenize=False, add_generation_prompt=True)
        images, videos, video_kwargs = process_vision_info(
            [msgs], image_patch_size=16, return_video_kwargs=True, return_video_metadata=True
        )
        metas = None
        if videos is not None:
            videos, metas = (list(x) for x in zip(*videos))
        enc = self.processor(
            text=text,
            images=images,
            videos=videos,
            video_metadata=metas,
            truncation=False,
            padding=False,
            do_resize=False,
            return_tensors="pt",
            **video_kwargs,
        )
        ids = enc["input_ids"][0].tolist()
        tids = self._truncate(ids)
        input_ids = torch.tensor(tids, dtype=torch.long)
        merge2 = self.config.vision_config.spatial_merge_size**2
        for tok_id, grid, what in (
            (self.config.image_token_id, enc.get("image_grid_thw"), "image"),
            (self.config.video_token_id, enc.get("video_grid_thw"), "video"),
        ):
            want = 0 if grid is None else int(grid.prod(-1).sum()) // merge2
            have = int((input_ids == tok_id).sum())
            if have != want:
                raise ValueError(f"the pair's {what} tokens do not survive truncation ({have} of {want} kept)")
        mm = enc.get("mm_token_type_ids")
        if mm is not None:
            mm = mm[0]
            if len(tids) != len(ids):
                mm = torch.zeros_like(input_ids, dtype=mm.dtype)
                mm[input_ids == self.config.image_token_id] = 1
                mm[input_ids == self.config.video_token_id] = 2
        p = PairInputs(
            input_ids=input_ids,
            position_ids=None,
            pixel_values=enc.get("pixel_values"),
            image_grid_thw=enc.get("image_grid_thw"),
            pixel_values_videos=enc.get("pixel_values_videos"),
            video_grid_thw=enc.get("video_grid_thw"),
            mm_token_type_ids=mm,
        )
        p.position_ids = rope_positions(self.config, p)
        return p
