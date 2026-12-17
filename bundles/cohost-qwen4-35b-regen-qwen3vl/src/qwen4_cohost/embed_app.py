"""FastAPI OpenAI-compatible multimodal Embeddings server backed by tt-lab cohost IPC."""

from __future__ import annotations

import base64
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any, Optional

import numpy as np
from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, StrictInt, StrictStr
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse

from .inputs import EmbedFormatter, MAX_LENGTH_EMBED
from .ipc import CohostIpcClient, CohostIpcError, DEFAULT_SOCK_PATH
from .media import RequestError, decode_input

log = logging.getLogger("qwen4_cohost.embed")

SERVED_MODEL = os.environ.get("QWEN3VL_EMBED_MODEL_NAME", "Qwen/Qwen3-VL-Embedding-8B")
MODEL_ALIASES = {
    SERVED_MODEL,
    "Qwen/Qwen3-VL-Embedding-8B",
    "Qwen3-VL-Embedding-8B",
    "qwen3-vl-embedding-8b",
}
MAX_ITEMS = 1000
DIM_FULL = 4096
DIM_MIN = 64
MAX_BODY_BYTES = int(os.environ.get("QWEN3VL_MAX_BODY_BYTES", str(256 * 1024 * 1024)))


class EmbeddingRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    input: Any = None
    model: Optional[StrictStr] = None
    dimensions: Optional[StrictInt] = None
    encoding_format: Optional[StrictStr] = "float"
    instruction: Optional[StrictStr] = None
    user: Optional[StrictStr] = None


class EmbedService:
    def __init__(self, model_path: str, sock_path: str, preprocess_threads: int = 4):
        self.model_path = model_path
        self.formatter = EmbedFormatter(model_path, max_length=MAX_LENGTH_EMBED)
        self.ipc = CohostIpcClient(sock_path)
        self.pool = ThreadPoolExecutor(max_workers=max(1, preprocess_threads))
        self.started = time.time()

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)

    def embed_items(self, raw_items: list[Any], instruction: str | None) -> tuple[np.ndarray, int]:
        def _prep(idx_val):
            idx, val = idx_val
            dec = decode_input(val, f"input[{idx}]")
            return self.formatter(dec, None, instruction=instruction)

        if len(raw_items) <= 1:
            formatted = [_prep((0, raw_items[0]))]
        else:
            formatted = list(self.pool.map(_prep, enumerate(raw_items)))
        total_tokens = sum(p.length for p in formatted)
        vecs, _elapsed_us = self.ipc.embed(formatted)
        return vecs, total_tokens


def _error_response(status: int, message: str, param: str | None = None, code: str | None = None, kind: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={"error": {"message": message, "type": kind, "param": param, "code": code}},
    )


def _check_input(value: Any, what: str) -> None:
    if value is None:
        raise RequestError(f"{what} is required", param=what)
    if not isinstance(value, (str, dict)):
        raise RequestError(f"{what} must be a string or an object with text / image / video fields", param=what)


def create_app(model_path: str | None = None, sock_path: str | None = None) -> FastAPI:
    resolved_model = model_path or os.environ.get("QWEN3VL_EMBED_MODEL_PATH", "")
    resolved_sock = sock_path or os.environ.get("QWEN4_COHOST_SOCK", DEFAULT_SOCK_PATH)
    threads = int(os.environ.get("QWEN3VL_PREPROCESS_THREADS", "4"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not resolved_model:
            raise RuntimeError("QWEN3VL_EMBED_MODEL_PATH is not set")
        svc = EmbedService(resolved_model, resolved_sock, preprocess_threads=threads)
        app.state.service = svc
        try:
            yield
        finally:
            app.state.service = None
            svc.close()

    app = FastAPI(title="Qwen3-VL-Embedding-8B (Bare-Metal Cohost)", lifespan=lifespan)

    @app.middleware("http")
    async def limit_body_size(request: Request, call_next):
        length = request.headers.get("content-length")
        if length is not None and length.isdigit() and int(length) > MAX_BODY_BYTES:
            return _error_response(413, f"request body is {int(length)} bytes; limit is {MAX_BODY_BYTES}", code="body_too_large")
        return await call_next(request)

    @app.exception_handler(RequestError)
    async def _req_err(_request: Request, exc: RequestError):
        return _error_response(exc.status, exc.message, exc.param, exc.code, exc.kind)

    @app.exception_handler(CohostIpcError)
    async def _ipc_err(_request: Request, exc: CohostIpcError):
        return _error_response(503, str(exc), code="cohost_ipc_error", kind="server_error")

    @app.exception_handler(ValueError)
    async def _val_err(_request: Request, exc: ValueError):
        return _error_response(400, str(exc))

    @app.exception_handler(RequestValidationError)
    async def _pyd_err(_request: Request, exc: RequestValidationError):
        parts, param = [], None
        for e in exc.errors():
            loc = ".".join(str(x) for x in e.get("loc", ()) if x != "body")
            param = param or (loc or None)
            parts.append(f"{loc}: {e.get('msg')}" if loc else str(e.get("msg")))
        return _error_response(400, "; ".join(parts) or "invalid request", param=param)

    @app.exception_handler(StarletteHTTPException)
    async def _http_err(_request: Request, exc: StarletteHTTPException):
        kind = {404: "not_found_error", 405: "invalid_request_error"}.get(exc.status_code, "error")
        return _error_response(exc.status_code, str(exc.detail), kind=kind)

    @app.exception_handler(Exception)
    async def _unhandled(_request: Request, exc: Exception):
        log.exception("unhandled embed error")
        return _error_response(500, f"internal error: {type(exc).__name__}: {exc}", kind="server_error")

    def _svc(request: Request) -> EmbedService:
        svc = getattr(request.app.state, "service", None)
        if svc is None:
            raise RequestError("embedder is not ready", status=503, code="not_ready", kind="server_error")
        return svc

    @app.get("/health")
    async def health(request: Request):
        svc = _svc(request)
        ping = await run_in_threadpool(svc.ipc.ping)
        if not ping.get("embed"):
            return JSONResponse(status_code=503, content={"status": "degraded", "model": SERVED_MODEL, "ipc": ping})
        return {"status": "ok", "model": SERVED_MODEL, "backend": "tt-lab-cohost", "ipc": ping}

    @app.get("/v1/models")
    async def models(request: Request):
        svc = _svc(request)
        return {
            "object": "list",
            "data": [
                {
                    "id": SERVED_MODEL,
                    "object": "model",
                    "created": int(svc.started),
                    "owned_by": "Qwen",
                    "root": SERVED_MODEL,
                    "max_model_len": MAX_LENGTH_EMBED,
                    "modalities": ["text", "image", "video"],
                    "task": "embedding",
                }
            ],
        }

    @app.post("/v1/embeddings")
    async def embeddings(body: EmbeddingRequest, request: Request):
        svc = _svc(request)
        if body.model is not None and body.model not in MODEL_ALIASES:
            raise RequestError(f"model {body.model!r} is not served; use {SERVED_MODEL!r}", "model", 404, "model_not_found")
        if body.input is None:
            raise RequestError("input is required", param="input")
        items = body.input if isinstance(body.input, list) else [body.input]
        if not items:
            raise RequestError("input must not be an empty list", param="input")
        if len(items) > MAX_ITEMS:
            raise RequestError(f"input holds {len(items)} items; limit is {MAX_ITEMS}", param="input")
        for i, item in enumerate(items):
            _check_input(item, f"input[{i}]" if isinstance(body.input, list) else "input")

        dim = body.dimensions if body.dimensions is not None else DIM_FULL
        if not (DIM_MIN <= dim <= DIM_FULL):
            raise RequestError(f"dimensions must be between {DIM_MIN} and {DIM_FULL}", param="dimensions")
        fmt = (body.encoding_format or "float").lower()
        if fmt not in ("float", "base64"):
            raise RequestError("encoding_format must be 'float' or 'base64'", param="encoding_format")

        vecs, tokens = await run_in_threadpool(svc.embed_items, items, body.instruction)
        data = []
        for i in range(len(items)):
            v = np.asarray(vecs[i], dtype=np.float32)[:dim]
            norm = float(np.linalg.norm(v))
            if norm > 1e-12:
                v = v / norm
            emb = base64.b64encode(v.astype("<f4").tobytes()).decode() if fmt == "base64" else v.tolist()
            data.append({"object": "embedding", "index": i, "embedding": emb})
        return {
            "object": "list",
            "data": data,
            "model": SERVED_MODEL,
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        }

    return app


app = create_app()
