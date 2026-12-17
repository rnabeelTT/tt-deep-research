"""FastAPI Cohere/Jina/vLLM-compatible multimodal Reranker server backed by tt-lab cohost IPC."""

from __future__ import annotations

import logging
import math
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any, Optional

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt, StrictStr
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.responses import JSONResponse

from .inputs import MAX_LENGTH_RERANK, PairFormatter
from .ipc import CohostIpcClient, CohostIpcError, DEFAULT_SOCK_PATH
from .media import RequestError, decode_input

log = logging.getLogger("qwen4_cohost.rerank")

SERVED_MODEL = os.environ.get("QWEN3VL_RERANK_MODEL_NAME", "Qwen/Qwen3-VL-Reranker-8B")
MODEL_ALIASES = {
    SERVED_MODEL,
    "Qwen/Qwen3-VL-Reranker-8B",
    "Qwen3-VL-Reranker-8B",
    "qwen3-vl-reranker-8b",
}
MAX_DOCUMENTS = 1000
MAX_SCORE_PAIRS = 1000
MAX_BODY_BYTES = int(os.environ.get("QWEN3VL_MAX_BODY_BYTES", str(256 * 1024 * 1024)))


def sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class RerankRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    query: Any
    documents: Any
    model: Optional[StrictStr] = None
    top_n: Optional[StrictInt] = None
    return_documents: StrictBool = False
    instruction: Optional[StrictStr] = None
    max_tokens_per_doc: Optional[StrictInt] = None
    raw_scores: StrictBool = False


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    text_1: Any
    text_2: Any
    model: Optional[StrictStr] = None
    instruction: Optional[StrictStr] = None
    raw_scores: StrictBool = False


class RerankService:
    def __init__(self, model_path: str, sock_path: str, preprocess_threads: int = 4):
        self.model_path = model_path
        self.formatter = PairFormatter(model_path, max_length=MAX_LENGTH_RERANK)
        self.ipc = CohostIpcClient(sock_path)
        self.pool = ThreadPoolExecutor(max_workers=max(1, preprocess_threads))
        self.started = time.time()

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)

    def score_pairs(self, pairs: list[tuple[Any, Any]], instruction: str | None) -> tuple[list[float], int]:
        def _fmt(pair):
            q, d = pair
            return self.formatter(q, d, instruction=instruction)

        if len(pairs) <= 1:
            formatted = [_fmt(pairs[0])]
        else:
            formatted = list(self.pool.map(_fmt, pairs))
        total_tokens = sum(p.length for p in formatted)
        logits, _elapsed_us = self.ipc.rerank(formatted)
        return logits, total_tokens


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


def _as_inputs(value: Any, what: str) -> list[Any]:
    items = value if isinstance(value, list) else [value]
    if not items:
        raise RequestError(f"{what} must not be an empty list", param=what)
    for i, x in enumerate(items):
        _check_input(x, f"{what}[{i}]" if isinstance(value, list) else what)
    return items


def create_app(model_path: str | None = None, sock_path: str | None = None) -> FastAPI:
    resolved_model = model_path or os.environ.get("QWEN3VL_RERANK_MODEL_PATH", "")
    resolved_sock = sock_path or os.environ.get("QWEN4_COHOST_SOCK", DEFAULT_SOCK_PATH)
    threads = int(os.environ.get("QWEN3VL_PREPROCESS_THREADS", "4"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not resolved_model:
            raise RuntimeError("QWEN3VL_RERANK_MODEL_PATH is not set")
        svc = RerankService(resolved_model, resolved_sock, preprocess_threads=threads)
        app.state.service = svc
        try:
            yield
        finally:
            app.state.service = None
            svc.close()

    app = FastAPI(title="Qwen3-VL-Reranker-8B (Bare-Metal Cohost)", lifespan=lifespan)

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
        log.exception("unhandled rerank error")
        return _error_response(500, f"internal error: {type(exc).__name__}: {exc}", kind="server_error")

    def _svc(request: Request) -> RerankService:
        svc = getattr(request.app.state, "service", None)
        if svc is None:
            raise RequestError("reranker is not ready", status=503, code="not_ready", kind="server_error")
        return svc

    @app.get("/health")
    async def health(request: Request):
        svc = _svc(request)
        ping = await run_in_threadpool(svc.ipc.ping)
        if not ping.get("rerank"):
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
                    "max_model_len": MAX_LENGTH_RERANK,
                    "modalities": ["text", "image", "video"],
                    "task": "rerank",
                }
            ],
        }

    @app.post("/v1/rerank")
    async def rerank(body: RerankRequest, request: Request):
        svc = _svc(request)
        if body.model is not None and body.model not in MODEL_ALIASES:
            raise RequestError(f"model {body.model!r} is not served; use {SERVED_MODEL!r}", "model", 404, "model_not_found")
        _check_input(body.query, "query")
        docs = body.documents
        if not isinstance(docs, list):
            raise RequestError("documents must be a list of strings or objects", param="documents")
        if not (1 <= len(docs) <= MAX_DOCUMENTS):
            raise RequestError(f"documents must hold 1..{MAX_DOCUMENTS} items, got {len(docs)}", param="documents")
        for i, d in enumerate(docs):
            _check_input(d, f"documents[{i}]")
        if body.top_n is not None and body.top_n < 1:
            raise RequestError("top_n must be a positive integer", param="top_n")
        if body.max_tokens_per_doc is not None and body.max_tokens_per_doc < 1:
            raise RequestError("max_tokens_per_doc must be a positive integer", param="max_tokens_per_doc")

        def _run():
            q_dec = decode_input(body.query, "query")
            d_dec = [decode_input(d, f"documents[{i}]") for i, d in enumerate(docs)]
            return svc.score_pairs([(q_dec, d) for d in d_dec], body.instruction)

        logits, tokens = await run_in_threadpool(_run)
        rows = []
        for i, s in enumerate(logits):
            row: dict[str, Any] = {"index": i, "relevance_score": sigmoid(s)}
            if body.raw_scores:
                row["score"] = s
            if body.return_documents:
                row["document"] = {"text": docs[i]} if isinstance(docs[i], str) else docs[i]
            rows.append(row)
        rows.sort(key=lambda r: (-r["relevance_score"], r["index"]))
        if body.top_n is not None:
            rows = rows[: body.top_n]
        return {
            "id": f"rerank-{uuid.uuid4().hex}",
            "model": SERVED_MODEL,
            "results": rows,
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        }

    @app.post("/v1/score")
    async def score(body: ScoreRequest, request: Request):
        svc = _svc(request)
        if body.model is not None and body.model not in MODEL_ALIASES:
            raise RequestError(f"model {body.model!r} is not served; use {SERVED_MODEL!r}", "model", 404, "model_not_found")
        q_raw = _as_inputs(body.text_1, "text_1")
        d_raw = _as_inputs(body.text_2, "text_2")
        if len(q_raw) > 1 and len(q_raw) != len(d_raw):
            raise RequestError(
                f"text_1 has {len(q_raw)} items and text_2 has {len(d_raw)}; send one text_1 (1:N) or equal-length lists (N:N)",
                param="text_2",
            )
        if len(d_raw) > MAX_SCORE_PAIRS:
            raise RequestError(f"at most {MAX_SCORE_PAIRS} pairs per request, got {len(d_raw)}", param="text_2")

        def _run():
            qs = [decode_input(x, f"text_1[{i}]") for i, x in enumerate(q_raw)]
            ds = [decode_input(x, f"text_2[{i}]") for i, x in enumerate(d_raw)]
            one = len(qs) == 1
            pairs = [(qs[0] if one else qs[i], x) for i, x in enumerate(ds)]
            return svc.score_pairs(pairs, body.instruction)

        logits, tokens = await run_in_threadpool(_run)
        data = []
        for i, s in enumerate(logits):
            row: dict[str, Any] = {"index": i, "object": "score", "score": sigmoid(s)}
            if body.raw_scores:
                row["raw_score"] = s
            data.append(row)
        return {
            "id": f"score-{uuid.uuid4().hex}",
            "object": "list",
            "created": int(time.time()),
            "model": SERVED_MODEL,
            "data": data,
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        }

    return app


app = create_app()
