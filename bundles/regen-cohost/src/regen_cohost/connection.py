"""Stops a request's cohost work once its HTTP client has gone away.

A client that times out leaves its request running; under load those abandoned requests queue
ahead of live ones on the engine's socket until every request times out. Middleware here is plain
ASGI because Starlette's BaseHTTPMiddleware hides the client's disconnect from the endpoint.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from typing import Any

from fastapi import Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

POLL_S = 0.25


async def run_while_connected(request: Request, fn: Callable[..., Any], *args: Any) -> Any:
    """Calls fn(*args, cancelled) in a worker thread; cancelled() turns true when the client disconnects."""
    gone = threading.Event()

    async def watch() -> None:
        while not await request.is_disconnected():
            await asyncio.sleep(POLL_S)
        gone.set()

    watcher = asyncio.create_task(watch())
    try:
        return await run_in_threadpool(fn, *args, gone.is_set)
    finally:
        watcher.cancel()


class BodySizeLimit:
    """Answers 413 to a request whose Content-Length is over max_bytes."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        length = Headers(scope=scope).get("content-length") if scope["type"] == "http" else None
        if length is not None and length.isdigit() and int(length) > self.max_bytes:
            message = f"request body is {int(length)} bytes; limit is {self.max_bytes}"
            error = {"message": message, "type": "invalid_request_error", "param": None, "code": "body_too_large"}
            await JSONResponse({"error": error}, status_code=413)(scope, receive, send)
            return
        await self.app(scope, receive, send)
