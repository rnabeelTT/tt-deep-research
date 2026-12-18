"""Starts a bare-metal engine that hosts Qwen3-VL-Embedding-8B and Qwen3-VL-Reranker-8B beside its LLM,
then the embedder's and reranker's HTTP frontends, which reach the engine over a Unix socket.

The LLM member's `args` are the engine's argv after the binary, with placeholders filled in here:
{port}, {weights} (the LLM weights snapshot), {aux[REPO]} (an auxiliary_weights snapshot), {embed}, {rerank},
{vision} (the converted 8B caches) and {sock}.
"""

from __future__ import annotations

import http.server
import json
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from .ipc import DEFAULT_SOCK_PATH, CohostIpcClient

ENGINE_BIN = os.environ.get("ENGINE_BIN", "/usr/local/bin/tt-lab")
EMBED_REPO = "Qwen/Qwen3-VL-Embedding-8B"
RERANK_REPO = "Qwen/Qwen3-VL-Reranker-8B"


def _log(msg: str) -> None:
    print(msg, flush=True)


def _hub_roots() -> list[Path]:
    roots = [Path(v) for v in (os.environ.get("HF_HUB_CACHE"),) if v]
    if home := os.environ.get("HF_HOME"):
        roots.append(Path(home) / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    return roots


def snapshot(repo: str, revision: str) -> Path:
    """The local snapshot of repo at revision (the weights are pulled before serving)."""
    for hub in _hub_roots():
        path = hub / ("models--" + repo.replace("/", "--")) / "snapshots" / revision
        if path.is_dir():
            return path
    raise FileNotFoundError(f"{repo}@{revision} is not in {[str(r) for r in _hub_roots()]}")


def auxiliary_snapshots() -> dict[str, str]:
    """The manifest's auxiliary_weights, which tt-model passes as `repo@rev,...`, by repo."""
    refs = filter(None, os.environ.get("TT_AUXILIARY_WEIGHTS", "").split(","))
    return {repo: str(snapshot(repo, rev)) for repo, rev in (ref.split("@", 1) for ref in refs)}


def converted(mode: str, hf_dir: Path, out: Path) -> Path:
    """The 8B checkpoint converted to the engine's layout, built once into the tensor cache."""
    if out.is_file():
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(f"{out.suffix}.tmp{os.getpid()}")
    _log(f"cohost: converting {mode} weights from {hf_dir}")
    if subprocess.run([ENGINE_BIN, "convert-qwen3vl", mode, str(hf_dir), str(tmp)], check=False).returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"convert-qwen3vl {mode} failed")
    os.replace(tmp, out)
    return out


def _http_ok(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=2.0) as resp:
            return resp.status == 200
    except OSError:
        return False


def _wait(ready, procs: list[subprocess.Popen], label: str, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if dead := [p for p in procs if p.poll() is not None]:
            raise RuntimeError(f"pid {dead[0].pid} exited with code {dead[0].returncode} before {label} was ready")
        if ready():
            return
        time.sleep(0.5)
    raise TimeoutError(f"{label} not ready after {timeout_s:.0f} s")


def _status_server(port: int, members: list[dict], ipc: CohostIpcClient) -> http.server.ThreadingHTTPServer:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            try:
                info = ipc.ping()
                ok = bool(info.get("embed") and info.get("rerank"))
            except Exception as exc:  # noqa: BLE001 - reported in the status body
                info, ok = {"error": str(exc)}, False
            body = json.dumps({"status": "ok" if ok else "degraded", "members": members, "ipc": info}).encode()
            self.send_response(200 if ok else 503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("0.0.0.0", port), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _frontend(app: str, port: int, env: dict[str, str]) -> subprocess.Popen:
    cmd = [sys.executable, "-m", "uvicorn", app, "--host", "0.0.0.0", "--port", str(port), "--log-level", "warning"]
    return subprocess.Popen(cmd, env=env)


def main() -> int:
    cfg = json.loads(os.environ["TT_COHOST_CONFIG"])
    members = {m["name"]: m for m in cfg["members"]}
    llm = next(m for m in cfg["members"] if m.get("kind") != "app")
    embed, rerank = members["embed"], members["rerank"]
    status_port = int(cfg.get("status_port") or max(m["port"] for m in cfg["members"]) + 1)
    sock = os.environ.get("COHOST_SOCK", DEFAULT_SOCK_PATH)
    Path(sock).unlink(missing_ok=True)

    embed_hf = snapshot(EMBED_REPO, os.environ["QWEN3VL_EMBED_REV"])
    rerank_hf = snapshot(RERANK_REPO, os.environ["QWEN3VL_RERANK_REV"])
    cache = Path(os.environ.get("TT_CACHE_PATH") or "/tensor-cache") / "qwen3vl-cohost"
    fill = {
        "port": str(llm["port"]),
        "weights": str(snapshot(os.environ["LLM_WEIGHTS_REPO"], os.environ["LLM_WEIGHTS_REV"])),
        "embed": str(converted("embed", embed_hf, cache / f"qwen3vl-embed-{embed_hf.name[:8]}.q3b")),
        "rerank": str(converted("rerank", rerank_hf, cache / f"qwen3vl-rerank-{rerank_hf.name[:8]}.q3b")),
        "vision": str(converted("vision", embed_hf, cache / f"qwen3vl-vision-{embed_hf.name[:8]}.q3v")),
        "aux": auxiliary_snapshots(),
        "sock": sock,
    }
    engine_cmd = [ENGINE_BIN, *(str(a).format(**fill) for a in llm.get("args") or [])]

    procs: list[subprocess.Popen] = []
    stopping = threading.Event()

    def stop(signum: int, _frame: Any) -> None:
        if stopping.is_set():
            return
        stopping.set()
        _log(f"cohost: signal {signum}, stopping")
        for p in reversed(procs):  # frontends first, the engine last so the chips close cleanly
            if p.poll() is None:
                p.terminate()
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    try:
        _log(f"cohost: exec {' '.join(engine_cmd)}")
        procs.append(subprocess.Popen(engine_cmd))
        ipc = CohostIpcClient(sock)

        def engine_ready() -> bool:
            if not _http_ok(f"http://127.0.0.1:{llm['port']}/health"):
                return False
            try:
                info = ipc.ping()
            except Exception:  # noqa: BLE001 - not listening yet
                return False
            return bool(info.get("embed") and info.get("rerank"))

        _wait(engine_ready, procs, "the engine", timeout_s=1800)
        _log(f"cohost: {llm['name']} ready on port {llm['port']}")

        env = dict(os.environ, COHOST_SOCK=sock, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        procs.append(_frontend("regen_cohost.rerank_app:app", rerank["port"], dict(
            env, QWEN3VL_RERANK_MODEL_PATH=str(rerank_hf), QWEN3VL_RERANK_MODEL_NAME=rerank.get("model") or RERANK_REPO)))
        procs.append(_frontend("regen_cohost.embed_app:app", embed["port"], dict(
            env, QWEN3VL_EMBED_MODEL_PATH=str(embed_hf), QWEN3VL_EMBED_MODEL_NAME=embed.get("model") or EMBED_REPO)))
        for m in (rerank, embed):
            _wait(lambda m=m: _http_ok(f"http://127.0.0.1:{m['port']}/health"), procs, m["name"], timeout_s=120)
            _log(f"cohost: {m['name']} ready on port {m['port']}")

        listed = [{"name": m["name"], "model": m.get("model", ""), "port": m["port"]} for m in (llm, rerank, embed)]
        _status_server(status_port, listed, ipc)
        _log("cohost: all members ready")

        while not stopping.is_set():
            if dead := [p for p in procs if p.poll() is not None]:
                _log(f"cohost: pid {dead[0].pid} exited with code {dead[0].returncode}")
                stop(signal.SIGTERM, None)
                return dead[0].returncode or 1
            time.sleep(0.5)
        return 0
    finally:
        stop(signal.SIGTERM, None)


if __name__ == "__main__":
    raise SystemExit(main())
