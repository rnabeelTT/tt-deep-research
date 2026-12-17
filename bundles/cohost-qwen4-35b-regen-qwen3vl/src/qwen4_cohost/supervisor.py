"""Supervisor for the bare-metal 4-model cohost container (Qwen4-35B-A3B + Vision + Qwen3-VL Embed/Rerank)."""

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

from .ipc import CohostIpcClient, DEFAULT_SOCK_PATH

TT_LAB_BIN = os.environ.get("TT_LAB_BIN", "/usr/local/bin/tt-lab")

DEFAULT_QWEN4_REPO = "moconnor/Qwen4-35B-A3B-QB2-ttq"
DEFAULT_QWEN4_REV = "538370be25d70cd25998aad5037fd293ac085548"
DEFAULT_EMBED_REPO = "Qwen/Qwen3-VL-Embedding-8B"
DEFAULT_EMBED_REV = "2c4565515e0f265c6511776e7193b22c0968ddc7"
DEFAULT_RERANK_REPO = "Qwen/Qwen3-VL-Reranker-8B"
DEFAULT_RERANK_REV = "b212dc8c91a8164aef1ea2de9c1a867611e75c04"


def _log(msg: str) -> None:
    print(msg, flush=True)


def _hub_roots() -> list[Path]:
    roots: list[Path] = []
    for env_key, suffix in (("HF_HUB_CACHE", ""), ("HF_HOME", "hub")):
        val = os.environ.get(env_key)
        if val:
            p = Path(val) / suffix if suffix else Path(val)
            if p not in roots:
                roots.append(p)
    default = Path.home() / ".cache" / "huggingface" / "hub"
    if default not in roots:
        roots.append(default)
    return roots


def resolve_hf_snapshot(repo_or_path: str, revision: str | None = None) -> Path:
    """Resolve an existing local directory or HF hub cache snapshot (offline-friendly)."""
    direct = Path(repo_or_path)
    if direct.is_dir():
        return direct
    repo_slug = "models--" + repo_or_path.replace("/", "--")
    for hub in _hub_roots():
        repo_dir = hub / repo_slug
        snaps = repo_dir / "snapshots"
        if revision:
            cand = snaps / revision
            if cand.is_dir():
                return cand
        ref_main = repo_dir / "refs" / "main"
        if ref_main.is_file():
            rev = ref_main.read_text().strip()
            cand = snaps / rev
            if cand.is_dir():
                return cand
        if snaps.is_dir():
            dirs = sorted([d for d in snaps.iterdir() if d.is_dir()], key=lambda d: d.stat().st_mtime, reverse=True)
            if dirs:
                return dirs[0]
    raise FileNotFoundError(
        f"cannot locate HF snapshot for {repo_or_path} (rev={revision}) in {[str(r) for r in _hub_roots()]}"
    )


def _ensure_q3vl_cache(mode: str, hf_dir: Path, out_path: Path) -> Path:
    """Convert HF Qwen3-VL safetensors into compact .q3b/.q3v cache once in /tensor-cache."""
    if out_path.is_file() and out_path.stat().st_size > 1024 * 1024:
        _log(f"cohost: using cached {mode} weights at {out_path} ({out_path.stat().st_size / (1 << 20):.1f} MiB)")
        return out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + f".tmp.{os.getpid()}")
    _log(f"cohost: converting {mode} weights from {hf_dir} -> {out_path} (one-time cache build)...")
    t0 = time.monotonic()
    cmd = [TT_LAB_BIN, "convert-qwen3vl", mode, str(hf_dir), str(tmp_path)]
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise RuntimeError(f"tt-lab convert-qwen3vl {mode} failed with exit code {res.returncode}")
    os.replace(tmp_path, out_path)
    _log(f"cohost: converted {mode} in {time.monotonic() - t0:.2f} s ({out_path.stat().st_size / (1 << 20):.1f} MiB)")
    return out_path


def _http_ok(url: str, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


def _wait_ready(check_fn, procs: list[subprocess.Popen], label: str, timeout_s: float = 600.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        for p in procs:
            rc = p.poll()
            if rc is not None:
                raise RuntimeError(f"child process pid={p.pid} exited early with code {rc} while waiting for {label}")
        if check_fn():
            return
        time.sleep(0.25)
    raise TimeoutError(f"timed out after {timeout_s:.0f}s waiting for {label}")


def _start_status_server(port: int, state: dict[str, Any], ipc: CohostIpcClient) -> http.server.ThreadingHTTPServer:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:  # silence access logs
            return

        def do_GET(self) -> None:
            if self.path not in ("/", "/health", "/status"):
                self.send_response(404)
                self.end_headers()
                return
            try:
                ipc_info = ipc.ping()
                ok = bool(ipc_info.get("embed") and ipc_info.get("rerank"))
            except Exception as exc:
                ipc_info = {"error": str(exc)}
                ok = False
            payload = {
                "status": "ok" if ok else "degraded",
                "backend": "bare-metal tt-lab (zero TT-Metal)",
                "mesh_device": state["mesh_device"],
                "members": state["members"],
                "ipc": ipc_info,
            }
            raw = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(200 if ok else 503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = http.server.ThreadingHTTPServer(("0.0.0.0", port), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv


def _parse_config() -> dict[str, Any]:
    raw = os.environ.get("TT_COHOST_CONFIG", "").strip()
    if raw:
        return json.loads(raw)
    return {
        "mesh_device": os.environ.get("MESH_DEVICE", "P150x4"),
        "status_port": int(os.environ.get("COHOST_STATUS_PORT", "8006")),
        "members": [
            {
                "name": "qwen4",
                "kind": "vllm",
                "model": os.environ.get("QWEN4_MODEL_NAME", "Qwen/Qwen4-35B-A3B"),
                "port": int(os.environ.get("QWEN4_PORT", "8000")),
                "args": ["--served-model-name", "Qwen/Qwen4-35B-A3B", "--users", "8", "--context", "1048576", "--mtp", "3"],
            },
            {"name": "rerank", "kind": "app", "model": "Qwen/Qwen3-VL-Reranker-8B", "port": int(os.environ.get("RERANK_PORT", "8004"))},
            {"name": "embed", "kind": "app", "model": "Qwen/Qwen3-VL-Embedding-8B", "port": int(os.environ.get("EMBED_PORT", "8005"))},
        ],
    }


def _extract_qwen4_args(member: dict[str, Any]) -> tuple[str, list[str]]:
    """Extract served model name and pass-through tt-lab flags from member args."""
    args = [str(a) for a in (member.get("args") or [])]
    served_name = "Qwen/Qwen4-35B-A3B"
    ttlab_flags: list[str] = []
    allowed_with_val = {
        "--users",
        "--context",
        "--max-seq",
        "--mtp",
        "--router-fmt",
        "--max-concurrent-prefill",
    }
    allowed_bool = {"--no-mtp", "--vision", "--no-vision", "--kv-bfp4", "--dflash2"}
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--served-model-name" and i + 1 < len(args):
            served_name = args[i + 1]
            i += 2
        elif a.startswith("--served-model-name="):
            served_name = a.split("=", 1)[1]
            i += 1
        elif a in allowed_with_val and i + 1 < len(args):
            ttlab_flags.extend([a, args[i + 1]])
            i += 2
        elif a in allowed_bool:
            ttlab_flags.append(a)
            i += 1
        else:
            i += 1
    return served_name, ttlab_flags


def main() -> int:
    cfg = _parse_config()
    mesh_device = str(cfg.get("mesh_device") or "P150x4")
    members = list(cfg.get("members") or [])
    by_name = {m["name"]: m for m in members}

    qwen4_mem = by_name.get("qwen4") or next((m for m in members if m.get("kind") == "vllm"), members[0])
    rerank_mem = by_name.get("rerank") or next((m for m in members if "rerank" in m.get("name", "")), None)
    embed_mem = by_name.get("embed") or next((m for m in members if "embed" in m.get("name", "")), None)

    qwen4_port = int(qwen4_mem["port"])
    rerank_port = int(rerank_mem["port"]) if rerank_mem else qwen4_port + 4
    embed_port = int(embed_mem["port"]) if embed_mem else qwen4_port + 5
    status_port = int(cfg.get("status_port") or (max(qwen4_port, rerank_port, embed_port) + 1))

    sock_path = os.environ.get("QWEN4_COHOST_SOCK", DEFAULT_SOCK_PATH)
    try:
        Path(sock_path).unlink(missing_ok=True)
    except OSError:
        pass

    qwen4_dir = resolve_hf_snapshot(
        os.environ.get("QWEN4_WEIGHTS_DIR") or DEFAULT_QWEN4_REPO,
        os.environ.get("QWEN4_WEIGHTS_REV", DEFAULT_QWEN4_REV),
    )
    embed_hf = resolve_hf_snapshot(
        os.environ.get("QWEN3VL_EMBED_HF_DIR") or DEFAULT_EMBED_REPO,
        os.environ.get("QWEN3VL_EMBED_REV", DEFAULT_EMBED_REV),
    )
    rerank_hf = resolve_hf_snapshot(
        os.environ.get("QWEN3VL_RERANK_HF_DIR") or DEFAULT_RERANK_REPO,
        os.environ.get("QWEN3VL_RERANK_REV", DEFAULT_RERANK_REV),
    )

    cache_root = Path(os.environ.get("TT_CACHE_PATH") or "/tensor-cache") / "qwen3vl-cohost"
    embed_rev8 = embed_hf.name[:8]
    rerank_rev8 = rerank_hf.name[:8]
    embed_q3b = _ensure_q3vl_cache("embed", embed_hf, cache_root / f"qwen3vl-embed-{embed_rev8}.q3b")
    rerank_q3b = _ensure_q3vl_cache("rerank", rerank_hf, cache_root / f"qwen3vl-rerank-{rerank_rev8}.q3b")
    vision_q3v = _ensure_q3vl_cache("vision", embed_hf, cache_root / f"qwen3vl-vision-{embed_rev8}.q3v")

    served_name, ttlab_flags = _extract_qwen4_args(qwen4_mem)

    _log(f"cohost mesh {mesh_device} open: bare-metal 4-chip Blackhole (tt-lab)")
    _log(f"cohost: {qwen4_mem['name']} load: Qwen4-35B-A3B + Vision from {qwen4_dir}")
    if embed_mem:
        _log(f"cohost: {embed_mem['name']} load: Qwen3-VL-Embedding-8B from {embed_q3b}")
    if rerank_mem:
        _log(f"cohost: {rerank_mem['name']} load: Qwen3-VL-Reranker-8B from {rerank_q3b}")

    procs: list[subprocess.Popen] = []
    shutting_down = False
    status_srv: http.server.ThreadingHTTPServer | None = None

    def _shutdown(signum: int, _frame: Any) -> None:
        nonlocal shutting_down
        if shutting_down:
            return
        shutting_down = True
        _log(f"cohost: received signal {signum}, shutting down cleanly...")
        if status_srv is not None:
            try:
                status_srv.shutdown()
            except Exception:
                pass
        # Stop Python frontends first, then tt-lab last so Blackhole devices close cleanly.
        for p in reversed(procs):
            if p.poll() is None:
                try:
                    p.terminate()
                except OSError:
                    pass
        deadline = time.monotonic() + 30.0
        for p in reversed(procs):
            rem = max(0.5, deadline - time.monotonic())
            try:
                p.wait(timeout=rem)
            except subprocess.TimeoutExpired:
                try:
                    p.kill()
                except OSError:
                    pass

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    ttlab_cmd = [
        TT_LAB_BIN,
        "serve",
        "--device",
        "--host",
        "0.0.0.0",
        "--port",
        str(qwen4_port),
        "--served-model-name",
        served_name,
        "--model-dir",
        str(qwen4_dir),
        "--qwen3vl-embed",
        str(embed_q3b),
        "--qwen3vl-rerank",
        str(rerank_q3b),
        "--qwen3vl-vision",
        str(vision_q3v),
        "--cohost-sock",
        sock_path,
        *ttlab_flags,
    ]
    exit_code = 0
    try:
        _log(f"cohost: exec {' '.join(ttlab_cmd)}")
        p_lab = subprocess.Popen(ttlab_cmd)
        procs.append(p_lab)

        ipc = CohostIpcClient(sock_path)

        def _ttlab_ready() -> bool:
            if not _http_ok(f"http://127.0.0.1:{qwen4_port}/health", timeout=2.0):
                return False
            try:
                info = ipc.ping()
                return bool(info.get("embed") and info.get("rerank"))
            except Exception:
                return False

        _wait_ready(_ttlab_ready, procs, "tt-lab + cohost socket", timeout_s=300.0)
        ping_info = ipc.ping()
        total_gib = float(ping_info.get("total_dram_mb", 31393)) / 1024.0
        _log(f"cohost: {qwen4_mem['name']} loaded: +{total_gib:.2f} GiB/chip DRAM (total {total_gib:.2f})")
        _log(f"cohost: {qwen4_mem['name']} ready on port {qwen4_port}")

        base_env = dict(os.environ)
        base_env["QWEN4_COHOST_SOCK"] = sock_path
        base_env["HF_HUB_OFFLINE"] = "1"
        base_env["TRANSFORMERS_OFFLINE"] = "1"
        base_env["TOKENIZERS_PARALLELISM"] = "false"

        if rerank_mem:
            env_r = dict(base_env)
            env_r["QWEN3VL_RERANK_MODEL_PATH"] = str(rerank_hf)
            env_r["QWEN3VL_RERANK_MODEL_NAME"] = str(rerank_mem.get("model") or "Qwen/Qwen3-VL-Reranker-8B")
            p_rerank = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "qwen4_cohost.rerank_app:app",
                    "--host",
                    "0.0.0.0",
                    "--port",
                    str(rerank_port),
                    "--log-level",
                    "warning",
                ],
                env=env_r,
            )
            procs.append(p_rerank)

        if embed_mem:
            env_e = dict(base_env)
            env_e["QWEN3VL_EMBED_MODEL_PATH"] = str(embed_hf)
            env_e["QWEN3VL_EMBED_MODEL_NAME"] = str(embed_mem.get("model") or "Qwen/Qwen3-VL-Embedding-8B")
            p_embed = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "qwen4_cohost.embed_app:app",
                    "--host",
                    "0.0.0.0",
                    "--port",
                    str(embed_port),
                    "--log-level",
                    "warning",
                ],
                env=env_e,
            )
            procs.append(p_embed)

        if rerank_mem:
            _wait_ready(lambda: _http_ok(f"http://127.0.0.1:{rerank_port}/health"), procs, "rerank", timeout_s=120.0)
            _log(f"cohost: {rerank_mem['name']} ready on port {rerank_port}")

        if embed_mem:
            _wait_ready(lambda: _http_ok(f"http://127.0.0.1:{embed_port}/health"), procs, "embed", timeout_s=120.0)
            _log(f"cohost: {embed_mem['name']} ready on port {embed_port}")

        status_state = {
            "mesh_device": mesh_device,
            "members": [
                {"name": qwen4_mem["name"], "model": served_name, "port": qwen4_port, "kind": "tt-lab"},
                *([{"name": rerank_mem["name"], "model": rerank_mem.get("model", ""), "port": rerank_port, "kind": "app"}] if rerank_mem else []),
                *([{"name": embed_mem["name"], "model": embed_mem.get("model", ""), "port": embed_port, "kind": "app"}] if embed_mem else []),
            ],
        }
        status_srv = _start_status_server(status_port, status_state, ipc)
        _log(f"cohost: status ready on port {status_port}")
        _log("cohost: all members ready")

        while not shutting_down:
            for p in procs:
                rc = p.poll()
                if rc is not None:
                    if not shutting_down:
                        _log(f"cohost: child pid={p.pid} exited unexpectedly with code {rc}")
                        exit_code = rc if rc != 0 else 1
                        _shutdown(signal.SIGTERM, None)
                    break
            time.sleep(0.5)
    finally:
        if not shutting_down:
            _shutdown(signal.SIGTERM, None)
        try:
            Path(sock_path).unlink(missing_ok=True)
        except OSError:
            pass
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
