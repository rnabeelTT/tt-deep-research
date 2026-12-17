"""`ttdr up` / `ttdr down`: the whole stack from one recipe.

Models are served with tt (largest first, so tt assigns chips in a stable order), the data
services and the app run under Docker Compose, then every endpoint is health-checked. What runs
follows the recipe: models its roles use, app services its features enable.
"""

import asyncio
import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

from ttdr import aiq_config, boot, health, home, ports, progress
from ttdr.recipe import Model, Recipe

TEMPLATE_DIR = "ttdr"
# app service -> (its port's name, health path); None: checked through the recipe's MCP URL
APP = {
    "engine": None,
    "aiq": ("aiq", "/health"),
    "ui": ("aiq-ui", "/"),
    "deepagents": ("api", "/health"),
    "ui-deepagents": ("ui", "/"),
    "ocr": None,
    "pyrun": None,  # sandboxed Python: up when the recipe sets services.code
}
OWNER = {
    "ui": "ui-deepagents",
    "api": "deepagents",
    "aiq-ui": "ui",
    "aiq": "aiq",
    "dask": "aiq",
    "qdrant": "qdrant",
    "searxng": "searxng",
    "redis": "redis",
    "mcp": "engine",
    "code": "pyrun",
}
"""The Compose service listening on each port (ttdr.ports names)."""
PORT_ENV = {
    "ui": "TTDR_UI_PORT",
    "api": "TTDR_API_PORT",
    "aiq-ui": "TTDR_AIQ_UI_PORT",
    "aiq": "TTDR_AIQ_PORT",
    "dask": "TTDR_DASK_PORT",
    "qdrant": "TTDR_QDRANT_PORT",
    "searxng": "TTDR_SEARXNG_PORT",
    "redis": "TTDR_REDIS_PORT",
    "code": "TTDR_CODE_PORT",
}
"""compose.yaml's variable for each port it publishes or passes to a server."""
DATA = ("qdrant", "searxng", "redis")  # started by the app's depends_on
UI_SERVICES = {"ui", "deepagents", "ui-deepagents"}  # the two web UIs and Deep Agents' API for one
AIQ_SERVICES = {"aiq", "ui"}  # AI-Q's harness: opt in with features.aiq
TT_MIN = (1, 3, 0)
"""The oldest tt that serves every recipe's bundles: its tt-model pin runs cohost bundles."""
INSTALL = {
    "docker": "install Docker Engine with the Compose plugin (https://docs.docker.com/engine/install/)",
    "git": "install git (needed once to clone AI-Q into external/aiq)",
    "tt": f"install the Tenstorrent CLI, tt >= {'.'.join(map(str, TT_MIN))}: "
    "`uv tool install tenstorrent`",
    "hf": "`uv tool install huggingface_hub` (for the recipe's prefetch snapshots)",
}


def model_cache() -> Path:
    """tt's Hugging Face cache, which `tt serve` mounts into model containers at /hf: chat
    templates and prefetch snapshots are staged there."""
    return Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")


def missing_tools(recipe: Recipe, up: dict[str, bool] | None = None) -> list[str]:
    """Commands `ttdr up` will call that aren't on PATH, or (tt) too old to serve its bundles:
    models already serving need none."""
    up = up or {}
    served = recipe.served()
    cohosted = {c for m in served.values() for c in m.cohosts}
    need = {"docker"} | (set() if Path("external/aiq").exists() else {"git"})
    for name, m in served.items():
        if up.get(name) or name in cohosted or not m.bundle:
            continue
        need.add("tt")
        if m.prefetch:
            need.add("hf")
    missing = {t for t in need if not shutil.which(t)}
    if "tt" in need - missing and tt_version() < TT_MIN:
        missing.add("tt")
    compose = ["docker", "compose", "version"]  # the Compose plugin too
    if (
        "docker" not in missing
        and subprocess.run(compose, check=False, capture_output=True).returncode
    ):
        missing.add("docker")
    return sorted(missing)


def access_problems(recipe: Recipe, up: dict[str, bool] | None = None) -> list[str]:
    """Permissions `ttdr up` needs: the Docker daemon without sudo, and a writable model cache
    when a model to serve has a chat template or prefetch snapshots to stage there."""
    up, problems = up or {}, []
    if (
        shutil.which("docker")
        and subprocess.run(["docker", "info"], check=False, capture_output=True).returncode
    ):
        problems.append(
            "the Docker daemon isn't reachable as this user: `sudo usermod -aG docker $USER`, "
            "then log in again (or start Docker: `sudo systemctl start docker`)"
        )
    staged = [
        m
        for n, m in recipe.served().items()
        if not up.get(n) and not m.cohosts and (m.chat_template or m.prefetch)
    ]
    cache = model_cache()
    existing = next(d for d in (cache, *cache.parents) if d.exists())
    if staged and not os.access(existing, os.W_OK):
        problems.append(
            f"{cache} isn't writable (chat templates are staged there, in tt's model cache): "
            "make it yours, or point HF_HOME at a folder you can write"
        )
    return problems


def _fix(tool: str) -> str:
    """How to get a missing tool: an installed tt that is too old says its version instead."""
    if tool == "tt" and shutil.which("tt"):
        found = ".".join(map(str, tt_version())) or "an unknown version"
        want = ".".join(map(str, TT_MIN))
        return f"this is tt {found}; tt {want} or newer serves the recipe's bundles: `tt self update --yes`"
    return INSTALL[tool]


def preflight(recipe: Recipe, up: dict[str, bool]) -> None:
    lines = [f"  {t}: {_fix(t)}" for t in missing_tools(recipe, up)]
    lines += [f"  {p}" for p in access_problems(recipe, up)]
    if lines:
        raise SystemExit("ttdr up can't start yet:\n" + "\n".join(lines))


def _run(cmd: list[str], log) -> None:
    log(" ".join(cmd))
    subprocess.run(cmd, check=True)


def tt_version() -> tuple[int, ...]:
    """The installed tt's version ("tt 1.3.1" -> (1, 3, 1)); () when it doesn't say."""
    out = subprocess.run(["tt", "--version"], capture_output=True, text=True, check=False).stdout
    found = re.search(r"(\d+)\.(\d+)\.(\d+)", out)
    return tuple(map(int, found.groups())) if found else ()


def device_ids(chips: str) -> str:
    """tt-model's --device-id from a recipe's chips: "0-1" -> "0,1", "2" -> "2"."""
    ids: list[int] = []
    for part in chips.split(","):
        first, _, last = part.partition("-")
        ids += range(int(first), int(last or first) + 1)
    return ",".join(map(str, ids))


def serve_command(m: Model) -> list[str]:
    """`tt serve` for a model's bundle, a cohost group included. --detach: back once the
    container holds its chips; serve_models waits for the models. tt-model's own --device-id
    and the server's args pass through after `--`."""
    port = str(urlparse(m.url).port)
    profile = ["--profile", m.profile] if m.profile else []
    extra = ["--device-id", device_ids(m.chips)] if m.chips else []
    if m.chat_template:
        extra += ["--chat-template", f"/hf/{TEMPLATE_DIR}/{Path(m.chat_template).name}"]
    extra += m.serve_args
    tail = ["--", *extra] if extra else []
    return ["tt", "serve", m.bundle, "--yes", "--port", port, "--detach", *profile, *tail]


def app_services(recipe: Recipe) -> list[str]:
    f = recipe.features
    return [
        s
        for s in APP
        if (s not in UI_SERVICES or f.ui)
        and (s != "ocr" or f.ocr)
        and (s != "pyrun" or recipe.services.code)
        and (s not in AIQ_SERVICES or f.aiq)
    ]


DOWNLOAD_S = 4 * 3600
"""How long a serve may spend downloading its image and weights before its model loads."""


def serve_models(recipe: Recipe, log, timeout_s: float = 1800, name: str = "") -> None:
    """Serve the recipe's models that aren't answering; each gets TIMEOUT_S to load once its
    downloads finish (a first boot that fills the device caches takes up to about 20 min)."""
    up = {c.name.split(" ")[0]: c.ok for c in asyncio.run(health.run(recipe))}
    preflight(recipe, up)
    served = recipe.served()
    cohosted = {c for m in served.values() for c in m.cohosts}
    shown = {n: m for n, m in served.items() if n not in cohosted and (m.bundle or up.get(n))}
    todo = [(n, m) for n, m in shown.items() if not up.get(n)]
    for n, m in served.items():
        if not m.bundle and not up.get(n):
            log(f"{n}: no bundle, not served by tt; start it at {m.url}")
    for _, m in todo:
        for snap in m.prefetch:
            repo, rev = snap.split("@")
            hub = str(model_cache() / "hub")
            _run(["hf", "download", repo, "--revision", rev, "--cache-dir", hub], log)
        if m.chat_template:
            (model_cache() / TEMPLATE_DIR).mkdir(parents=True, exist_ok=True)
            shutil.copy(m.chat_template, model_cache() / TEMPLATE_DIR)
    pinned = all(m.chips for _, m in todo)
    if not shown:
        return
    progress.heading(f"Serving the {name} recipe" if name else "Serving the recipe's models", phase="Models")
    if todo:
        how = ("on its chips" if len(todo) == 1 else "each on its own chips") if pinned else "tt picks the chips, one at a time"
        progress.note(
            f"{len(todo)} {'bundle' if len(todo) == 1 else 'bundles'} to start, {how} · downloads first, then "
            f"5-20 min to load (the first boot is the longest) · logs in "
            f"{progress.shown(LOGS)}"
        )
    for _, m in todo:
        if m.cohosts:
            where = f" on chips {m.chips}" if m.chips else ""
            names = [short(m)] + [short(served[c]) for c in m.cohosts if c in served]
            progress.note(f"{m.bundle}{where}: {', '.join(names)} in one container")
    if not pinned:  # tt picks the chips: one model at a time, largest first, for a stable order
        for _, m in todo:
            _run(serve_command(m), log)
    cold = {n: _cold(m.bundle) for n, m in todo if m.bundle}  # before tt serve makes its caches
    starts = _start_together(todo) if pinned else {}
    _watch(recipe, shown, up, starts, timeout_s, cold)


LOGS = Path("data/logs")


def _start_together(todo: list[tuple[str, Model]]) -> dict[str, tuple[subprocess.Popen, Path]]:
    """Start models pinned to their own chips all at once, so their downloads and loads
    overlap: {model: (its tt serve, its log)}."""
    # `tt serve` installs tt-model on first use; do that once, not in every serve at once.
    subprocess.run(["tt", "model", "package", "--help"], check=True, capture_output=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    starts = {}
    for name, m in todo:
        path = LOGS / f"serve-{name}.log"
        with path.open("w") as out:
            starts[name] = (subprocess.Popen(serve_command(m), stdout=out, stderr=out), path)
    return starts


def short(m: Model) -> str:
    """A model as rows and notes name it: Qwen/Qwen3.8-27B -> Qwen3.8-27B."""
    return m.model.split("/")[-1]


def _watch(
    recipe: Recipe, shown: dict[str, Model], up: dict, starts, timeout_s: float, cold: dict[str, bool] | None = None
) -> None:
    """A row per model, a cohost bundle's members included, until each answers: the stage its
    bundle's logs show (ttdr.boot: downloading, the container, loading weights, compiling,
    capturing traces, its server), then ✓ with how long it took. A row whose logs say nothing
    known stays at its last stage. A start that fails, or a container that exits, stops the wait
    and shows the end of its log."""
    served = recipe.served()
    groups = {n: [n, *(c for c in m.cohosts if c in served)] for n, m in shown.items()}
    host = {r: n for n, rows in groups.items() for r in rows}
    models = {r: served.get(r) or shown[r] for r in host}
    chips = {r: f"chips {shown[n].chips}" if shown[n].chips else "" for r, n in host.items()}
    chips = {r: c.ljust(max(map(len, chips.values()))) for r, c in chips.items()}  # stages line up
    boots = {
        n: boot.Boot({r: [r, models[r].kind, short(models[r])] for r in rows})
        for n, rows in groups.items()
    }
    serving = {n: _Tail(path) for n, (_, path) in starts.items()}  # tt serve's output
    follows: dict[str, tuple[subprocess.Popen, _Tail]] = {}  # each container's log, once it runs
    began, checked = time.time(), 0.0
    loading = {n: began for n in shown if n not in starts}  # when each began to load: its downloads done
    seen: set[str] = set()  # bundles whose container has been running
    exited: set[str] = set()

    def running(n: str) -> list[str]:
        return [r for r in groups[n] if board.state(r) == "running"]

    cold = cold or {}
    kind = {n: "cold" if cold.get(n) else "warm" for n in shown}
    took = _boot_times()  # each model's stages on its last boot of the same kind: what its bar expects
    expected = {
        r: took.get(shown[n].bundle or "", {}).get(kind[n], {}).get(r)
        or (boot.EXPECTED_COLD if cold.get(n) else boot.EXPECTED)
        for r, n in host.items()
    }
    fetched: set[str] = set()  # bundles whose download has been settled on its own line

    weights = {n: Weights(m.bundle) for n, m in shown.items() if m.bundle}

    def show(n: str) -> None:
        b = boots[n]
        if n in weights and "downloading" in (b.at(r) for r in groups[n]):
            b.downloaded(*weights[n].progress())
        elif n in weights and n not in fetched and "downloading" in b.entered[n]:
            # The download is done: a line of its own, so the boot's bar starts from empty
            # rather than seeming to fall back.
            fetched.add(n)
            size = weights[n].total
            progress.settled(
                f"weights for {shown[n].bundle}",
                f"{size / 1e9:.1f} GB" if size else "",
                b.clock() - b.entered[n]["downloading"],
            )
        for r in running(n):
            extra = b.detail[r] or (b.dram if r == n else "")  # the group's DRAM on its host's row
            board.set(r, detail=chips[r], stage=b.at(r), extra=extra, fraction=b.fraction(r, expected[r]))

    def ready(r: str) -> None:
        board.set(r, detail=chips[r], extra="ready", state="done")
        n = host[r]
        if n in starts and shown[n].bundle:  # a whole boot we watched: the next of its kind expects its times
            took.setdefault(shown[n].bundle, {}).setdefault(kind[n], {})[r] = boots[n].durations(r)
            _save_boot_times(took)

    def overdue(r: str) -> bool:
        n, now = host[r], time.time()
        return now - loading[n] > timeout_s if n in loading else now - began > DOWNLOAD_S

    with progress.Board({r: short(m) for r, m in models.items()}) as board:
        try:
            for n in shown:
                for r in groups[n]:
                    if up.get(r):
                        board.set(r, detail=chips[r], extra="already serving", state="done")
                if n not in starts:
                    boots[n].reach("booting")
                show(n)
            while any(board.state(r) == "running" and not overdue(r) for r in host):
                for n, (proc, _) in starts.items():
                    if n not in loading and proc.poll() is not None:
                        if proc.returncode:
                            for r in running(n):
                                board.set(r, state="failed")
                        else:
                            loading[n] = time.time()
                            boots[n].reach("booting")
                if any(board.state(r) == "failed" for r in host):
                    break
                for n in shown:
                    for log in (serving.get(n), follows.get(n, (None, None))[1]):
                        for line in log.lines() if log else []:
                            boots[n].feed(line)
                    show(n)
                if time.time() - checked > 10:
                    checked = time.time()
                    answering = {c.name.split(" ")[0] for c in asyncio.run(health.run(recipe)) if c.ok}
                    for r in answering & set(host):
                        if board.state(r) == "running":
                            ready(r)
                    # a detached container that exits while loading would otherwise hold the wait to its timeout
                    listed = _running_bundles()
                    for n, m in shown.items():
                        if not running(n) or not m.bundle:
                            continue
                        if is_running(m.bundle, listed):
                            seen.add(n)
                            if n not in follows and (found := _follow(m.bundle, LOGS / f"boot-{n}.log")):
                                follows[n] = found
                        elif n in seen:
                            for r in running(n):
                                board.set(r, extra=f"container exited while {boots[n].at(r)}", state="failed")
                            exited.add(n)
                time.sleep(1)
            failed = [n for n in shown if any(board.state(r) == "failed" for r in groups[n])]
            late = [n for n in shown if running(n)]
            for n in late:
                for r in running(n):
                    board.set(r, state="failed")
        finally:
            for proc, _ in follows.values():
                proc.terminate()
    for n in failed:
        if n in exited:
            progress.pointer(
                f"{short(shown[n])}: its container exited while loading; "
                f"`tt model logs {shown[n].bundle}`"
            )
            if n in follows and follows[n][1].path.stat().st_size:
                progress.pointer(f"the end of {progress.shown(follows[n][1].path)}:")
                progress.tail(follows[n][1].path)
            continue
        progress.pointer(f"{short(shown[n])} did not start; the end of {progress.shown(starts[n][1])}:")
        progress.tail(starts[n][1])
    if failed:
        raise SystemExit(1)
    if late:
        logs = "; ".join(
            f"`tt model logs {shown[n].bundle} --follow`" for n in late
        )
        progress.pointer(f"not answering after {progress.duration(timeout_s)}: {logs}")
        raise SystemExit(1)


class Weights:
    """A bundle's weights download, measured: the repos its manifest lists (tt-model's pulled
    copy) and their bytes so far in the Hugging Face cache `tt serve` downloads into, partial
    files included. `progress` is (0, 0) until both are known."""

    def __init__(self, bundle: str):
        self.bundle = bundle
        self.repos: list[tuple[str, str]] = []
        self.total = 0
        self.unknown = False

    def _manifest(self) -> list[tuple[str, str]]:
        cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
        path = cache / "tt-model" / "pulled" / self.bundle.replace("/", "__") / "tt_kernel_manifest.json"
        try:
            manifest = json.loads(path.read_text())
        except (OSError, ValueError):
            return []
        entries = [manifest.get("weights") or {}, *(manifest.get("auxiliary_weights") or [])]
        return [(w["repo_id"], w.get("revision") or "main") for w in entries if w.get("repo_id")]

    def progress(self) -> tuple[int, int]:
        if not self.total and not self.unknown:
            self.total = self._total()
            self.unknown = not self.total  # offline, gated, no manifest: the bar falls back to time
        if not self.total:
            return 0, 0
        hub = model_cache() / "hub"
        done = 0
        for repo, _ in self.repos:
            blobs = hub / f"models--{repo.replace('/', '--')}" / "blobs"
            with contextlib.suppress(OSError):
                done += sum(f.stat().st_size for f in blobs.iterdir() if f.is_file())
        return min(done, self.total), self.total

    def _total(self) -> int:
        from huggingface_hub import HfApi
        from huggingface_hub.errors import HfHubHTTPError

        self.repos = self._manifest()
        try:
            return sum(
                f.size or 0
                for repo, rev in self.repos
                for f in HfApi().model_info(repo, revision=rev, files_metadata=True).siblings or []
            )
        except (HfHubHTTPError, httpx.HTTPError, OSError):
            return 0


def _cold(bundle: str) -> bool:
    """Whether BUNDLE's next boot is cold: tt-model has no device caches for it yet (a first
    boot, or one after `tt model rm`), so it compiles and captures everything from scratch."""
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "tt-model" / bundle.split("/")[-1]
    return not cache.is_dir() or not any(cache.iterdir())


BOOT_TIMES = Path("data/boot-times.json")
"""Per bundle, boot kind (cold, warm) and model, the seconds each boot stage took on its last
boot of that kind."""


def _boot_times() -> dict[str, dict[str, dict[str, float]]]:
    try:
        return json.loads(BOOT_TIMES.read_text())
    except (OSError, ValueError):
        return {}


def _save_boot_times(took: dict) -> None:
    BOOT_TIMES.parent.mkdir(parents=True, exist_ok=True)
    BOOT_TIMES.write_text(json.dumps(took, indent=1) + "\n")


MCP_INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "ttdr-up", "version": "0"},
    },
}


def _up(http: httpx.Client, name: str, url: str) -> bool:
    """The engine counts as up only when an MCP handshake succeeds; other apps on any 2xx/3xx."""
    if name == "engine":
        r = http.post(url, json=MCP_INIT, headers={"accept": "application/json, text/event-stream"})
        return r.status_code == 200
    return http.get(url).status_code < 400


def wait(urls: dict[str, str], timeout_s: float = 600) -> dict[str, bool]:
    """A row per app endpoint until each answers, or the timeout."""
    deadline, status = time.time() + timeout_s, dict.fromkeys(urls, False)
    with httpx.Client(timeout=5) as http, progress.Board(dict(zip(urls, urls))) as board:
        for name in urls:
            board.set(name, detail="starting")
        while not all(status.values()) and time.time() < deadline:
            for name, url in urls.items():
                if status[name]:
                    continue
                try:
                    status[name] = _up(http, name, url)
                except httpx.HTTPError:
                    pass
                if status[name]:
                    board.set(name, detail="answering", state="done")
            if not all(status.values()):
                time.sleep(3)
        for name, ok in status.items():
            if not ok:
                board.set(name, detail="not answering", state="failed")
    return status


BUILT_FROM = (
    "src/ttdr", "docker", "workers", "patches", "scripts/setup-aiq.sh",
    "pyproject.toml", "uv.lock", "README.md", "hatch_build.py", ".dockerignore",
)
"""What the app images are built from (compose.yaml's build contexts)."""
AIQ_PATCHED = Path("external/aiq/.ttdr-patches")
"""The patch set external/aiq was cloned with: scripts/setup-aiq.sh writes aiq_patches() there."""
HASHED = re.compile(r"[0-9a-f]{12}")


def _digest(files: list[Path], named: bool = False) -> str:
    """The first 12 hex digits of a SHA-256 over FILES' bytes (and, if NAMED, their paths)."""
    h = hashlib.sha256()
    for f in files:
        if named:
            h.update(f"{f}\0".encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def app_version() -> str:
    """The app images' tag: a digest of the files they are built from, so a new ttdr (a new
    pin) builds its own images instead of running the ones an earlier one built."""
    files = []
    for top in map(Path, BUILT_FROM):
        found = sorted(top.rglob("*")) if top.is_dir() else [top]
        files += [f for f in found if f.is_file() and "__pycache__" not in f.parts]
    return _digest(files, named=True)


def image_tag() -> str:
    """The tag `ttdr up` gives the app images: TTDR_VERSION if set, else app_version()."""
    return os.environ.get("TTDR_VERSION") or app_version()


def aiq_patches() -> str:
    """The AI-Q patch set's digest, as scripts/setup-aiq.sh computes it."""
    files = [*sorted(Path("patches/aiq").glob("*.patch")), Path("scripts/setup-aiq.sh")]
    return _digest([f for f in files if f.is_file()])


def _aiq_source() -> None:
    """external/aiq cloned with the current patches. A staged home's clone is ttdr's own and is
    cloned again when the patches changed; a checkout's may hold work, so it only gets a note."""
    aiq = AIQ_PATCHED.parent
    if aiq.exists() and (AIQ_PATCHED.read_text().strip() if AIQ_PATCHED.exists() else "") != aiq_patches():
        if Path(home.STAMP).exists():
            shutil.rmtree(aiq)
        else:
            progress.note("external/aiq has other patches than patches/aiq: "
                          "`rm -rf external/aiq && scripts/setup-aiq.sh` to rebuild the UI from these")
    if not aiq.exists():
        with progress.step("AI-Q source") as detail:
            _logged(["scripts/setup-aiq.sh"], LOGS / "setup-aiq.log")
            detail("cloned and patched")


def _prune_images(current: str) -> None:
    """Remove app images an earlier ttdr built (digest tags), unless a container still uses them."""
    listed = subprocess.run(
        ["docker", "images", "--format", "{{.Repository}}:{{.Tag}}", "--filter", "reference=ttdr/*"],
        capture_output=True, text=True, check=False,
    ).stdout.split()
    old = [i for i in listed if HASHED.fullmatch(i.rsplit(":", 1)[-1]) and not i.endswith(f":{current}")]
    if old:
        subprocess.run(["docker", "image", "rm", *old], capture_output=True, check=False)


def compose_env(
    recipe: Recipe, path: Path | None = None, chosen: dict[str, int] | None = None
) -> dict[str, str]:
    """Recipe values and CHOSEN ports Compose needs, written to .env (Compose reads it
    automatically). The engine loads the same recipe file, overlays included. Page links in
    citations use TTDR_PAGES_URL from the environment: the UI's address as browsers reach it,
    plus /pages."""
    chosen = chosen or ports.APP
    mcp = urlparse(recipe.services.mcp)
    pages = f"http://localhost:{chosen['ui']}/pages"
    env = {
        "TTDR_RECIPE": str(path or "recipe.toml"),
        "TTDR_ENGINE_URL": f"{mcp.scheme}://{mcp.netloc}",
        "TTDR_PAGES_URL": os.environ.get("TTDR_PAGES_URL", pages),
        "AIQ_AUTO_TOOL_CHOICE": "1" if recipe.features.auto_tool_choice else "0",
        "TTDR_UID": str(os.getuid()),
        "TTDR_GID": str(os.getgid()),
        "TTDR_VERSION": image_tag(),
        **{var: str(chosen[n]) for n, var in PORT_ENV.items() if n in chosen},
    }
    ocr = recipe.role("ocr")
    if not ocr:
        return {**env, "TTDR_OCR_BACKEND": "paddle"}
    return {**env, "TTDR_OCR_BACKEND": "llm", "TTDR_OCR_URL": ocr.url, "TTDR_OCR_MODEL": ocr.model}


def write_env(values: dict[str, str], env: Path = Path(".env")) -> None:
    """Update the recipe's keys in .env, keeping lines it doesn't own (API keys added by hand)."""
    kept = [
        line
        for line in (env.read_text().splitlines() if env.exists() else [])
        if line.split("=", 1)[0].strip() not in values
    ]
    env.write_text(
        "".join(f"{line}\n" for line in kept) + "".join(f"{k}={v}\n" for k, v in values.items())
    )


def _running() -> set[str]:
    """Compose services running now."""
    ps = ["docker", "compose", "ps", "--status", "running", "--format", "{{.Service}}"]
    return set(subprocess.run(ps, capture_output=True, text=True, check=False).stdout.split())


def held(recipe: Recipe, last: dict[str, int]) -> dict[str, int]:
    """Ports our own services hold now, where `ttdr up` LAST put them: running Compose
    services, and models that answer as the recipe's."""
    where = {n: last.get(n, p) for n, p in ports.defaults(recipe).items()}
    running = _running()
    answering = {
        c.name.split(" ")[0] for c in asyncio.run(health.run(ports.apply(recipe, where))) if c.ok
    }

    def ours(name: str) -> bool:
        model = name.removeprefix(ports.MODEL)
        return model in answering if model != name else OWNER[name] in running

    return {n: p for n, p in where.items() if ours(n)}


def place(recipe: Recipe) -> tuple[Recipe, dict[str, int]]:
    """RECIPE (with its own ports) on ports free for it, recorded for every later load."""
    wanted = ports.defaults(recipe)
    chosen = ports.assign(wanted, held(recipe, ports.read()), spans=ports.spans(recipe))
    chosen |= ports.members(recipe, chosen)  # a cohost bundle's members move with their host
    ports.write(chosen)
    for name, port in chosen.items():
        if name in wanted and port != wanted[name]:
            progress.note(f"{name}: port {wanted[name]} is taken, using {port}")
    return ports.apply(recipe, chosen), chosen


def up(
    recipe: Recipe, build: bool, log, path: Path | None = None
) -> tuple[dict[str, bool], dict[str, int]]:
    """RECIPE with its own ports (`recipe.load(path, moved=False)`): `ttdr up` places them."""
    progress.phases("Models", "App")
    try:
        status, chosen = _start(recipe, build, log, path)
    except SystemExit:
        progress.finish(ok=False)
        raise
    progress.finish(ok=all(status.values()))
    return status, chosen


def _start(recipe: Recipe, build: bool, log, path: Path | None) -> tuple[dict[str, bool], dict[str, int]]:
    from ttdr.recipe import name_of

    recipe, chosen = place(recipe)
    env = compose_env(recipe, path, chosen)
    write_env(env)  # before serving: `ttdr down` after a failed start stops this recipe's models
    serve_models(recipe, log, name=name_of(path) if path else "")
    progress.heading("Starting the app", phase="App")
    LOGS.mkdir(parents=True, exist_ok=True)
    _aiq_source()
    aiq_config.write(recipe)
    for d in ("data/corpus/library", "data/aiq/app"):  # else Docker creates them as root
        Path(d).mkdir(parents=True, exist_ok=True)
    services = app_services(recipe)
    flags = ["--build"] if build else []
    with progress.step("App containers") as detail:
        detail(", ".join(services))
        _logged(
            ["docker", "compose", "--profile", "app", "up", "-d", *flags, *services],
            LOGS / "compose.log",
        )
    if version := env.get("TTDR_VERSION"):
        _prune_images(version)
    urls = {"engine": recipe.services.mcp}
    urls |= {s: f"http://127.0.0.1:{chosen[APP[s][0]]}{APP[s][1]}" for s in services if APP[s]}
    return wait(urls), chosen


def _logged(cmd: list[str], path: Path) -> None:
    """Run a noisy command with its output in a log; on failure, show the log's end."""
    with path.open("w") as out:
        code = subprocess.run(cmd, stdout=out, stderr=out, check=False).returncode
    if code:
        progress.pointer(f"`{' '.join(cmd[:4])} …` failed; the end of {progress.shown(path)}:")
        progress.tail(path)
        raise SystemExit(code)


def down(recipe: Recipe, keep_models: bool = False) -> None:
    """Remove the app containers, stop the data services (Qdrant, Redis, SearXNG; their
    volumes keep the indexes and history) and, unless kept, the recipe's models."""
    LOGS.mkdir(parents=True, exist_ok=True)
    with progress.step("App and data services") as detail:
        _logged(
            ["docker", "compose", "--profile", "app", "rm", "--stop", "--force", *APP],
            LOGS / "compose.log",
        )
        _logged(["docker", "compose", "stop", *DATA], LOGS / "compose.log")
        detail("stopped; the data is kept")
    if keep_models:
        return
    served = recipe.served()
    cohosted = {c for m in served.values() for c in m.cohosts}  # stopped with their host
    hosts = {n: m for n, m in served.items() if m.bundle and n not in cohosted}
    running = _running_bundles()
    with progress.Board({n: m.model.split("/")[-1] for n, m in hosts.items()}) as board:
        for name, m in hosts.items():
            if not is_running(m.bundle, running):
                board.set(name, detail="not running", state="done")
                continue
            with (LOGS / "stop.log").open("a") as out:
                stop = ["tt", "model", "stop", m.bundle]
                code = subprocess.run(stop, stdout=out, stderr=out, check=False).returncode
            if code:  # keep stopping the others
                board.set(name, detail=f"see {progress.shown(LOGS / 'stop.log')}", state="failed")
            else:
                board.set(name, detail="stopped", state="done")
    if any(board.state(n) == "failed" for n in hosts):
        raise SystemExit(1)


def is_running(bundle: str, running: set[str]) -> bool:
    """Whether a recipe's bundle is among the running ones (their repo labels). A local build
    (a path to its tt_kernel_manifest.json) is matched by its package name, which is the
    last part of the repo it will be pushed to."""
    if bundle in running:
        return True
    path = Path(bundle).expanduser()
    if path.suffix != ".json" or not path.is_file():
        return False
    try:
        name = json.loads(path.read_text()).get("name")
    except (OSError, ValueError):
        return False
    return bool(name) and name in {r.rsplit("/", 1)[-1] for r in running}


def _containers() -> dict[str, str]:
    """tt-model's running containers, {bundle: container id}, read off their labels."""
    label = "org.tenstorrent.tt-model"
    listed = subprocess.run(
        [
            "docker",
            "ps",
            "--filter",
            f"label={label}",
            "--format",
            f'{{{{.Label "{label}.repo"}}}} {{{{.ID}}}}',
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    pairs = (line.split() for line in listed.stdout.splitlines())
    return {p[0]: p[1] for p in pairs if len(p) == 2}


def _running_bundles() -> set[str]:
    """The bundles tt-model is serving."""
    return set(_containers())


def _follow(bundle: str, path: Path) -> tuple[subprocess.Popen, "_Tail"] | None:
    """The boot log of BUNDLE's container, followed into PATH (`docker logs --follow`) and
    read as it grows; None when no container of it runs."""
    found = [c for repo, c in _containers().items() if is_running(bundle, {repo})]
    if not found:
        return None
    with path.open("w") as out:
        proc = subprocess.Popen(
            ["docker", "logs", "--follow", found[0]], stdout=out, stderr=subprocess.STDOUT
        )
    return proc, _Tail(path)


class _Tail:
    """The lines a growing log has gained since the last call. tqdm's carriage-return
    repaints count as lines; a partial last line waits for its end."""

    def __init__(self, path: Path):
        self.path, self.at, self.rest = path, 0, b""

    def lines(self) -> list[str]:
        try:
            with self.path.open("rb") as f:
                f.seek(self.at)
                data = f.read()
        except OSError:
            return []
        self.at += len(data)
        *lines, self.rest = re.split(rb"\r\n|\r|\n", self.rest + data)
        return [line.decode(errors="replace") for line in lines]
