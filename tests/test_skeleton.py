import asyncio
import json
import re
from pathlib import Path

import httpx
import pytest

from ttdr import boot, health, recipe
from ttdr.clients import client, connect

RECIPE = recipe.load(Path(__file__).parents[1] / "recipe.toml", moved=False)  # not the ports a real `ttdr up` recorded
SPLIT = recipe.load(Path(__file__).parents[1] / "recipes/ornith-35b.toml", moved=False)  # not the ports a real `ttdr up` recorded
"""Three bundles on their own chips, served with tt (the default until 2026-12)."""


def _mock(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_default_recipe_serves_one_cohost_bundle_and_split_serves_three():
    assert list(RECIPE.served()) == ["ornith", "qwen3vl_embed", "reranker"]
    assert RECIPE.llm.cohosts == ["qwen3vl_embed", "reranker"] and RECIPE.llm.chips == "0-3"
    assert RECIPE.decide == RECIPE.llm and RECIPE.embed.vision and RECIPE.llm.vision
    assert SPLIT.llm.profile == "p300"
    assert list(SPLIT.served()) == ["ornith", "qwen3vl_embed", "reranker"]


def test_embedder_calls_endpoint_from_recipe():
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2]}]})

    async def go():
        async with _mock(handler) as http:
            return await connect(RECIPE, http).embed.embed(["x"])

    assert asyncio.run(go()) == [[0.1, 0.2]]
    req = seen[0]
    assert str(req.url) == "http://localhost:8005/v1/embeddings"
    assert b'"model":"Qwen/Qwen3-VL-Embedding-8B"' in req.read()


def test_decider_posts_systemone():
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/v1/systemone"
        return httpx.Response(200, json={"answers": {"q": {"noul": 0.9}}})

    async def go():
        async with _mock(handler) as http:
            return await client(http, RECIPE.models["laya"]).ask("s", {"q": {"type": "noul"}})

    assert asyncio.run(go())["q"]["noul"] == 0.9


def test_failed_probe_is_reported_not_raised():
    async def boom() -> str:
        raise ConnectionError("refused")

    check = asyncio.run(health._timed("x", boom()))
    assert not check.ok and "refused" in check.detail


def test_recipe_overlay_swaps_llm_and_judge_follows(gpt_oss):
    r = gpt_oss
    assert r.llm.model == "openai/gpt-oss-20b"
    assert r.llm.url == RECIPE.llm.url
    assert r.judge == r.llm
    assert list(r.served()) == ["gpt-oss", "qwen3vl_embed", "reranker"]


def test_llm_applies_recipe_sampling_and_request_overrides(gpt_oss):
    bodies = []

    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.read()))
        return httpx.Response(200, json={"choices": []})

    async def go():
        async with _mock(handler) as http:
            llm = connect(RECIPE, http).llm
            await llm.chat([])
            await llm.chat([], temperature=0)

    asyncio.run(go())
    assert bodies[0]["top_k"] == 20 and bodies[0]["temperature"] == 0.6
    assert bodies[1]["temperature"] == 0 and bodies[1]["top_k"] == 20
    assert gpt_oss.llm.sampling == {"temperature": 1.0, "top_k": 20, "top_p": 1.0}


def test_up_serves_models_from_the_recipe():
    from ttdr.stack import serve_command

    assert serve_command(SPLIT.llm) == [
        "tt",
        "serve",
        "raahemnabeel/ornith-1.5-35b-a3b",
        "--yes",
        "--port",
        "8000",
        "--detach",
        "--profile",
        "p300",
        "--",
        "--device-id",
        "0,1",
        "--max-num-batched-tokens",
        "262144",
    ]
    assert serve_command(SPLIT.embed)[-2:] == ["--device-id", "2"]
    templated = SPLIT.llm.model_copy(update={"chat_template": "configs/mine.jinja"})
    assert serve_command(templated)[-4:-2] == ["--chat-template", "/hf/ttdr/mine.jinja"]
    unpinned = SPLIT.embed.model_copy(update={"chips": None})
    assert serve_command(unpinned)[-3:] == ["--port", "8005", "--detach"]
    # A cohost group too: tt serves it with the tt-model it pins.
    assert serve_command(RECIPE.llm) == [
        "tt", "serve", "raahemnabeel/cohost-qwen38-27b-dflash-qwen3vl", "--yes", "--port",
        "8000", "--detach", "--profile", "vision", "--", "--device-id", "0,1,2,3",
    ]


def test_recipe_chips_become_tt_model_device_ids():
    from ttdr.stack import device_ids

    assert [device_ids(c) for c in ("0-1", "2", "0-3", "0,2-3")] == ["0,1", "2", "0,1,2,3", "0,2,3"]


def _serve_fakes(monkeypatch, tmp_path, returncode=0):
    """Fake tt serve processes and endpoints that answer on the second health check."""
    from ttdr import stack

    monkeypatch.chdir(tmp_path)
    events: list[str] = []
    monkeypatch.setattr(stack, "_running_bundles", set)  # no container listing in tests

    class Proc:
        def __init__(self, cmd, stdout, **_):
            self.bundle, self.returncode = cmd[2], returncode
            stdout.write("pulling…\ncontainer exited\n")
            events.append(f"start {self.bundle}")

        def poll(self):
            events.append(f"poll {self.bundle}")
            return self.returncode

    names = ["ornith", "qwen3vl_embed", "reranker"]
    rounds = iter([set(), set()])

    async def health_run(_recipe):
        answering = next(rounds, set(names))
        return [type("C", (), {"name": n, "ok": n in answering})() for n in names]

    monkeypatch.setattr(stack, "preflight", lambda *a: None)
    monkeypatch.setattr(stack.health, "run", health_run)
    monkeypatch.setattr(stack.subprocess, "Popen", Proc)
    monkeypatch.setattr(stack.subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(stack.time, "sleep", lambda s: None)
    times = iter(range(0, 10_000, 11))  # each tick is past the 10 s between health checks
    monkeypatch.setattr(stack.time, "time", lambda: next(times))
    return stack, events, names


def test_up_starts_pinned_models_together_and_waits_for_all(monkeypatch, tmp_path):
    """Every model has its chips, so all three serves run at once (none waits on another),
    each logging to its own file; then ttdr up waits until each answers."""
    stack, events, names = _serve_fakes(monkeypatch, tmp_path)
    stack.serve_models(SPLIT, lambda m: None)
    assert [e.split()[0] for e in events[:3]] == ["start"] * 3  # all started before any polled
    assert all((tmp_path / "data/logs" / f"serve-{n}.log").exists() for n in names)


def test_up_times_the_load_from_when_downloads_finish(monkeypatch, tmp_path):
    """A serve that downloads for longer than the load timeout still gets the whole timeout to
    load: a first pull of a large bundle is not a failed boot."""
    stack, _, names = _serve_fakes(monkeypatch, tmp_path)
    state = {"polls": 0}

    class Downloading:
        def __init__(self, cmd, stdout, **_):
            self.returncode = None

        def poll(self):
            state["polls"] += 1
            if state["polls"] > 3 * 40:  # three serves download for 40 rounds (the fake clock: ~2,600 s)
                self.returncode = 0
            return self.returncode

    async def health_run(_recipe):
        if state["polls"] > 3 * 40:
            state["loading_checks"] = state.get("loading_checks", 0) + 1
        done = state.get("loading_checks", 0) > 5  # answers a few hundred s into loading
        return [type("C", (), {"name": n, "ok": done})() for n in names]

    monkeypatch.setattr(stack.subprocess, "Popen", Downloading)
    monkeypatch.setattr(stack.health, "run", health_run)
    stack.serve_models(SPLIT, lambda m: None, timeout_s=1000)  # the downloads alone outlast it


def test_up_stops_at_a_failed_start_and_shows_its_log(monkeypatch, tmp_path, capsys):
    stack, _, _ = _serve_fakes(monkeypatch, tmp_path, returncode=1)
    with pytest.raises(SystemExit) as err:
        stack.serve_models(SPLIT, lambda m: None)
    assert err.value.code == 1
    shown = capsys.readouterr().err
    assert "✗ Ornith-1.5-35B-A3B" in shown and "did not start" in shown
    assert "container exited" in shown  # the end of its log


BOOT = """\
2026-12-15 20:13:51.734 | info     |          Device | Opening user mode device driver (tt_cluster.cpp:235)
2026-12-15 20:13:52,913 tt_cohost INFO cohost mesh P150x4 open: 4 devices
2026-12-15 20:14:12,472 tt_cohost INFO cohost: embed load_model: loaded
2026-12-15 20:14:12,473 tt_cohost INFO cohost: rerank load_model: loaded
2026-12-15 20:16:20,338 tt_cohost INFO cohost: qwen38 load_model: +11.74 GiB/chip DRAM (total 20.30); L1 held 94.1 KiB/core
2026-12-15 20:18:43,171 tt_cohost INFO cohost: embed compiled
2026-12-15 20:24:45,747 tt_cohost INFO cohost: rerank compiled
2026-12-15 20:24:45,749 tt_cohost INFO cohost: qwen38 compiled
2026-12-15 20:25:18,339 tt_cohost INFO cohost: qwen38 traces captured
2026-12-15 20:25:23,431 tt_cohost INFO cohost: embed traces captured
2026-12-15 20:25:23,440 tt_cohost INFO cohost: rerank traces captured
2026-12-15 20:25:28,211 tt_cohost INFO cohost: embed ready on port 20005
2026-12-15 20:25:40,216 tt_cohost INFO cohost: qwen38 ready on port 20000
cohost: all members ready
"""
"""The default bundle's boot, as its container logs it (trimmed: tests/test_boot.py)."""


def _cohost_fakes(monkeypatch, tmp_path, boot_log: str):
    """The default recipe's one cohost bundle, its container's log arriving a line a tick;
    every model answers once the log is out."""
    stack, _, names = _serve_fakes(monkeypatch, tmp_path)
    lines = boot_log.splitlines()
    followed = []

    class Dripping:
        def __init__(self, path):
            self.path = path
            path.write_text(boot_log)

        def lines(self):
            return [lines.pop(0)] if lines else []

    def follow(bundle, path):
        followed.append(bundle)
        return type("Docker", (), {"terminate": lambda self: followed.append("stopped")})(), Dripping(path)

    async def health_run(_recipe):
        return [type("C", (), {"name": n, "ok": followed and not lines})() for n in names]

    monkeypatch.setattr(stack.progress.console, "width", 200)  # a line per row, unwrapped
    monkeypatch.setattr(stack, "_running_bundles", lambda: {RECIPE.llm.bundle})
    monkeypatch.setattr(stack, "_follow", follow)
    monkeypatch.setattr(stack.health, "run", health_run)
    return stack, followed


def test_up_shows_each_cohosted_model_at_its_own_stage(monkeypatch, tmp_path, capsys):
    """One bundle serves three models: each gets a row, and (no terminal) a plain line per stage
    its container's log shows it reach, then ✓."""
    stack, followed = _cohost_fakes(monkeypatch, tmp_path, BOOT)
    stack.serve_models(RECIPE, lambda m: None)
    shown = capsys.readouterr().err
    assert f"{RECIPE.llm.bundle} on chips 0-3: Qwen3.8-27B, Qwen3-VL-Embedding-8B, Qwen3-VL-Reranker-8B" in shown
    rows = [line.split()[:2] for line in shown.splitlines() if line[:1] in "·✓"]
    assert rows.index(["·", "Qwen3-VL-Embedding-8B"]) < rows.index(["✓", "Qwen3.8-27B"])
    for model in ("Qwen3.8-27B", "Qwen3-VL-Embedding-8B", "Qwen3-VL-Reranker-8B"):
        lines = [line for line in shown.splitlines() if line.split()[1:2] == [model]]
        stages = [line.split(" · ")[1].rsplit("  ", 1)[0] for line in lines if line.startswith("·")]
        assert stages[-5:] == ["loading weights", "compiling", "capturing traces", "starting its server", "server up"]
        assert lines[-1].startswith("✓") and "chips 0-3 · ready" in lines[-1]
    assert "20.3 GiB/chip" in shown  # the group's DRAM, on its host's row
    assert followed == [RECIPE.llm.bundle, "stopped"]  # one docker logs, ended with the wait


def test_up_shows_the_boot_log_of_a_container_that_exits(monkeypatch, tmp_path, capsys):
    stack, _ = _cohost_fakes(monkeypatch, tmp_path, BOOT.split("cohost: rerank")[0] + "TT_THROW out of memory\n")
    listings = iter([{RECIPE.llm.bundle}] * 3)
    monkeypatch.setattr(stack, "_running_bundles", lambda: next(listings, set()))

    async def nothing_answers(_recipe):
        return []

    monkeypatch.setattr(stack.health, "run", nothing_answers)
    with pytest.raises(SystemExit) as err:
        stack.serve_models(RECIPE, lambda m: None)
    assert err.value.code == 1
    shown = capsys.readouterr().err
    assert "✗ Qwen3-VL-Reranker-8B" in shown and "container exited while" in shown
    assert f"`tt model logs {RECIPE.llm.bundle}`" in shown
    assert "boot-ornith.log" in shown and "TT_THROW out of memory" in shown  # the end of its log


def test_instructed_embedder_sends_the_instruction_with_queries_only():
    bodies = []

    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.read()))
        return httpx.Response(200, json={"data": [{"embedding": [1.0]}]})

    async def go():
        async with _mock(handler) as http:
            c = connect(RECIPE, http)
            await c.embed.queries(["what?"])
            await c.embed.documents([("ACME_2020_10K", "revenue")])
            return c.corpus.store.collection

    assert asyncio.run(go()) == "chunks_qwen3vl"
    assert bodies[0]["input"] == ["what?"] and bodies[0]["instruction"].startswith("Given")
    assert bodies[1]["input"] == ["ACME_2020_10K\nrevenue"] and "instruction" not in bodies[1]


def test_prompted_embedder_wraps_queries_and_documents():
    bodies = []

    def handler(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.read()))
        return httpx.Response(200, json={"data": [{"embedding": [1.0]}]})

    async def go():
        async with _mock(handler) as http:
            e = client(http, RECIPE.models["embeddinggemma"])
            await e.queries(["what?"], task="search result")
            await e.documents([("ACME", "revenue")])

    asyncio.run(go())
    assert bodies[0]["input"] == ["task: search result | query: what?"]
    assert bodies[1]["input"] == ["title: ACME | text: revenue"]


@pytest.mark.parametrize("args, aiq", [([], False), (["--aiq"], True)])
def test_up_runs_ai_q_beside_deep_agents_only_when_asked(monkeypatch, args, aiq):
    from typer.testing import CliRunner

    from ttdr import cli, ports, stack

    started = []
    monkeypatch.setattr(
        stack, "up", lambda r, *_: started.append(r) or ({"engine": True}, ports.APP)
    )
    result = CliRunner().invoke(cli.app, ["up", *args])
    assert result.exit_code == 0, result.output
    services = stack.app_services(started[0])
    assert ("aiq" in services and "ui" in services) is aiq and "deepagents" in services


def test_is_running_matches_a_local_build_by_its_name(tmp_path):
    import json

    from ttdr import stack

    running = {"raahemnabeel/cohost-inkling-2-mini-qwen3vl"}
    assert stack.is_running("raahemnabeel/cohost-inkling-2-mini-qwen3vl", running)
    manifest = tmp_path / "tt_kernel_manifest.json"
    manifest.write_text(json.dumps({"name": "cohost-inkling-2-mini-qwen3vl"}))
    assert stack.is_running(str(manifest), running)
    manifest.write_text(json.dumps({"name": "cohost-gptoss-120b-qwen3vl"}))
    assert not stack.is_running(str(manifest), running)
    assert not stack.is_running("raahemnabeel/other", running)


def test_up_stops_waiting_when_a_loading_container_exits(monkeypatch):
    """A detached container that dies while loading fails `ttdr up` at once, not at its timeout."""
    from ttdr import recipe as rec
    from ttdr import stack

    r = rec.load("recipes/cohost-ornith-35b.toml")
    shown = {n: m for n, m in r.served().items() if m.cohosts}
    clock = iter(range(0, 10_000, 11))
    monkeypatch.setattr(stack.time, "time", lambda: next(clock))
    monkeypatch.setattr(stack.time, "sleep", lambda s: None)

    async def nothing_answers(recipe):
        return []

    monkeypatch.setattr(stack.health, "run", nothing_answers)
    listings = iter([{m.bundle for m in shown.values()}, set()])
    monkeypatch.setattr(stack, "_running_bundles", lambda: next(listings, set()))
    monkeypatch.setattr(stack, "_follow", lambda *a: None)  # no docker logs in tests
    with pytest.raises(SystemExit):
        stack._watch(r, shown, {}, {}, timeout_s=1800)
    assert next(clock) < 600  # a few checks (the fake clock moves on every read), not 1,800 s of them


def test_up_serves_then_starts_the_app_and_waits_for_each_endpoint(monkeypatch, tmp_path, capsys):
    """`ttdr up` end to end with its models served and the app's endpoints answering: every
    endpoint is checked the way it is in a real run (the engine by an MCP handshake)."""
    from ttdr import stack

    monkeypatch.chdir(tmp_path)
    (tmp_path / "external/aiq").mkdir(parents=True)
    asked = []

    def answer(req: httpx.Request) -> httpx.Response:
        asked.append(req.method)
        return httpx.Response(200)

    real_client = httpx.Client
    monkeypatch.setattr(stack.httpx, "Client", lambda **kw: real_client(transport=httpx.MockTransport(answer), **kw))
    monkeypatch.setattr(stack, "place", lambda r: (r, {"ui": 3000, "api": 8200}))
    monkeypatch.setattr(stack, "serve_models", lambda *a, **k: None)
    monkeypatch.setattr(stack.aiq_config, "write", lambda r: None)
    monkeypatch.setattr(stack, "write_env", lambda env: None)
    monkeypatch.setattr(stack, "compose_env", lambda *a: {})
    monkeypatch.setattr(stack, "_logged", lambda cmd, path: None)
    monkeypatch.setattr(stack, "APP", {"ui-deepagents": ("ui", "/"), "deepagents": ("api", "/ok")})
    monkeypatch.setattr(stack, "app_services", lambda r: ["ui-deepagents", "deepagents"])
    status, _ = stack.up(RECIPE, False, lambda m: None)
    assert status == {"engine": True, "ui-deepagents": True, "deepagents": True}
    assert "POST" in asked  # the engine's handshake
    assert "✓ engine" in capsys.readouterr().err


def test_a_start_that_fails_serving_leaves_its_recipe_for_down(monkeypatch, tmp_path):
    """`ttdr down` after a failed `ttdr up --recipe X` stops X's models, not the default's."""
    from ttdr import recipe as rec
    from ttdr import stack

    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("OPENAI_API_KEY=k\nTTDR_RECIPE=recipe.toml\n")
    monkeypatch.setattr(stack, "place", lambda r: (r, {"ui": 3000, "api": 8200}))

    def fail(*a, **k):
        raise SystemExit(1)

    monkeypatch.setattr(stack, "serve_models", fail)
    with pytest.raises(SystemExit):
        stack.up(SPLIT, False, lambda m: None, Path("recipes/ornith-35b.toml"))
    assert rec.started() == "recipes/ornith-35b.toml"
    assert "OPENAI_API_KEY=k" in (tmp_path / ".env").read_text()


@pytest.mark.parametrize("cached", [False, True])
def test_a_boot_keeps_each_models_stage_times_for_its_next_boot_of_the_same_kind(monkeypatch, tmp_path, cached):
    """A bundle with no device caches yet boots cold (compiles everything); one with them, warm.
    Each kind keeps its own times, so a cold boot doesn't slow the bar of the warm ones after."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    if cached:
        caches = tmp_path / "cache/tt-model" / RECIPE.llm.bundle.split("/")[-1]
        caches.mkdir(parents=True)
        (caches / "tensors").mkdir()
    stack, _ = _cohost_fakes(monkeypatch, tmp_path, BOOT)
    stack.serve_models(RECIPE, lambda m: None)
    took = json.loads((tmp_path / "data/boot-times.json").read_text())[RECIPE.llm.bundle]
    assert set(took) == {"warm" if cached else "cold"}
    models = took["warm" if cached else "cold"]
    assert set(models) == {"ornith", "qwen3vl_embed", "reranker"}
    assert all(set(stages) == set(boot.BOOT[:-1]) for stages in models.values())


def test_a_bundles_download_is_measured_on_disk_against_its_repos_sizes(monkeypatch, tmp_path):
    from ttdr import stack

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    pulled = tmp_path / "cache/tt-model/pulled/ns__bundle"
    pulled.mkdir(parents=True)
    (pulled / "tt_kernel_manifest.json").write_text(json.dumps({
        "weights": {"repo_id": "org/big", "revision": "abc"},
        "auxiliary_weights": [{"repo_id": "org/small", "revision": "def"}],
    }))
    blobs = tmp_path / "hf/hub/models--org--big/blobs"
    blobs.mkdir(parents=True)
    (blobs / "done").write_bytes(b"x" * 300)
    (blobs / "part.incomplete").write_bytes(b"x" * 100)
    sizes = {("org/big", "abc"): [600, 200], ("org/small", "def"): [200]}

    class Api:
        def model_info(self, repo, revision, files_metadata):
            return type("Info", (), {"siblings": [type("F", (), {"size": n})() for n in sizes[repo, revision]]})()

    monkeypatch.setattr("huggingface_hub.HfApi", Api)
    assert stack.Weights("ns/bundle").progress() == (400, 1000)


def test_a_download_it_cannot_size_leaves_the_bar_to_time(monkeypatch, tmp_path):
    from ttdr import stack

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "nothing-pulled"))
    weights = stack.Weights("ns/bundle")
    assert weights.progress() == (0, 0)
    assert weights.unknown  # and it doesn't ask again


def test_the_app_images_are_tagged_by_what_they_are_built_from(monkeypatch, tmp_path):
    from ttdr import stack

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TTDR_VERSION", raising=False)
    (tmp_path / "src/ttdr").mkdir(parents=True)
    (tmp_path / "src/ttdr/ui_server.py").write_text("v1")
    first = stack.app_version()
    (tmp_path / "src/ttdr/__pycache__").mkdir()
    (tmp_path / "src/ttdr/__pycache__/ui_server.pyc").write_text("compiled")
    assert stack.app_version() == first and re.fullmatch(r"[0-9a-f]{12}", first)
    (tmp_path / "src/ttdr/ui_server.py").write_text("v2")
    assert stack.app_version() != first
    assert stack.compose_env(RECIPE)["TTDR_VERSION"] == stack.app_version()
    monkeypatch.setenv("TTDR_VERSION", "ab-llm")  # set by hand: kept
    assert stack.compose_env(RECIPE)["TTDR_VERSION"] == "ab-llm"


def test_image_tag_says_which_images_this_ttdr_runs(monkeypatch, tmp_path):
    """tt compares it with the running app's images to tell an app an earlier ttdr started."""
    from typer.testing import CliRunner

    from ttdr import cli, stack

    monkeypatch.chdir(tmp_path)  # ttdr enters its home: restored afterwards
    monkeypatch.setenv("PWD", str(tmp_path))
    monkeypatch.setenv("TTDR_HOME", str(tmp_path))
    monkeypatch.delenv("TTDR_VERSION", raising=False)
    (tmp_path / "src/ttdr").mkdir(parents=True)
    (tmp_path / "src/ttdr/ui_server.py").write_text("v1")
    result = CliRunner().invoke(cli.app, ["image-tag"])
    assert result.exit_code == 0 and result.output == stack.app_version() + "\n"
    monkeypatch.setenv("TTDR_VERSION", "ab-llm")
    assert CliRunner().invoke(cli.app, ["image-tag"]).output == "ab-llm\n"


@pytest.mark.parametrize("staged, stamp, recloned", [
    (True, "old", True),
    (True, None, True),  # cloned before the stamp existed
    (True, "current", False),
    (False, "old", False),  # a checkout's clone may hold work: a note instead
])
def test_the_ai_q_source_is_cloned_again_when_its_patches_change(
    monkeypatch, tmp_path, capsys, staged, stamp, recloned
):
    from ttdr import home, stack

    monkeypatch.chdir(tmp_path)
    (tmp_path / "patches/aiq").mkdir(parents=True)
    (tmp_path / "patches/aiq/0001-a.patch").write_text("a")
    (tmp_path / "external/aiq").mkdir(parents=True)
    (tmp_path / "external/aiq/work").write_text("x")
    if staged:
        (tmp_path / home.STAMP).write_text("")
    if stamp:
        current = stack.aiq_patches()
        (tmp_path / stack.AIQ_PATCHED).write_text(current if stamp == "current" else "0" * 12)
    ran = []
    monkeypatch.setattr(stack, "LOGS", tmp_path)
    monkeypatch.setattr(stack, "_logged", lambda cmd, path: ran.append(cmd))
    stack._aiq_source()
    assert bool(ran) == recloned and (tmp_path / "external/aiq/work").exists() != recloned
    assert ("rm -rf external/aiq" in capsys.readouterr().err) == (not staged)


def test_images_an_earlier_ttdr_built_are_removed(monkeypatch):
    from ttdr import stack

    calls = []

    def run(cmd, **_):
        calls.append(cmd)
        listed = "ttdr/ui:0123456789ab ttdr/ui:caceb0301272 ttdr/ui:dev ttdr/engine:ab-llm"
        return type("Done", (), {"stdout": listed})()

    monkeypatch.setattr(stack.subprocess, "run", run)
    stack._prune_images("caceb0301272")
    assert calls[-1] == ["docker", "image", "rm", "ttdr/ui:0123456789ab"]
