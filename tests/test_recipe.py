from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from ttdr import aiq_config, recipe
from ttdr.clients import connect
from ttdr.stack import app_services

ROOT = Path(__file__).parents[1]
RECIPE = recipe.load(ROOT / "recipe.toml", moved=False)  # not the ports a real `ttdr up` recorded
SPLIT = recipe.load(ROOT / "recipes/ornith-35b.toml", moved=False)  # not the ports a real `ttdr up` recorded

MINIMAL = """
extends = "{root}/recipe.toml"
[roles]
decide = ""
rerank = ""
[services]
searxng = ""
code = ""
[features]
ocr = false
ui = false
"""


def minimal(tmp_path):
    """The smallest stack as an overlay: LLM + embedder only, corpus search only, no UI."""
    path = tmp_path / "minimal.toml"
    path.write_text(MINIMAL.format(root=ROOT))
    return recipe.load(path)


def test_minimal_overlay_removes_roles_services_and_features(tmp_path):
    r = minimal(tmp_path)
    assert r.decide is None and r.services.searxng is None
    assert list(r.served()) == ["ornith", "qwen3vl_embed"]
    assert app_services(r) == ["engine"]
    assert app_services(RECIPE) == [
        "engine",
        "deepagents",
        "ui-deepagents",
        "ocr",
        "pyrun",
    ]  # one UI
    assert connect(r, httpx.AsyncClient()).decide is None


def test_roles_are_checked_against_model_kinds():
    data = RECIPE.model_dump()
    with pytest.raises(ValidationError, match="needs a decide or chat or check model"):
        recipe.Recipe.model_validate(
            {**data, "roles": {**data["roles"], "decide": "embeddinggemma"}}
        )
    with pytest.raises(ValidationError, match="missing required roles: embed"):
        recipe.Recipe.model_validate({**data, "roles": {"llm": "ornith"}})
    with pytest.raises(ValidationError, match="unknown role"):
        recipe.Recipe.model_validate({**data, "roles": {**data["roles"], "summarize": "laya"}})


def test_legacy_recipes_from_old_runs_still_load():
    legacy = {
        "version": "0.1.0",
        "models": {
            k: {k2: v for k2, v in m.model_dump().items() if k2 != "kind"}
            for k, m in (("llm", RECIPE.llm), ("embed", RECIPE.embed))
        },
        "services": RECIPE.services.model_dump(),
    }
    r = recipe.Recipe.model_validate(legacy)
    assert r.llm.model == RECIPE.llm.model and r.roles == {"llm": "llm", "embed": "embed"}


def test_aiq_config_follows_the_llm_and_its_reasoning_control(gpt_oss):
    ornith = aiq_config.render(RECIPE)["llms"]
    assert ornith["planner_llm"]["model_name"] == RECIPE.llm.model
    assert ornith["agent_llm"]["extra_body"] == {
        "top_k": 20,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    gptoss = aiq_config.render(gpt_oss)["llms"]
    assert gptoss["agent_llm"]["extra_body"] == {"top_k": 20, "reasoning_effort": "high"}
    assert gptoss["planner_llm"]["extra_body"]["reasoning_effort"] == "low"
    assert gptoss["writer_llm"]["temperature"] == 1.0


def test_features_reach_compose_through_env(overlay):
    from ttdr.stack import compose_env

    assert compose_env(RECIPE)["AIQ_AUTO_TOOL_CHOICE"] == "1"
    forced = overlay("[features]\nauto_tool_choice = false\n")
    assert compose_env(forced)["AIQ_AUTO_TOOL_CHOICE"] == "0"
    assert compose_env(RECIPE)["TTDR_OCR_BACKEND"] == "paddle"
    assert compose_env(RECIPE)["TTDR_RECIPE"] == "recipe.toml"
    assert (
        compose_env(RECIPE, Path("recipes/cohost-ornith-35b.toml"))["TTDR_RECIPE"]
        == "recipes/cohost-ornith-35b.toml"
    )


def test_decide_can_be_the_llm():
    r = RECIPE
    assert r.decide.kind == "chat" and r.decide.model == r.llm.model
    assert "laya" not in r.served()


def test_claim_checker_verifies_but_cannot_triage(minicheck):
    r = minicheck
    assert r.decide.kind == "check" and r.decide.bundle is None
    assert "laya" not in r.served()
    data = r.model_dump()
    with pytest.raises(ValidationError, match="triage needs a decide or chat model"):
        recipe.Recipe.model_validate({**data, "features": {**data["features"], "triage": True}})


def test_default_serves_a_reranker_on_chip_3_with_ornith_verifying(tmp_path):
    r = RECIPE
    assert list(r.served()) == ["ornith", "qwen3vl_embed", "reranker"]
    assert r.roles["decide"] == "ornith"
    reranker = connect(r, httpx.AsyncClient()).rerank
    assert reranker.instruction and reranker.query_template == "{query}"
    assert connect(minimal(tmp_path), httpx.AsyncClient()).rerank is None


def test_corpus_catalog_reaches_mcp_harness_and_aiq():
    import asyncio

    from ttdr import mcp_server

    assert "- unidoc: Energy and construction" in RECIPE.corpus_catalog()
    tools = asyncio.run(mcp_server.build(RECIPE, object()).list_tools())
    search = next(t for t in tools if t.name == "search")
    assert "financebench: Annual and quarterly reports" in search.description
    cfg = aiq_config.render(RECIPE)
    docs = next(s for s in cfg["functions"]["data_sources"]["sources"] if s["id"] == "documents")
    assert "unidoc:" in docs["description"]
    assert cfg["function_groups"]["web"]["server"]["url"].endswith("/mcp/web")


def test_keyed_web_search_needs_its_key(monkeypatch):
    from ttdr.recipe import Services

    s = Services(qdrant="q", redis="r", mcp="m", searxng="http://sx", web_search="brave")
    monkeypatch.delenv("BRAVE_API_KEY", raising=False)
    assert s.web() == "searxng"
    monkeypatch.setenv("BRAVE_API_KEY", "k")
    assert s.web() == "brave"
    assert Services(qdrant="q", redis="r", mcp="m").web() is None


def test_env_update_keeps_keys_added_by_hand(tmp_path):
    from ttdr.stack import write_env

    env = tmp_path / ".env"
    env.write_text("TAVILY_API_KEY=k\nTTDR_RECIPE=old.toml\n")
    write_env({"TTDR_RECIPE": "recipe.toml"}, env)
    assert env.read_text() == "TAVILY_API_KEY=k\nTTDR_RECIPE=recipe.toml\n"


def test_every_recipe_is_served_with_tt_and_needs_a_tt_that_runs_cohost_bundles(monkeypatch):
    from ttdr import stack

    split = recipe.load(ROOT / "recipes/ornith-35b.toml")
    default = recipe.load(ROOT / "recipe.toml")
    assert not any(m.cohosts for m in split.served().values())  # chips 0-1, 2, 3
    assert default.llm.cohosts  # one bundle on chips 0-3
    for r in (split, default):
        assert all(stack.serve_command(m)[:2] == ["tt", "serve"] for m in r.served().values())
    have, version = {"docker", "git", "tt"}, "tt 1.3.0\n"
    monkeypatch.setattr(stack.shutil, "which", lambda t: t if t in have else None)
    monkeypatch.setattr(
        stack.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 0, "stdout": version})
    )
    assert stack.missing_tools(split) == stack.missing_tools(default) == []
    version = "tt 1.2.2\n"  # its tt-model pin predates cohost bundles
    assert stack.missing_tools(default) == ["tt"]
    assert stack._fix("tt").startswith("this is tt 1.2.2; tt 1.3.0 or newer")
    assert stack.missing_tools(default, {"ornith": True}) == []  # already serving: nothing to run
    have.discard("tt")
    assert stack.missing_tools(split) == ["tt"]
    assert "uv tool install tenstorrent" in stack._fix("tt")


def test_up_says_when_docker_or_the_model_cache_is_out_of_reach(monkeypatch, tmp_path):
    from ttdr import stack

    monkeypatch.setattr(stack.shutil, "which", lambda t: t)
    monkeypatch.setattr(stack.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 1}))
    cache = tmp_path / "models"
    cache.mkdir(mode=0o555)
    monkeypatch.setenv("HF_HOME", str(cache))
    ornith = SPLIT.models["ornith"].model_copy(update={"chat_template": "configs/mine.jinja"})
    templated = SPLIT.model_copy(update={"models": {**SPLIT.models, "ornith": ornith}})
    problems = stack.access_problems(templated)
    assert len(problems) == 2 and "docker" in problems[0] and str(cache) in problems[1]
    assert len(stack.access_problems(templated, {"ornith": True})) == 1  # up: nothing to stage
    assert len(stack.access_problems(SPLIT)) == 1  # no chat template: nothing to stage


def test_recipes_resolve_by_name_or_path(monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.delenv("TTDR_RECIPE", raising=False)
    monkeypatch.setattr(recipe, "started", lambda: None)  # not this checkout's .env
    assert recipe.resolve(None) == Path("recipe.toml")
    assert recipe.resolve("default") == Path("recipe.toml")
    assert recipe.resolve(recipe.DEFAULT_NAME) == Path("recipe.toml")
    assert recipe.resolve("ornith-35b") == Path("recipes/ornith-35b.toml")
    assert recipe.resolve("recipes/cohost-ornith-35b.toml") == Path(
        "recipes/cohost-ornith-35b.toml"
    )
    assert recipe.load("ornith-35b").llm.model == "ornith-ai/Ornith-1.5-35B-A3B"


def test_catalog_says_what_each_recipe_serves_and_where(monkeypatch):
    monkeypatch.chdir(ROOT)
    recipes = {r["name"]: r for r in recipe.catalog()}
    default, cohost = recipes[recipe.DEFAULT_NAME], recipes["cohost-ornith-35b"]
    assert default["bundles"] == ["raahemnabeel/cohost-qwen38-27b-dflash-qwen3vl"]
    assert {m["cohosted_with"] for m in default["models"]} == {None, "ornith"}
    assert cohost["bundles"] == ["raahemnabeel/cohost-ornith-35b-qwen3vl"]
    # Overlays that put the LLM on its own chips drop the default's cohosts.
    for name in ("ornith-35b", "inkling-2-mini-split"):
        assert len(recipes[name]["bundles"]) == 3
        assert [m["chips"] for m in recipes[name]["models"]] == ["0-1", "2", "3"]
    # Overlays don't inherit a description, and `ttdr recipes` lists only described ones.
    assert all(r["description"] for r in recipes.values())


def test_template_effort_switches_thinking_in_template_kwargs():
    from ttdr.recipe import Model

    m = Model(kind="chat", model="m", url="http://x/v1", reasoning="template_effort")
    assert m.request_settings(True)["extra_body"] == {
        "chat_template_kwargs": {"reasoning_effort": 0.9}
    }
    assert m.request_settings(False)["extra_body"] == {
        "chat_template_kwargs": {"reasoning_effort": "none"}
    }
    assert m.request_settings()["extra_body"] == {}


def test_cohost_bundle_refuses_serve_args(tmp_path):
    """tt-model takes no member flags for a cohost bundle: they would be dropped without a word."""
    path = tmp_path / "flags.toml"
    path.write_text(
        f'extends = "{Path("recipes/cohost-ornith-35b.toml").resolve()}"\n'
        '[models.ornith]\nserve_args = ["--max-num-batched-tokens", "4096"]\n'
    )
    with pytest.raises(ValidationError, match="cohost bundle, which takes no serve_args"):
        recipe.load(path)


def test_commands_use_the_recipe_the_app_was_started_with(monkeypatch, tmp_path):
    """`ttdr up --recipe X` records X in .env: research, health and down use it after that, and
    `ttdr up` without --recipe still means the default."""
    from typer.testing import CliRunner

    from ttdr import cli, stack

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TTDR_RECIPE", raising=False)
    assert recipe.started() is None and recipe.resolve(None) == Path("recipe.toml")
    (tmp_path / ".env").write_text("KEY=1\nTTDR_RECIPE=recipes/ornith-35b.toml\n")
    assert recipe.started() == "recipes/ornith-35b.toml"
    assert recipe.resolve(None) == Path("recipes/ornith-35b.toml")
    monkeypatch.setenv("TTDR_RECIPE", "recipes/inkling-2-mini-split.toml")  # the environment wins
    assert recipe.resolve(None) == Path("recipes/inkling-2-mini-split.toml")
    monkeypatch.delenv("TTDR_RECIPE")
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(recipe, "started", lambda: "recipes/ornith-35b.toml")
    started = []
    monkeypatch.setattr(stack, "up", lambda r, b, log, path: started.append(path) or ({}, {}))
    CliRunner().invoke(cli.app, ["up"])
    assert started == [Path("recipe.toml")]
