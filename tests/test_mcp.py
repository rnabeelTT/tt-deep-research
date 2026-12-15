import asyncio
from pathlib import Path

from ttdr import mcp_server, recipe
from ttdr.engine import web
from ttdr.engine.evidence import Evidence, web_id

RECIPE = recipe.load(Path(__file__).parents[1] / "recipe.toml", moved=False)  # not the ports a real `ttdr up` recorded
EV = Evidence(web_id("https://a"), "web", "T", "https://a", "snippet")


class FakeEngine:
    def __init__(self):
        self.calls = []

    async def search(self, query, sources, k, corpus=None):
        self.calls.append(query)
        return [EV]

    async def fetch(self, url, focus, k):
        raise TimeoutError

    async def get(self, ids):
        return [EV] if EV.id in ids else []


def _call(server, tool, args):
    return str(asyncio.run(server.call_tool(tool, args)))


def test_search_returns_evidence_ids_and_nudges_on_repeat():
    server = mcp_server.build(RECIPE, FakeEngine())
    first = _call(server, "search", {"query": "Blackhole  memory"})
    again = _call(server, "search", {"query": "blackhole memory"})
    assert f"[{EV.id}]" in first and "already ran" not in first
    assert "already ran this exact search" in again


def test_fetch_errors_are_reported_not_raised():
    server = mcp_server.build(RECIPE, FakeEngine())
    assert "Could not fetch" in _call(server, "fetch_page", {"url": "https://x"})


def test_get_evidence_by_id():
    server = mcp_server.build(RECIPE, FakeEngine())
    assert "snippet" in _call(server, "get_evidence", {"ids": [EV.id]})


class FakeEmbedder:
    """Query and documents embedded as fixed 2-D vectors."""

    def __init__(self, vecs):
        self.vecs = vecs

    async def queries(self, texts, task=None):
        return self.vecs[:1]

    async def documents(self, docs):
        return self.vecs[1 : 1 + len(docs)]


def test_rerank_drops_weak_and_duplicate_results():
    results = [{"url": u, "title": u, "content": u} for u in ("good", "dupe", "other", "junk")]
    vecs = [[1, 0], [0.95, 0.31], [0.95, 0.31], [0.85, -0.53], [0.3, 0.95]]
    ranked = asyncio.run(web.rerank(FakeEmbedder(vecs), "q", results))
    assert [r["url"] for r, _ in ranked] == ["good", "other"]


def test_tools_follow_the_recipe(tmp_path):
    names = lambda r: {t.name for t in asyncio.run(mcp_server.build(r, FakeEngine()).list_tools())}
    assert "verify" in names(RECIPE)
    path = tmp_path / "minimal.toml"
    path.write_text(
        f'extends = "{Path(__file__).parents[1]}/recipe.toml"\n'
        '[roles]\ndecide = ""\nrerank = ""\n[services]\nsearxng = ""\ncode = ""\n'
        "[features]\nocr = false\nui = false\n"
    )
    minimal = recipe.load(path)
    assert names(minimal) == {
        "search",
        "fetch_page",
        "read_page",
        "get_evidence",
        "find_in_document",
        "open_pages",
    }
    out = _call(mcp_server.build(minimal, FakeEngine()), "search", {"query": "x"})
    assert "Web search is off" in out


def test_scoped_servers_pin_search_to_their_source():
    names = lambda scope: {
        t.name for t in asyncio.run(mcp_server.build(RECIPE, FakeEngine(), scope).list_tools())
    }
    assert names("web") == {"search", "fetch_page", "get_evidence", "verify"} & names("all")
    assert "fetch_page" not in names("corpus") and "open_pages" in names("corpus")

    engine = FakeEngine()
    engine.search = lambda q, sources, k, corpus=None: engine.calls.append(sources) or _ev()
    _call(mcp_server.build(RECIPE, engine, "corpus"), "search", {"query": "x"})
    assert engine.calls == ["corpus"]


async def _ev():
    return [EV]


def test_corpus_urls_become_page_links_when_configured(monkeypatch):
    doc = Evidence("3M_2018_10K#p59.0", "corpus", "3M", "corpus://3M_2018_10K#page=60", "t")
    assert "URL: corpus://3M_2018_10K#page=60" in mcp_server._format([doc])
    monkeypatch.setenv(mcp_server.PAGES_ENV, "http://ui:3000/pages/")
    assert "URL: http://ui:3000/pages/3M_2018_10K/60" in mcp_server._format([doc])


def test_token_guard_rejects_missing_or_wrong_tokens():
    seen = []

    async def app(scope, receive, send):
        seen.append(scope["path"])

    sent = []

    async def send(msg):
        sent.append(msg)

    guarded = mcp_server.require_token(app, "s3cret")

    def call(headers):
        sent.clear()
        asyncio.run(guarded({"type": "http", "path": "/mcp", "headers": headers}, None, send))
        return sent[0]["status"] if sent else 200

    assert call([]) == 401
    assert call([(b"authorization", b"Bearer nope")]) == 401
    assert call([(b"authorization", b"Bearer s3cret")]) == 200 and seen == ["/mcp"]


def test_repeat_nudge_expires(monkeypatch):
    server = mcp_server.build(RECIPE, FakeEngine())
    clock = [1000.0]
    monkeypatch.setattr(mcp_server.time, "monotonic", lambda: clock[0])
    _call(server, "search", {"query": "blackhole memory"})
    clock[0] += mcp_server.REPEAT_WINDOW_S + 1
    assert "already ran" not in _call(server, "search", {"query": "blackhole memory"})


def test_researchers_get_document_tools_only_when_asked():
    from langchain_core.tools import StructuredTool

    from ttdr.harness import DeepAgentsHarness

    names = ["search", "fetch_page", "read_page", "get_evidence", "find_in_document", "open_pages"]
    tools = [StructuredTool.from_function(lambda: "", name=n, description=n) for n in names]

    def researcher_tools(doc_tools):
        h = DeepAgentsHarness(RECIPE, doc_tools=doc_tools)
        captured = {}
        from ttdr import harness

        real = harness.create_deep_agent
        harness.create_deep_agent = lambda **kw: captured.update(kw)
        try:
            h.agent(tools)
        finally:
            harness.create_deep_agent = real
        return {t.name for t in captured["subagents"][0]["tools"]}

    assert "find_in_document" not in researcher_tools(False)
    assert {"find_in_document", "open_pages"} <= researcher_tools(True)


def test_searxng_falls_back_to_brave_when_the_defaults_return_nothing(monkeypatch):
    import asyncio

    from ttdr.engine import web

    asked = []

    async def searxng(http, base, query, **params):
        asked.append(params)
        return [{"url": "https://a"}] if params else []

    monkeypatch.setattr(web, "searxng", searxng)
    assert asyncio.run(web.results(None, "searxng", "http://s", "q")) == [{"url": "https://a"}]
    assert asked == [{}, {"engines": web.SEARXNG_FALLBACK}]


def test_text_documents_get_a_readable_page_instead_of_a_404(monkeypatch):
    from starlette.testclient import TestClient

    class Corpus:
        async def page_png(self, doc, page):
            return b"PNG" if doc == "report" else None

        def text_pages(self, doc):
            return (
                [["Rosa slipped in aisle 7.", "No cone."], ["Okoro saw the spill <early>."]]
                if doc == "intake"
                else None
            )

    class Clients:
        corpus = Corpus()

    engine = FakeEngine()
    engine.clients = Clients()
    source = {"store": "OneDrive", "web_url": "https://onedrive.live.com/x"}
    origin = {"file_name": "Client intake interview.docx", "source": source}
    monkeypatch.setattr(mcp_server.library, "origins", lambda: {"intake": origin})
    app = mcp_server.build(RECIPE, engine).streamable_http_app()
    with TestClient(app) as c:
        assert c.get("/pages/report/1").headers["content-type"] == "image/png"
        r = c.get("/pages/intake/2")
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
        assert "<title>Client intake interview.docx</title>" in r.text
        assert '<section id="p2" class="cited">' in r.text and "&lt;early&gt;" in r.text
        assert 'href="https://onedrive.live.com/x"' in r.text and "Imported from OneDrive" in r.text
        assert c.get("/pages/intake/3").status_code == 404
        assert c.get("/pages/nothing/1").status_code == 404
