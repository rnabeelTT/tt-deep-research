import asyncio
import json

import pytest
from starlette.testclient import TestClient

from ttdr import ui_server
from ttdr.history import ChatHistory

PASSAGES = (
    "[W1a2b3c4d.1] Capex news\nURL: https://x.org/a\nCapex was $1.5B.\n\n"
    "[3M_2018_10K#p59.0] 3M 2018 10-K\nURL: corpus://3M_2018_10K#page=60\nPurchases of PP&E"
)
REPORT = "# Capex\nCapex was $1.5B [W1a2b3c4d.1].\n\n## Sources\n- [W1a2b3c4d.1] Capex news"
RUN = [
    ("plan", {"report": True, "subquestions": 2, "tool_calls": 4}),
    ("todos", {"todos": [{"content": "Find capex", "status": "in_progress"}]}),
    ("researcher.start", {"id": "tA", "subagent": "researcher", "question": "Find capex"}),
    ("tool.start", {"id": "s1", "agent": "tA", "name": "search", "input": {"query": "capex"}}),
    ("tool.end", {"id": "s1", "agent": "tA", "name": "search", "output": PASSAGES}),
    ("researcher.end", {"id": "tA", "notes": "- Capex $1.5B [W1a2b3c4d.1]"}),
    ("report", {"report": REPORT}),
]


class FakeHarness:
    def __init__(self, sources, gate=None):
        self.sources, self.gate = sources, gate

    async def run(self, question, events):
        for kind, data in RUN:
            if self.gate and kind == "report":
                await self.gate.wait()
            events(kind, data)
            await asyncio.sleep(0)


def message(query, sources=("web", "documents")):
    text = json.dumps({"query": query, "data_sources": list(sources)})
    return {
        "type": "user_message",
        "schema_type": "chat_stream",
        "id": "m1",
        "conversation_id": "c1",
        "content": {"messages": [{"role": "user", "content": [{"type": "text", "text": text}]}]},
        "timestamp": "2026-11-03T00:00:00Z",
    }


def sse(client, path):
    events, frame = [], {}
    with client.stream("GET", path) as r:
        for line in r.iter_lines():
            if not line:
                if frame:
                    events.append(frame)
                frame = {}
            elif line.startswith("id: "):
                frame["id"] = int(line[4:])
            elif line.startswith("event: "):
                frame["event"] = line[7:]
            elif line.startswith("data: "):
                frame["data"] = json.loads(line[6:])
    return events


@pytest.fixture
def made():
    return []


@pytest.fixture
def client(made):
    def make(sources, corpora, conversation):
        made.append(FakeHarness(sources))
        made[-1].corpora = corpora
        made[-1].conversation = conversation
        return made[-1]

    with TestClient(ui_server.build(make)) as c:
        yield c


def submit(client, query="What was capex?", sources=("web", "documents")):
    with client.websocket_connect("/websocket") as ws:
        ws.send_json(message(query, sources))
        reply = ws.receive_json()
    assert reply["type"] == "system_response_message" and reply["parent_id"] == "m1"
    escalation = json.loads(reply["content"])
    assert escalation["type"] == "job_escalation" and escalation["kind"] == "deep_research"
    return escalation["job_id"]


def test_chat_message_escalates_to_a_job_that_streams_the_run(client):
    job = submit(client)
    events = sse(client, f"/v1/jobs/async/job/{job}/stream")
    names = [e["event"] for e in events]
    assert names[0] == "stream.start" and events[0]["data"] == {"job_id": job}
    assert events[-1] == {
        **events[-1],
        "event": "job.status",
        "data": {"data": {"status": "success"}},
    }
    by = {}
    for e in events:
        by.setdefault(e["event"], []).append(e["data"])

    agents = [w for w in by["workflow.start"] if w["metadata"]["agent_id"] == "tA"]
    assert agents[0]["name"] == "researcher" and agents[0]["data"] == {"input": "Find capex"}
    [end] = [w for w in by["workflow.end"] if w["id"] == "tA"]
    assert end["data"]["output"].startswith("- Capex")
    [tool_end] = by["tool.end"]
    assert tool_end["data"]["output"] == PASSAGES
    assert tool_end["metadata"] == {"workflow": "researcher", "agent_id": "tA"}
    assert by["tool.start"][0]["data"]["input"] == {"query": "capex"}

    artifacts = [a["data"] for a in by["artifact.update"]]
    [todo] = [a for a in artifacts if a["type"] == "todo"]
    assert todo["content"] == [{"id": "0", "content": "Find capex", "status": "in_progress"}]
    sources = {a["url"]: a["content"] for a in artifacts if a["type"] == "citation_source"}
    assert sources == {
        "https://x.org/a": "[W1a2b3c4d.1] Capex news\nCapex was $1.5B.",
        "corpus://3M_2018_10K#page=60": "[3M_2018_10K#p59.0] 3M 2018 10-K\nPurchases of PP&E",
    }
    assert [a["url"] for a in artifacts if a["type"] == "citation_use"] == ["https://x.org/a"]
    [output] = [a for a in artifacts if a["type"] == "output"]
    assert output == {"type": "output", "content": REPORT, "output_category": "final_report"}

    ids = [e["id"] for e in events if "id" in e]
    assert ids == list(range(1, len(ids) + 1))
    report = client.get(f"/v1/jobs/async/job/{job}/report").json()
    assert report == {"job_id": job, "has_report": True, "report": REPORT}
    assert client.get(f"/v1/jobs/async/job/{job}").json()["status"] == "success"


def test_the_job_answers_in_the_ui_conversation(client, made):
    submit(client)
    assert made[-1].conversation == "c1"


def test_reconnect_replays_from_the_last_event_id(client):
    job = submit(client)
    full = [e for e in sse(client, f"/v1/jobs/async/job/{job}/stream") if "id" in e]
    rest = [e for e in sse(client, f"/v1/jobs/async/job/{job}/stream/5") if "id" in e]
    assert rest == full[5:]
    tail = sse(client, f"/v1/jobs/async/job/{job}/stream/{full[-1]['id']}")
    assert tail[-1]["event"] == "job.status" and tail[-1]["data"]["data"]["status"] == "success"


def test_live_stream_switches_mode_and_follows_new_events():
    gate = {}

    def make(sources, corpora, conversation):
        gate["event"] = asyncio.Event()
        return FakeHarness(sources, gate["event"])

    with TestClient(ui_server.build(make)) as client:
        job = submit(client)
        client.portal.start_task_soon(_release, gate["event"])
        events = sse(client, f"/v1/jobs/async/job/{job}/stream")
    live = [e["event"] for e in events].index("stream.mode")
    assert events[live]["data"] == {"mode": "live"}
    after = [
        e["data"]["data"].get("type") for e in events[live:] if e["event"] == "artifact.update"
    ]
    assert "output" in after and events[-1]["data"]["data"]["status"] == "success"


async def _release(event):
    await asyncio.sleep(0.1)
    event.set()


@pytest.mark.parametrize(
    "selected, scope, corpora",
    [
        (["web", "documents"], "all", ()),
        (["web"], "web", ()),
        (["documents"], "corpus", ()),
        ([], "all", ()),
        (["docs:contracts"], "corpus", ("contracts",)),
        (["web", "docs:contracts", "docs:library"], "all", ("contracts", "library")),
        (["web", "knowledge_layer"], "web", ()),
        (["docs:contracts", "knowledge_layer"], "corpus", ("contracts",)),
    ],
)
def test_data_sources_choose_the_search_scope(client, made, selected, scope, corpora):
    submit(client, sources=selected)
    assert (made[-1].sources, made[-1].corpora) == (scope, corpora)


def test_data_sources_lists_web_and_documents(client):
    sources = client.get("/v1/data_sources").json()
    assert [(s["id"], s["name"], s["default_enabled"]) for s in sources] == [
        ("web", "Web search", True),
        ("documents", "Our documents", True),
    ]
    assert client.get("/health").status_code == 200


def test_cancel_interrupts_the_job():
    def make(sources, corpora, conversation):
        return FakeHarness(sources, asyncio.Event())

    with TestClient(ui_server.build(make)) as client:
        job = submit(client)
        r = client.post(f"/v1/jobs/async/job/{job}/cancel")
        assert r.json() == {"job_id": job, "status": "interrupted", "cancelled": True}
        events = sse(client, f"/v1/jobs/async/job/{job}/stream")
        assert events[-1]["data"]["data"] == {"status": "interrupted", "error": "cancelled by user"}
        assert client.post(f"/v1/jobs/async/job/{job}/cancel").status_code == 400
        assert client.get("/v1/jobs/async/job/nope").status_code == 404


def test_bad_message_gets_an_error(client):
    with client.websocket_connect("/websocket") as ws:
        ws.send_json({**message(""), "content": {"messages": []}})
        assert ws.receive_json()["type"] == "error_message"


def test_model_replies_fill_the_thinking_trace_and_researchers_fill_the_tasks():
    job = ui_server.Job("j", "q", "all")
    t = ui_server.Translate(job)
    t("researcher.start", {"id": "tA", "subagent": "researcher", "question": "Find capex"})
    reply = {"text": "", "thinking": "Search the 10-K.", "usage": {"prompt_tokens": 5}}
    t("llm", {"agent": "tA", **reply})
    t("researcher.end", {"id": "tA", "notes": "- Capex $1.5B"})
    names = [e for e, _ in job.events]
    start = names.index("llm.start")
    assert names[start : start + 2] == ["llm.start", "llm.end"]  # no text, no chunk
    end = job.events[start + 1][1]
    assert end["metadata"] == {
        "workflow": "researcher",
        "agent_id": "tA",
        "thinking": "Search the 10-K.",
        "usage": {"prompt_tokens": 5},
    }
    todos = [d["data"]["content"] for e, d in job.events if d.get("data", {}).get("type") == "todo"]
    assert [[(x["content"], x["status"]) for x in l] for l in todos] == [
        [("Find capex", "in_progress")],
        [("Find capex", "completed")],
    ]
    assert all(
        "workflow" not in d.get("metadata", {}) for e, d in job.events if e == "artifact.update"
    )

    t("todos", {"todos": [{"content": "Plan", "status": "pending"}]})
    t("researcher.start", {"id": "tB", "subagent": "researcher", "question": "More"})
    last = [d["data"]["content"] for e, d in job.events if d.get("data", {}).get("type") == "todo"]
    assert last[-1] == [{"id": "0", "content": "Plan", "status": "pending"}]

    t("llm", {"agent": None, "text": "Done.", "thinking": "", "usage": {}})
    assert [e for e, _ in job.events[-3:]] == ["llm.start", "llm.chunk", "llm.end"]
    assert job.events[-2][1]["chunk"] == "Done." and job.events[-3][1]["name"] == "planner"


def _app(make, redis, history=None):
    return TestClient(ui_server.build(make, history=history, jobs=ui_server.Jobs(redis, history)))


def _harness(*_):
    return FakeHarness("all")


def test_a_finished_report_outlives_a_restart(redis):
    with _app(_harness, redis) as client:
        job = submit(client)
        before = sse(client, f"/v1/jobs/async/job/{job}/stream")
    assert redis.ttl[f"job:{job}"] == ui_server.TTL_S
    with _app(_harness, redis) as client:  # a new process: nothing in memory
        assert client.get(f"/v1/jobs/async/job/{job}").json()["status"] == "success"
        report = client.get(f"/v1/jobs/async/job/{job}/report").json()
        assert report == {"job_id": job, "has_report": True, "report": REPORT}
        after = sse(client, f"/v1/jobs/async/job/{job}/stream")
    assert [(e["event"], e["data"]) for e in after] == [(e["event"], e["data"]) for e in before]


def test_a_job_running_when_the_server_stops_ends_interrupted_not_missing(redis):
    def make(*_):
        return FakeHarness("all", asyncio.Event())  # never reaches its report

    with _app(make, redis) as client:
        job = submit(client)
    with _app(make, redis) as client:
        status = client.get(f"/v1/jobs/async/job/{job}").json()
        assert (status["status"], status["error"]) == ("interrupted", ui_server.STOPPED)


def test_a_job_whose_process_died_without_saving_its_end_is_interrupted(redis):
    jobs = ui_server.Jobs(redis)
    asyncio.run(jobs.save(ui_server.Job("j1", "What was capex?", "all")))
    job = asyncio.run(ui_server.Jobs(redis).get("j1"))
    assert (job.status, job.error) == ("interrupted", ui_server.GONE)


def _saved_chat(job_id, answer):
    return {
        "id": "c1",
        "messages": [
            {"role": "user", "content": "Compare the A380", "messageType": "user"},
            {
                "role": "assistant",
                "content": answer,
                "messageType": "agent_response",
                "deepResearchJobId": job_id,
            },
        ],
    }


@pytest.mark.parametrize(
    "answer, status, report",
    [("# A380\nreport", "success", "# A380\nreport"), ("", "interrupted", None)],
)
def test_a_job_from_before_jobs_were_kept_is_rebuilt_from_the_saved_chat(
    redis, answer, status, report
):
    history = ChatHistory(redis)
    asyncio.run(history.save("browser-123456", _saved_chat("old", answer)))
    with _app(_harness, redis, history) as client:
        assert client.get("/v1/jobs/async/job/old").json()["status"] == status
        body = client.get("/v1/jobs/async/job/old/report").json()
        assert body["report"] == report
        events = sse(client, "/v1/jobs/async/job/old/stream")
        outputs = [e for e in events if e["event"] == "artifact.update"]
        assert [o["data"]["data"]["content"] for o in outputs] == ([answer] if answer else [])
        assert client.get("/v1/jobs/async/job/never").status_code == 404
    assert "job:old" in redis.strings


class FollowUp(FakeHarness):
    async def run(self, question, events):
        events("route", {"route": "research", "message": "the latter?", "question": "The 747-8?"})
        await super().run(question, events)


def test_a_follow_up_shows_what_it_was_taken_to_mean(redis):
    with _app(lambda *_: FollowUp("all"), redis) as client:
        job = submit(client, "the latter?")
        events = sse(client, f"/v1/jobs/async/job/{job}/stream")
    starts = [e["data"] for e in events if e["event"] == "workflow.start"]
    ends = {e["data"]["name"]: e["data"] for e in events if e["event"] == "workflow.end"}
    assert starts[0]["name"] == "follow-up" and starts[0]["data"] == {"input": "the latter?"}
    assert ends["follow-up"]["data"] == {"output": "new research: The 747-8?"}
    assert starts[1]["name"] == "planner" and starts[1]["data"] == {"input": "The 747-8?"}
