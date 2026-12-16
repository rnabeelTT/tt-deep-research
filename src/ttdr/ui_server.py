"""AI-Q's web UI on the Deep Agents harness: the chat websocket and job API the UI speaks.

Every chat message becomes a deep-research job. The harness runs in a background task and its
run events (ttdr.harness.Progress) become the job's SSE events, kept in memory so a reconnecting
stream replays from its last event ID. Each job is also kept in Redis, as long as the evidence
its report cites, so a report outlives a restart; a job from before that is rebuilt from the
chat the UI saved (ttdr.history). A job a restart cut short ends as interrupted, not missing.

With a document library, each collection with documents is a data source the user can switch
on or off, and the UI's file uploads land in the shared library (every chat's collection).
"""

import asyncio
import base64
import contextlib
import json
import re
import time
import uuid
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket, WebSocketDisconnect

from ttdr.corpus.library import LIBRARY, Library, described
from ttdr.engine.evidence import TTL_S
from ttdr.harness import EVIDENCE_ID
from ttdr.history import OWNER, ChatHistory

HEARTBEAT_S = 15.0
DATA_SOURCES = [
    {"id": "web", "name": "Web search", "description": "Search the public web."},
    {"id": "documents", "name": "Our documents", "description": "The private document corpus."},
]
KNOWLEDGE_LAYER = {"id": "knowledge_layer", "name": "Uploaded files", "description": ""}
"""Its presence turns on the UI's file uploads. The UI also sends it with a chat that has files;
it selects nothing (the Default collection is its own switch, docs:library)."""
DEFAULT_COLLECTION = "Default collection"
DEFAULT_ABOUT = "Where files go unless you pick a collection; shared by all chats."
TASK_CHARS = 200
"""A researcher's task in the Tasks tab: the start of its brief (first sentences are often generic)."""
COLLECTION = "docs:"
"""Data-source ID prefix of one collection."""
PASSAGE = re.compile(
    r"^\[([^\]\s]+)\] (.*)\nURL: (\S+)\n((?:(?!^\[[^\]\s]+\] ).*\n?)*)", re.MULTILINE
)


def scope(selected: list[str]) -> tuple[str, tuple[str, ...]]:
    """The harness's search scope and collections for the UI's data-source selection: web,
    "documents" (every collection) or single collections, the Default collection (docs:library)
    among them, switched on or off per chat like the rest. Nothing selected searches
    everything."""
    corpora = [s.removeprefix(COLLECTION) for s in selected if s.startswith(COLLECTION)]
    web, docs = "web" in selected, bool(corpora) or "documents" in selected
    sources = "all" if web == docs else "web" if web else "corpus"
    return sources, tuple(corpora) if "documents" not in selected else ()


def _now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class Job:
    id: str
    question: str
    sources: str
    corpora: tuple[str, ...] = ()
    conversation: str | None = None
    status: str = "running"
    error: str | None = None
    report: str | None = None
    created: str = field(default_factory=_now)
    started: float = field(default_factory=time.monotonic)
    events: list[tuple[str, dict]] = field(default_factory=list)
    """SSE events in order; an event's ID is its position + 1."""
    changed: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None
    urls: dict[str, str] = field(default_factory=dict)
    """Evidence ID -> URL, for every passage the tools returned."""

    @property
    def done(self) -> bool:
        return self.status != "running"

    def add(self, event: str, data: dict) -> None:
        self.events.append((event, data))
        self.changed.set()
        self.changed = asyncio.Event()

    def finish(self, status: str, error: str | None = None) -> None:
        self.status, self.error = status, error
        self.add("job.status", {"data": {"status": status, **({"error": error} if error else {})}})

    def output(self, report: str) -> None:
        self.report = report
        body = {"id": uuid.uuid4().hex, "timestamp": _now()}
        data = {"type": "output", "content": report, "output_category": "final_report"}
        self.add("artifact.update", {**body, "data": data})


KEPT = ("id", "question", "sources", "corpora", "conversation", "status", "error", "report")
STOPPED = "the server stopped before the research finished"
GONE = "the server restarted before the research finished"


class Jobs:
    """Jobs by ID: in memory while this process holds them, in REDIS (compressed, for TTL_S) so a
    finished one outlives the process. A job neither holds is rebuilt from the UI's saved chat
    (HISTORY): its report if the chat has it, else an interrupted job."""

    def __init__(self, redis=None, history: ChatHistory | None = None):
        self.redis, self.history = redis, history
        self.held: dict[str, Job] = {}

    def add(self, job: Job) -> None:
        self.held[job.id] = job

    def running(self) -> list[Job]:
        return [j for j in self.held.values() if not j.done]

    async def save(self, job: Job) -> None:
        if not self.redis:
            return
        body = {
            **{k: getattr(job, k) for k in KEPT},
            "created": job.created,
            "events": job.events,
            "urls": job.urls,
        }
        packed = base64.b64encode(zlib.compress(json.dumps(body).encode())).decode()
        await self.redis.set(f"job:{job.id}", packed, ex=TTL_S)

    async def get(self, job_id: str, owner: str | None = None) -> Job | None:
        if job := self.held.get(job_id):
            return job
        job = await self._stored(job_id) or await self._rebuilt(job_id, owner)
        if job:
            self.held[job.id] = job
        return job

    async def _stored(self, job_id: str) -> Job | None:
        if not self.redis or not (packed := await self.redis.get(f"job:{job_id}")):
            return None
        body = json.loads(zlib.decompress(base64.b64decode(packed)))
        job = Job(**{k: body[k] for k in KEPT}, created=body["created"], urls=body["urls"])
        job.corpora = tuple(job.corpora)
        job.events = [tuple(e) for e in body["events"]]
        if not job.done:  # a process that stopped without saving its end
            job.finish("interrupted", GONE)
            await self.save(job)
        return job

    async def _rebuilt(self, job_id: str, owner: str | None) -> Job | None:
        if not self.history or not (found := await self.history.job(job_id, owner)):
            return None
        question, answer = found
        job = Job(job_id, question, "all")
        job.add("job.status", {"data": {"status": "running"}})
        if answer:
            job.output(answer)
            job.finish("success")
        else:
            job.finish("interrupted", GONE)
        await self.save(job)
        return job


class Translate:
    """Harness run events -> the UI's SSE events for one job."""

    def __init__(self, job: Job):
        self.job = job
        self.researchers: dict[str, str] = {}
        """Researcher ID (its task call) -> subagent name."""
        self.planned = False
        """The planner wrote its own todo list; until then the researchers are the tasks."""
        self.tasks: dict[str, dict] = {}
        self.question = job.question
        """What the run researches: a follow-up's rewritten question, once routed."""

    def __call__(self, kind: str, data: dict) -> None:
        getattr(self, kind.replace(".", "_"), lambda _: None)(data)

    def _event(self, event: str, id: str, name: str, payload: dict, metadata: dict) -> None:
        body = {"id": id, "name": name, "timestamp": _now(), "data": payload}
        self.job.add(event, {**body, "metadata": metadata})

    def _artifact(self, data: dict, workflow: str | None = None) -> None:
        body = {"id": uuid.uuid4().hex, "timestamp": _now(), "data": data}
        self.job.add(
            "artifact.update",
            {**body, **({"metadata": {"workflow": workflow}} if workflow else {})},
        )

    def route(self, d: dict) -> None:
        """A follow-up: what it was taken to mean, as its own step."""
        self.question = d["question"]
        means = {
            "chat": "a reply, no research",
            "report": "answered from the last report",
            "research": f"new research: {d['question']}",
        }[d["route"]]
        meta = {"agent_id": "follow-up"}
        self._event("workflow.start", "follow-up", "follow-up", {"input": d["message"]}, meta)
        self._event("workflow.end", "follow-up", "follow-up", {"output": means}, meta)

    def plan(self, d: dict) -> None:
        kind = "report" if d["report"] else "short answer"
        budget = f"up to {d['subquestions']} sub-questions, {d['tool_calls']} tool calls each"
        meta = {"agent_id": "planner"}
        self._event("workflow.start", "planner", "planner", {"input": self.question}, meta)
        self._event("workflow.end", "planner", "planner", {"output": f"{kind}: {budget}"}, meta)

    def todos(self, d: dict) -> None:
        self.planned = True
        items = [
            {"id": str(i), "content": t.get("content", ""), "status": t.get("status", "pending")}
            for i, t in enumerate(d["todos"])
        ]
        self._artifact({"type": "todo", "content": items})

    def _task(self, id: str, content: str | None, status: str) -> None:
        if self.planned:
            return
        title = " ".join((content or "").split())
        if len(title) > TASK_CHARS:
            title = title[:TASK_CHARS].rsplit(" ", 1)[0] + "…"
        task = self.tasks.setdefault(id, {"id": str(len(self.tasks)), "content": title})
        task["status"] = status
        self._artifact({"type": "todo", "content": [dict(t) for t in self.tasks.values()]})

    def researcher_start(self, d: dict) -> None:
        self.researchers[d["id"]] = d["subagent"]
        meta = {"agent_id": d["id"]}
        self._event("workflow.start", d["id"], d["subagent"], {"input": d["question"]}, meta)
        self._task(d["id"], d["question"], "in_progress")

    def researcher_end(self, d: dict) -> None:
        name = self.researchers.get(d["id"], "researcher")
        meta = {"agent_id": d["id"]}
        self._event("workflow.end", d["id"], name, {"output": d["notes"]}, meta)
        self._task(d["id"], None, "completed")

    def llm(self, d: dict) -> None:
        """One model reply as the UI's start, chunk and end, back to back, so parallel
        researchers' replies never interleave."""
        agent = d["agent"] or "planner"
        name = "planner" if agent == "planner" else self.researchers.get(agent, "researcher")
        meta = {"workflow": name, "agent_id": agent}
        id = uuid.uuid4().hex
        self.job.add("llm.start", {"id": id, "name": name, "timestamp": _now(), "metadata": meta})
        if d["text"]:
            self.job.add("llm.chunk", {"id": id, "chunk": d["text"], "timestamp": _now()})
        end = {**meta, "thinking": d["thinking"], "usage": d["usage"]}
        body = {"id": id, "name": name, "timestamp": _now(), "data": {"output": d["text"]}}
        self.job.add("llm.end", {**body, "metadata": end})

    def _tool_meta(self, d: dict) -> dict:
        agent = d["agent"] or "planner"
        return {"workflow": self.researchers.get(agent, agent), "agent_id": agent}

    def tool_start(self, d: dict) -> None:
        self._event("tool.start", d["id"], d["name"], {"input": d["input"]}, self._tool_meta(d))

    def tool_end(self, d: dict) -> None:
        self._event("tool.end", d["id"], d["name"], {"output": d["output"]}, self._tool_meta(d))
        workflow = self._tool_meta(d)["workflow"]
        for eid, title, url, text in PASSAGE.findall(d["output"]):
            if eid not in self.job.urls:
                self.job.urls[eid] = url
                content = f"[{eid}] {title.strip()}\n{text.strip()}"
                self._artifact(
                    {"type": "citation_source", "url": url, "content": content}, workflow
                )

    def report(self, d: dict) -> None:
        for eid in dict.fromkeys(EVIDENCE_ID.findall(d["report"])):
            if url := self.job.urls.get(eid):
                self._artifact({"type": "citation_use", "url": url, "content": ""})
        self.job.output(d["report"])


def _frame(event: str, data: dict, id: int | None = None) -> str:
    head = f"id: {id}\n" if id is not None else ""
    return f"{head}event: {event}\ndata: {json.dumps(data)}\n\n"


async def _stream(job: Job, after: int):
    """Events after AFTER, then live ones until the job ends (its final job.status closes it)."""
    yield _frame("stream.start", {"job_id": job.id})
    cursor, live = after, False
    while True:
        waiter = job.changed
        while cursor < len(job.events):
            cursor += 1
            yield _frame(*job.events[cursor - 1], cursor)
        if job.done:
            if after >= len(job.events):
                yield _frame(*job.events[-1], len(job.events))
            return
        if not live:
            live = True
            yield _frame("stream.mode", {"mode": "live"})
        try:
            await asyncio.wait_for(waiter.wait(), HEARTBEAT_S)
        except TimeoutError:
            uptime = round(time.monotonic() - job.started)
            yield _frame("job.heartbeat", {"data": {"uptime_seconds": uptime}})


def build(
    make_harness: Callable[[str, tuple[str, ...], str | None], object],
    library: Library | None = None,
    about: dict[str, str] | None = None,
    history: ChatHistory | None = None,
    jobs: Jobs | None = None,
) -> Starlette:
    """MAKE_HARNESS(sources, corpora, conversation) gives a harness whose search is limited to
    SOURCES ("web", "corpus" or "all") and CORPORA (empty: all), answering in the UI's
    CONVERSATION; its run(question, events=...) is awaited per job. LIBRARY holds the user's
    collections and takes the UI's file uploads; ABOUT describes other corpora (the recipe's).
    HISTORY keeps each browser's chats (ttdr.history); JOBS keeps the jobs (in memory alone if
    not given)."""
    jobs = jobs or Jobs(history=history)
    stopping = False

    async def research(job: Job) -> None:
        job.add("job.status", {"data": {"status": "running"}})
        await jobs.save(job)
        try:
            harness = make_harness(job.sources, job.corpora, job.conversation)
            await harness.run(job.question, events=Translate(job))
        except asyncio.CancelledError:
            job.finish("interrupted", STOPPED if stopping else "cancelled by user")
            raise
        except Exception as e:  # noqa: BLE001 - the UI shows it on the job
            job.finish("failure", f"{type(e).__name__}: {e}")
        else:
            job.finish("success")
        finally:
            await jobs.save(job)

    def submit(question: str, selected: list[str], conversation: str | None) -> Job:
        job = Job(uuid.uuid4().hex, question, *scope(selected), conversation=conversation)
        jobs.add(job)
        job.task = asyncio.create_task(research(job))
        return job

    async def find(request: Request) -> Job | None:
        return await jobs.get(request.path_params["job_id"], request.headers.get(OWNER))

    def missing(request: Request) -> JSONResponse:
        detail = f"Job not found: {request.path_params['job_id']}"
        return JSONResponse({"detail": detail}, status_code=404)

    async def chat(ws: WebSocket) -> None:
        await ws.accept()
        try:
            while True:
                msg = await ws.receive_json()
                if msg.get("type") != "user_message":
                    continue
                try:
                    text = msg["content"]["messages"][-1]["content"][0]["text"]
                    query = json.loads(text) if text.lstrip().startswith("{") else {"query": text}
                    question, selected = query["query"].strip(), query.get("data_sources") or []
                    if not question:
                        raise ValueError("empty query")
                except (KeyError, IndexError, TypeError, ValueError) as e:
                    await ws.send_json(
                        {
                            "type": "error_message",
                            "id": uuid.uuid4().hex,
                            "conversation_id": msg.get("conversation_id"),
                            "content": {"code": "invalid_message", "message": str(e)},
                            "status": "error",
                            "timestamp": _now(),
                        }
                    )
                    continue
                job = submit(question, selected, msg.get("conversation_id"))
                escalation = {"type": "job_escalation", "kind": "deep_research", "job_id": job.id}
                await ws.send_json(
                    {
                        "type": "system_response_message",
                        "id": uuid.uuid4().hex,
                        "parent_id": msg.get("id"),
                        "conversation_id": msg.get("conversation_id"),
                        "content": json.dumps(escalation),
                        "status": "complete",
                        "timestamp": _now(),
                    }
                )
        except WebSocketDisconnect:
            pass

    async def stream(request: Request):
        if not (job := await find(request)):
            return missing(request)
        after = int(request.path_params.get("last_event_id", 0))
        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        return StreamingResponse(
            _stream(job, after), media_type="text/event-stream", headers=headers
        )

    async def status(request: Request):
        if not (job := await find(request)):
            return missing(request)
        body = {"job_id": job.id, "status": job.status, "error": job.error}
        return JSONResponse({**body, "created_at": job.created})

    async def report(request: Request):
        if not (job := await find(request)):
            return missing(request)
        return JSONResponse(
            {"job_id": job.id, "has_report": bool(job.report), "report": job.report}
        )

    async def state(request: Request):
        if not (job := await find(request)):
            return missing(request)
        tools = [
            {"name": d["name"], "output": d["data"]["output"], "timestamp": d["timestamp"]}
            for e, d in job.events
            if e == "tool.end"
        ]
        outputs = (
            [{"type": "output", "content": job.report, "output_category": "final_report"}]
            if job.report
            else []
        )
        artifacts = {"tools": tools, "outputs": outputs}
        return JSONResponse(
            {"job_id": job.id, "has_state": False, "state": None, "artifacts": artifacts}
        )

    async def cancel(request: Request):
        if not (job := await find(request)):
            return missing(request)
        if job.done:
            return JSONResponse({"detail": f"Job not running: {job.id}"}, status_code=400)
        job.task.cancel()
        return JSONResponse({"job_id": job.id, "status": "interrupted", "cancelled": True})

    async def data_sources(_: Request):
        sources = DATA_SOURCES if not library else [DATA_SOURCES[0], *await _collections()]
        return JSONResponse(
            [{"default_enabled": True, **s, "requires_auth": False} for s in sources]
        )

    async def _collections() -> list[dict]:
        """One data source per collection with documents, the Default collection first, then the
        switch for uploads."""
        present = await library.corpus.store.corpora()
        names = present | {n for n, c in library.collections.items() if c.files}
        descriptions = {**described(library.root), **(about or {}), LIBRARY: DEFAULT_ABOUT}
        return [
            *(
                {
                    "id": COLLECTION + n,
                    "name": DEFAULT_COLLECTION if n == LIBRARY else n,
                    "description": descriptions.get(n, ""),
                    "default_enabled": (c := library.collections.get(n)) is None
                    or c.default_enabled,
                }
                for n in sorted(names, key=lambda n: (n != LIBRARY, n))
            ),
            KNOWLEDGE_LAYER,
        ]

    def missing_collection(name: str) -> JSONResponse:
        return JSONResponse({"detail": f"No collection {name!r}"}, status_code=404)

    async def collections(request: Request):
        if request.method == "POST":
            body = await request.json()
            try:
                c = library.create(
                    body.get("name", ""),
                    body.get("description"),
                    body.get("default_enabled", True) is not False,
                )
            except ValueError as e:
                return JSONResponse({"detail": str(e)}, status_code=400)
            return JSONResponse(c.info(), status_code=201)
        return JSONResponse({"collections": [c.info() for c in library.collections.values()]})

    async def collection(request: Request):
        if not (c := library.get(request.path_params["name"])):
            return missing_collection(request.path_params["name"])
        if request.method == "DELETE":
            # Without purge the UI is dropping a chat's collection: documents stay. With purge a
            # named collection is deleted, documents and all.
            if request.query_params.get("purge") != "true":
                return JSONResponse({"deleted": False})
            try:
                gone = await library.remove(request.path_params["name"])
            except KeyError:
                detail = "the Default collection and chats' collections can't be deleted"
                return JSONResponse({"detail": detail}, status_code=400)
            except ValueError as e:
                return JSONResponse({"detail": str(e)}, status_code=409)
            return JSONResponse({"deleted": True, "documents": gone})
        return JSONResponse(c.info())

    async def documents(request: Request):
        if not (c := library.get(request.path_params["name"])):
            return missing_collection(request.path_params["name"])
        if request.method == "GET":
            return JSONResponse({"files": [f.info(c.name) for f in c.files.values()]})
        if request.method == "DELETE":
            ids = (await request.json()).get("file_ids") or []
            return JSONResponse({"deleted": await c.delete(ids)})
        async with request.form(max_files=10_000) as form:
            uploads = [(u.filename or "document", await u.read()) for u in form.getlist("files")]
        if not uploads:
            return JSONResponse({"detail": "no files in the upload"}, status_code=400)
        job = c.add(uploads)
        ids = [f.file_id for f in job.files]
        return JSONResponse({"job_id": job.id, "file_ids": ids, "message": "indexing"})

    async def ingest_status(request: Request):
        if not (job := library.job(request.path_params["job_id"])):
            return JSONResponse({"detail": "Job not found"}, status_code=404)
        return JSONResponse(job.info())

    async def health(_: Request):
        return JSONResponse({"status": "healthy"})

    async def chats(request: Request):
        """The owner's chat history; a POST saves its state document."""
        owner = request.headers.get(OWNER, "")
        try:
            if request.method == "POST":
                await history.save_state(owner, await request.json())
                return JSONResponse({"saved": True})
            return JSONResponse(await history.load(owner))
        except ValueError as e:
            return JSONResponse({"detail": str(e)}, status_code=400)

    async def chat_history(request: Request):
        """Save (POST) or delete one of the owner's conversations."""
        owner, cid = request.headers.get(OWNER, ""), request.path_params["conversation_id"]
        try:
            if request.method == "DELETE":
                await history.delete(owner, cid)
                return JSONResponse({"deleted": True})
            conversation = await request.json()
            if not isinstance(conversation, dict) or conversation.get("id") != cid:
                raise ValueError("expected the conversation whose id is in the path")
            await history.save(owner, conversation)
            return JSONResponse({"saved": True})
        except ValueError as e:
            return JSONResponse({"detail": str(e)}, status_code=400)

    @contextlib.asynccontextmanager
    async def resume(_):
        """Scanned pages still waiting on OCR when the server last stopped; on the way out,
        running jobs end as interrupted, and saved so."""
        nonlocal stopping
        if library:
            library.follow()
        yield
        stopping = True
        running = jobs.running()
        for job in running:
            job.task.cancel()
        await asyncio.gather(*(j.task for j in running), return_exceptions=True)

    job_path = "/v1/jobs/async/job/{job_id}"
    return Starlette(
        routes=[
            WebSocketRoute("/websocket", chat),
            Route(f"{job_path}/stream", stream),
            Route(f"{job_path}/stream/{{last_event_id:int}}", stream),
            Route(job_path, status),
            Route(f"{job_path}/report", report),
            Route(f"{job_path}/state", state),
            Route(f"{job_path}/cancel", cancel, methods=["POST"]),
            Route("/v1/data_sources", data_sources),
            Route("/health", health),
            *(
                [
                    Route("/v1/collections", collections, methods=["GET", "POST"]),
                    Route("/v1/collections/{name}", collection, methods=["GET", "DELETE"]),
                    Route(
                        "/v1/collections/{name}/documents",
                        documents,
                        methods=["GET", "POST", "DELETE"],
                    ),
                    Route("/v1/documents/{job_id}/status", ingest_status),
                ]
                if library
                else []
            ),
            *(
                [
                    Route("/v1/chats", chats, methods=["GET", "POST"]),
                    Route("/v1/chats/{conversation_id}", chat_history, methods=["POST", "DELETE"]),
                ]
                if history
                else []
            ),
        ],
        lifespan=resume,
    )


def serve(recipe, host: str, port: int) -> None:
    import httpx
    import uvicorn
    from redis.asyncio import Redis

    from ttdr.chat import Chat
    from ttdr.clients import connect
    from ttdr.engine.ocr import OcrQueue
    from ttdr.harness import DeepAgentsHarness

    redis = Redis.from_url(recipe.services.redis, decode_responses=True)
    ocr = OcrQueue(redis)
    corpus = connect(recipe, httpx.AsyncClient(timeout=300)).corpus
    library = Library(corpus, ocr=ocr if recipe.features.ocr else None)
    chat = Chat.from_recipe(recipe)
    history = ChatHistory(redis)
    jobs = Jobs(redis, history)

    def make(sources, corpora, conversation):
        harness = DeepAgentsHarness(recipe, sources=sources, corpora=corpora)
        return chat.session(conversation, harness)

    app = build(make, library, recipe.corpora, history, jobs)
    uvicorn.run(app, host=host, port=port)
