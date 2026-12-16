"""Follow-up turns for the Deep Agents harness, routed the way AI-Q's chat researcher routes them.

Each message is routed by one short model call: `chat` (greetings, questions about the assistant)
gets a brief reply, `report` (explain, shorten, reformat or revise the last answer) is answered
from that answer and its citations, and `research` runs the harness. Both answer the message
rewritten to stand on its own, so "the latter" is already spelled out; research also gets the
conversation so far as context. A `report` answer that lacks what was asked, or cites evidence
the last answer doesn't, escalates to research. The route and the rewritten question are a run
event, so the UI shows what a follow-up was taken to mean.

Turns live in Redis as long as the evidence they cite. Where the UI's own copy of the chat
(ttdr.history) holds more, as when the chat was carried over from another deployment or a turn
was never stored, that copy is the context: any chat the UI shows can be continued.
"""

import json
import re
from dataclasses import asdict, dataclass

from ttdr.engine.evidence import TTL_S
from ttdr.harness import EVIDENCE_ID
from ttdr.history import exchanges

MAX_TURNS = 5
"""Turns kept per conversation (AI-Q keeps the last 5 by default)."""
HISTORY_CHARS = 1500
"""Each earlier answer as the router sees it."""
LAST_ANSWER_CHARS = 4000
"""The last answer as the router sees it: a report's summary, where "the latter" usually points."""
CONTEXT_CHARS = 600
"""Each earlier answer in the context a follow-up's research gets."""
NEEDS_RESEARCH = "NEEDS_RESEARCH"
ROUTES = ("chat", "report", "research")

ROUTE = """You route the next message in a research conversation.

Conversation so far:
{history}

Next message: {message}

Reply with exactly two lines:
ROUTE: chat, report or research
QUESTION: the next message rewritten to stand on its own (spell out what "it", "that" or "the
second point" refer to)

Resolve references from the latest turns first: "the latter" or "the second one" is the later of
the two things the last question or the last answer's opening compares, not a name mentioned in
passing further down. Keep the names, models and years the conversation settled on.

chat: greetings, thanks, or questions about you or this conversation.
report: a question about, or a change to, the last answer (explain, expand from what it says,
shorten, reformat, translate, compare points already in it).
research: a new topic, or anything that needs facts the last answer doesn't contain."""

ABOUT = """You are the research assistant on a Tenstorrent QB2. You research questions over the
web and the user's private document collections and write reports in which every fact cites its
evidence. Reply briefly and plainly to the user's message; don't state facts from memory."""

FOLLOW_UP = """Reply to the user's message from your last answer below, and only from it.
Every factual sentence you keep ends with its evidence IDs in square brackets, copied exactly
as they appear in the answer; add no facts, figures or IDs it doesn't contain. For a change
(shorter, another format, another language), reply with the whole revised answer. If the answer
doesn't contain what the user asks for, reply with exactly {needs}.

Your last answer:
{answer}"""


@dataclass
class Turn:
    question: str
    answer: str


class Conversations:
    """Each conversation's last MAX_TURNS turns, in Redis for as long as their evidence lives,
    or as the UI saved them (HISTORY, a ttdr.history.ChatHistory) where that copy holds more."""

    def __init__(self, redis, keep: int = MAX_TURNS, history=None):
        self.redis, self.keep, self.history = redis, keep, history

    async def turns(self, conversation: str) -> list[Turn]:
        rows = await self.redis.lrange(f"chat:{conversation}", 0, -1)
        stored = [Turn(**json.loads(r)) for r in rows]
        saved = await self.history.conversation(conversation) if self.history else None
        shown = [Turn(e.question, e.answer) for e in exchanges(saved or {})][-self.keep :]
        return shown if len(shown) > len(stored) else stored

    async def add(self, conversation: str, turn: Turn) -> None:
        key = f"chat:{conversation}"
        await self.redis.rpush(key, json.dumps(asdict(turn)))
        await self.redis.ltrim(key, -self.keep, -1)
        await self.redis.expire(key, TTL_S)


def parse_route(reply: str, message: str) -> tuple[str, str]:
    """(route, standalone question); anything unclear is research on the message as sent."""
    route = re.search(r"^\s*ROUTE:\s*(\w+)", reply, re.MULTILINE | re.IGNORECASE)
    question = re.search(r"^\s*QUESTION:\s*(.+)", reply, re.MULTILINE | re.IGNORECASE)
    name = route[1].lower() if route else "research"
    return (name if name in ROUTES else "research"), (question[1].strip() if question else message)


def _history(turns: list[Turn]) -> str:
    return (
        "\n\n".join(
            f"User: {t.question}\nAssistant: "
            + t.answer[: LAST_ANSWER_CHARS if i == len(turns) - 1 else HISTORY_CHARS]
            for i, t in enumerate(turns)
        )
        or "(none)"
    )


def _cites_only(reply: str, answer: str) -> bool:
    """Whether every evidence ID REPLY cites is one ANSWER cites (a web page's ID alone counts as
    citing any of its passages)."""
    known = set(EVIDENCE_ID.findall(answer))
    known |= {e.split(".")[0] for e in known if e.startswith("W")}
    return set(EVIDENCE_ID.findall(reply)) <= known


def context(turns: list[Turn]) -> str:
    """The conversation so far, as a follow-up's research sees it: each question and the start
    of its answer."""
    return "\n\n".join(f"User: {t.question}\nAssistant: {t.answer[:CONTEXT_CHARS]}" for t in turns)


def _messages(turns: list[Turn]) -> list[dict]:
    return [
        m
        for t in turns
        for m in (
            {"role": "user", "content": t.question},
            {"role": "assistant", "content": t.answer},
        )
    ]


def _text(reply) -> str:
    return reply.content if isinstance(reply.content, str) else ""


@dataclass
class Chat:
    model: object
    """A chat model (thinking off): routes and answers follow-ups."""
    conversations: Conversations

    @classmethod
    def from_recipe(cls, recipe) -> "Chat":
        from redis.asyncio import Redis

        from ttdr.harness import chat_model
        from ttdr.history import ChatHistory

        redis = Redis.from_url(recipe.services.redis, decode_responses=True)
        conversations = Conversations(redis, history=ChatHistory(redis))
        return cls(chat_model(recipe, False, 16384), conversations)

    def session(self, conversation: str | None, harness) -> "Session":
        return Session(self, conversation, harness)

    async def route(self, turns: list[Turn], message: str) -> tuple[str, str]:
        if not turns:
            return "research", message
        prompt = ROUTE.format(history=_history(turns), message=message)
        reply = await self.model.bind(temperature=0).ainvoke([{"role": "user", "content": prompt}])
        return parse_route(_text(reply), message)

    async def ask(self, system: str, turns: list[Turn], message: str) -> str:
        messages = [{"role": "system", "content": system}, *_messages(turns)]
        reply = await self.model.ainvoke([*messages, {"role": "user", "content": message}])
        return _text(reply).strip()


@dataclass
class Session:
    """One conversation's next turn on one harness; run() has the harness's run signature."""

    chat: Chat
    conversation: str | None
    harness: object

    async def run(self, message: str, events=None, log=lambda _: None) -> str:
        """The answer to MESSAGE. The turn is stored once a report exists, even if the run
        fails after writing it."""
        reports: list[str] = []

        def emit(kind: str, data: dict) -> None:
            if kind == "report":
                reports.append(data["report"])
            if events:
                events(kind, data)

        try:
            answer = await self._answer(message, emit, log)
            reports.append(answer)
        finally:
            if self.conversation and reports:
                await self.chat.conversations.add(self.conversation, Turn(message, reports[-1]))
        return answer

    async def _answer(self, message: str, emit, log) -> str:
        store = self.chat.conversations
        turns = await store.turns(self.conversation) if self.conversation else []
        route, question = await self.chat.route(turns, message)
        log(f"route: {route}: {question}")
        if turns:
            emit("route", {"route": route, "message": message, "question": question})
        if route == "chat":
            answer = await self.chat.ask(ABOUT, turns, message)
            emit("report", {"report": answer})
            return answer
        if route == "report":
            prompt = FOLLOW_UP.format(needs=NEEDS_RESEARCH, answer=turns[-1].answer)
            reply = await self.chat.ask(prompt, turns[:-1], question)
            if NEEDS_RESEARCH not in reply and _cites_only(reply, turns[-1].answer):
                answer = await self.harness.finish(reply)
                emit("report", {"report": answer})
                return answer
            emit("route", {"route": "research", "message": message, "question": question})
        extra = {"context": context(turns)} if turns else {}
        return (await self.harness.run(question, log=log, events=emit, **extra)).report
