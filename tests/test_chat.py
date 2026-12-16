import asyncio
from types import SimpleNamespace

import pytest

from ttdr import chat
from ttdr.chat import NEEDS_RESEARCH, Chat, Conversations, Turn, parse_route
from ttdr.history import ChatHistory

REPORT = "# Capex\nCapex was $1.5B [W1a2b3c4d.1]."


class FakeModel:
    """Replies in order; records each request."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []

    def bind(self, **_):
        return self

    async def ainvoke(self, messages):
        self.requests.append(messages)
        return SimpleNamespace(content=self.replies.pop(0))


class FakeHarness:
    def __init__(self, fail_after_report=False):
        self.questions, self.contexts, self.finished = [], [], []
        self.fail_after_report = fail_after_report

    async def run(self, question, log=None, events=None, context=""):
        self.questions.append(question)
        self.contexts.append(context)
        if events:
            events("report", {"report": REPORT})
        if self.fail_after_report:
            raise RuntimeError("the evidence store went away")
        return SimpleNamespace(report=REPORT)

    async def finish(self, text):
        self.finished.append(text)
        return text + "\n\n## Sources"


def turn(chat_, conversation, message, harness=None):
    harness = harness or FakeHarness()
    events = []
    answer = asyncio.run(
        chat_.session(conversation, harness).run(message, events=lambda *e: events.append(e))
    )
    return answer, harness, events


@pytest.fixture
def store(redis):
    return Conversations(redis, keep=2)


@pytest.mark.parametrize(
    "reply, route, question",
    [
        ("ROUTE: report\nQUESTION: Shorten the capex answer", "report", "Shorten the capex answer"),
        ("  route: Chat\n", "chat", "hi"),
        ("ROUTE: banana\nQUESTION: x", "research", "x"),
        ("no idea", "research", "hi"),
    ],
)
def test_parse_route(reply, route, question):
    assert parse_route(reply, "hi") == (route, question)


def test_the_first_message_is_researched_as_sent_without_a_routing_call(store):
    model = FakeModel()
    answer, harness, _ = turn(Chat(model, store), "c1", "What was capex?")
    assert harness.questions == ["What was capex?"] and answer == REPORT
    assert not model.requests
    assert asyncio.run(store.turns("c1")) == [Turn("What was capex?", REPORT)]


def test_a_follow_up_about_the_answer_is_answered_from_it_and_cited(store):
    asyncio.run(store.add("c1", Turn("What was capex?", REPORT)))
    model = FakeModel("ROUTE: report\nQUESTION: Shorter capex answer", "$1.5B [W1a2b3c4d.1].")
    answer, harness, events = turn(Chat(model, store), "c1", "shorter")
    assert not harness.questions and harness.finished == ["$1.5B [W1a2b3c4d.1]."]
    assert REPORT in model.requests[1][0]["content"]
    route = {"route": "report", "message": "shorter", "question": "Shorter capex answer"}
    assert events == [("route", route), ("report", {"report": answer})]


def test_a_follow_up_the_answer_lacks_escalates_to_research_on_the_standalone_question(store):
    asyncio.run(store.add("c1", Turn("What was capex?", REPORT)))
    model = FakeModel("ROUTE: report\nQUESTION: What was 3M's 2019 capex?", NEEDS_RESEARCH)
    answer, harness, events = turn(Chat(model, store), "c1", "and in 2019?")
    assert harness.questions == ["What was 3M's 2019 capex?"] and answer == REPORT
    assert events[-2][0] == "route" and events[-2][1]["route"] == "research"
    assert harness.contexts == ["User: What was capex?\nAssistant: " + REPORT]


def test_chat_replies_without_research(store):
    asyncio.run(store.add("c1", Turn("What was capex?", REPORT)))
    model = FakeModel("ROUTE: chat\nQUESTION: thanks", "You're welcome.")
    answer, harness, _ = turn(Chat(model, store), "c1", "thanks")
    assert answer == "You're welcome." and not harness.questions and not harness.finished
    assert model.requests[1][0]["content"] == chat.ABOUT


def test_conversations_keep_their_last_turns_as_long_as_the_evidence(store):
    for i in range(3):
        asyncio.run(store.add("c1", Turn(f"q{i}", f"a{i}")))
    assert [t.question for t in asyncio.run(store.turns("c1"))] == ["q1", "q2"]
    assert store.redis.ttl["chat:c1"] == chat.TTL_S


def test_without_a_conversation_nothing_is_stored(store):
    turn(Chat(FakeModel(), store), None, "What was capex?")
    assert not store.redis.lists


def test_the_first_answer_needs_no_context(store):
    _, harness, events = turn(Chat(FakeModel(), store), "c1", "What was capex?")
    assert harness.contexts == [""] and [e[0] for e in events] == ["report"]


def test_the_router_sees_the_last_answers_opening_and_less_of_earlier_ones(store):
    asyncio.run(store.add("c1", Turn("first", "x" * 5000)))
    asyncio.run(store.add("c1", Turn("second", "y" * 5000)))
    model = FakeModel("ROUTE: research\nQUESTION: more")
    turn(Chat(model, store), "c1", "tell me more about the latter")
    prompt = model.requests[0][0]["content"]
    assert (
        "x" * chat.HISTORY_CHARS + "\n" in prompt and "x" * (chat.HISTORY_CHARS + 1) not in prompt
    )
    assert (
        "y" * chat.LAST_ANSWER_CHARS in prompt and "y" * (chat.LAST_ANSWER_CHARS + 1) not in prompt
    )
    assert '"the latter"' in prompt


def ui_chat(cid, *exchanges):
    """A conversation as the UI saves it: banners and empty placeholders between the answers."""
    messages = []
    for question, answer in exchanges:
        messages += [
            {"role": "user", "content": question, "messageType": "user"},
            {"role": "assistant", "content": answer, "messageType": "agent_response"},
            {"role": "assistant", "content": "", "messageType": "deep_research_banner"},
        ]
    return {"id": cid, "messages": messages}


def test_a_chat_the_server_never_stored_continues_from_the_uis_copy(redis):
    """A chat carried over from another deployment: no turns in this Redis, all of them in the
    UI's saved copy."""
    history = ChatHistory(redis)
    saved = ui_chat("c1", ("Compare the A380 and Boeing's equivalent", "# A380 vs 747-8\n..."))
    asyncio.run(history.save("browser-123456", saved))
    store = Conversations(redis, history=history)
    model = FakeModel("ROUTE: research\nQUESTION: Tell me more about the Boeing 747-8")
    _, harness, _ = turn(Chat(model, store), "c1", "tell me more about the latter")
    assert "Compare the A380" in model.requests[0][0]["content"]
    assert harness.questions == ["Tell me more about the Boeing 747-8"]
    assert "# A380 vs 747-8" in harness.contexts[0]


def test_stored_turns_win_unless_the_uis_copy_holds_more(redis):
    history = ChatHistory(redis)
    store = Conversations(redis, history=history)
    asyncio.run(store.add("c1", Turn("q1", "stored answer")))
    asyncio.run(history.save("browser-123456", ui_chat("c1", ("q1", "shown answer"))))
    assert asyncio.run(store.turns("c1")) == [Turn("q1", "stored answer")]
    saved = ui_chat("c1", ("q0", "a0"), ("q1", "shown answer"))
    asyncio.run(history.save("browser-123456", saved))
    assert [t.question for t in asyncio.run(store.turns("c1"))] == ["q0", "q1"]


def test_a_turn_is_stored_when_the_run_fails_after_its_report(store):
    with pytest.raises(RuntimeError):
        turn(Chat(FakeModel(), store), "c1", "What was capex?", FakeHarness(True))
    assert asyncio.run(store.turns("c1")) == [Turn("What was capex?", REPORT)]


def test_a_report_follow_up_answers_the_rewritten_message(store):
    asyncio.run(store.add("c1", Turn("Compare the A380 and the 747-8", REPORT)))
    model = FakeModel("ROUTE: report\nQUESTION: More on the 747-8", "$1.5B [W1a2b3c4d].")
    turn(Chat(model, store), "c1", "more on the latter")
    assert model.requests[1][-1] == {"role": "user", "content": "More on the 747-8"}


def test_a_report_follow_up_citing_evidence_the_answer_lacks_escalates_to_research(store):
    asyncio.run(store.add("c1", Turn("Compare the Duo and the Fold 8", REPORT)))
    model = FakeModel("ROUTE: report\nQUESTION: More on the Fold 8", "The Flip 7 [W61ebd92d].")
    answer, harness, _ = turn(Chat(model, store), "c1", "tell me more about the latter")
    assert harness.questions == ["More on the Fold 8"] and answer == REPORT
