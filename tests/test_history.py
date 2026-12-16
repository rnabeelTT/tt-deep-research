import asyncio

import pytest
from starlette.testclient import TestClient

from ttdr import ui_server
from ttdr.history import OWNER, ChatHistory, exchanges

ALICE, BOB = {OWNER: "alice-browser-1"}, {OWNER: "bob-browser-22"}


@pytest.fixture
def client(redis):
    app = ui_server.build(lambda *_: None, history=ChatHistory(redis))
    with TestClient(app) as c:
        yield c


def conversation(cid, title="Capex"):
    return {"id": cid, "title": title, "messages": [{"role": "user", "content": "What was capex?"}]}


def test_each_browser_sees_only_its_own_chats(client):
    assert client.post("/v1/chats/c1", json=conversation("c1"), headers=ALICE).status_code == 200
    client.post("/v1/chats/c2", json=conversation("c2", "Revenue"), headers=BOB)
    assert client.get("/v1/chats", headers=ALICE).json() == {
        "state": None,
        "conversations": [conversation("c1")],
    }
    assert [c["id"] for c in client.get("/v1/chats", headers=BOB).json()["conversations"]] == ["c2"]


def test_a_saved_conversation_is_replaced_then_deleted(client):
    client.post("/v1/chats/c1", json=conversation("c1"), headers=ALICE)
    client.post("/v1/chats/c1", json=conversation("c1", "Capex, 2019"), headers=ALICE)
    [saved] = client.get("/v1/chats", headers=ALICE).json()["conversations"]
    assert saved["title"] == "Capex, 2019"
    client.delete("/v1/chats/c1", headers=ALICE)
    assert client.get("/v1/chats", headers=ALICE).json()["conversations"] == []


def test_the_state_document_round_trips(client):
    state = {"currentUserId": "anon", "currentConversation": "c1", "pendingInteraction": None}
    client.post("/v1/chats", json=state, headers=ALICE)
    assert client.get("/v1/chats", headers=ALICE).json()["state"] == state


@pytest.mark.parametrize("headers", [{}, {OWNER: "short"}, {OWNER: "../../etc/passwd"}])
def test_requests_without_a_valid_owner_are_refused(client, headers):
    assert client.get("/v1/chats", headers=headers).status_code == 400


def test_a_conversation_must_match_its_path(client):
    r = client.post("/v1/chats/c1", json=conversation("c2"), headers=ALICE)
    assert r.status_code == 400


def test_without_history_there_are_no_chat_routes():
    with TestClient(ui_server.build(lambda *_: None)) as c:
        assert c.get("/v1/chats", headers=ALICE).status_code == 404


def test_a_job_and_a_conversation_are_found_whichever_browser_saved_them(redis):
    history = ChatHistory(redis)
    chat = {
        "id": "c9",
        "messages": [
            {"role": "user", "content": "What was capex?"},
            {
                "role": "assistant",
                "messageType": "agent_response",
                "content": "",
                "deepResearchJobId": "j0",
            },
            {"role": "assistant", "messageType": "deep_research_banner", "content": ""},
            {"role": "user", "content": "And in 2019?"},
            {
                "role": "assistant",
                "messageType": "agent_response",
                "content": " $1.5B ",
                "deepResearchJobId": "j1",
            },
        ],
    }
    asyncio.run(history.save("bob-browser-22", chat))
    asyncio.run(history.save_state("bob-browser-22", {}))
    assert asyncio.run(history.job("j1")) == ("And in 2019?", "$1.5B")
    assert asyncio.run(history.job("j0", "not a valid owner!")) == ("What was capex?", "")
    assert asyncio.run(history.job("j1", "alice-browser-1")) is None
    assert asyncio.run(history.conversation("c9"))["id"] == "c9"
    assert [(e.question, e.answer) for e in exchanges(chat)] == [("And in 2019?", " $1.5B ")]
