"""The web UI's chat history on the server, per owner, so chats outlive the browser's storage
quota and follow it across ports.

The UI's proxy names the owner in OWNER: an anonymous ID it keeps in a cookie, one per browser.
Each owner's conversations are one Redis hash (conversation ID -> the UI's conversation JSON),
beside a small state document (current user and conversation, a pending interaction).

The server reads these copies too: they are what the user sees, so a follow-up's context and a
report from a job the server no longer holds are rebuilt from them (ttdr.chat, ttdr.ui_server).
"""

import json
import re
from dataclasses import dataclass

OWNER = "X-TTDR-Owner"
VALID_OWNER = re.compile(r"[A-Za-z0-9_-]{8,64}")


@dataclass
class Exchange:
    question: str
    answer: str


def exchanges(conversation: dict) -> list[Exchange]:
    """The conversation's answered questions in order: each user message with the first answer
    after it that has text (the UI's banners and empty placeholders skipped)."""
    out, question = [], None
    for m in conversation.get("messages") or []:
        text = m.get("content")
        if m.get("role") == "user":
            question = text if isinstance(text, str) else None
        elif _answer(m) and question and isinstance(text, str) and text.strip():
            out.append(Exchange(question, text))
            question = None
    return out


def _answer(message: dict) -> bool:
    return message.get("role") == "assistant" and message.get("messageType") in (
        None,
        "agent_response",
    )


def job_exchange(conversation: dict, job_id: str) -> tuple[str, str] | None:
    """(question, answer text, empty if it never arrived) of the UI's message for deep-research
    job JOB_ID."""
    question = ""
    for m in conversation.get("messages") or []:
        text = m.get("content") if isinstance(m.get("content"), str) else ""
        if m.get("role") == "user":
            question = text
        elif _answer(m) and m.get("deepResearchJobId") == job_id:
            return question, text.strip()
    return None


class ChatHistory:
    def __init__(self, redis):
        self.redis = redis

    @staticmethod
    def _key(owner: str) -> str:
        if not VALID_OWNER.fullmatch(owner):
            raise ValueError(f"not an owner ID: {owner!r}")
        return f"history:{owner}"

    async def load(self, owner: str) -> dict:
        key = self._key(owner)
        state = await self.redis.get(f"{key}:state")
        conversations = await self.redis.hvals(key)
        return {
            "state": json.loads(state) if state else None,
            "conversations": [json.loads(c) for c in conversations],
        }

    async def save(self, owner: str, conversation: dict) -> None:
        await self.redis.hset(self._key(owner), conversation["id"], json.dumps(conversation))

    async def save_state(self, owner: str, state: dict) -> None:
        await self.redis.set(f"{self._key(owner)}:state", json.dumps(state))

    async def delete(self, owner: str, conversation_id: str) -> None:
        await self.redis.hdel(self._key(owner), conversation_id)

    async def owners(self) -> list[str]:
        keys = [k async for k in self.redis.scan_iter(match="history:*")]
        return [k.removeprefix("history:") for k in keys if not k.endswith(":state")]

    async def _searched(self, owner: str | None) -> list[str]:
        """OWNER alone when it is valid; every owner otherwise (the chat websocket names none)."""
        return [owner] if owner and VALID_OWNER.fullmatch(owner) else await self.owners()

    async def conversation(self, conversation_id: str, owner: str | None = None) -> dict | None:
        for o in await self._searched(owner):
            if raw := await self.redis.hget(self._key(o), conversation_id):
                return json.loads(raw)
        return None

    async def job(self, job_id: str, owner: str | None = None) -> tuple[str, str] | None:
        """job_exchange() for JOB_ID, from whichever saved conversation holds it."""
        for o in await self._searched(owner):
            for raw in await self.redis.hvals(self._key(o)):
                if job_id in raw and (found := job_exchange(json.loads(raw), job_id)):
                    return found
        return None
