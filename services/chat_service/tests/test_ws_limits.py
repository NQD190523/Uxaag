"""Tests for the chat WebSocket size/rate limits and the @model (LLM) limits.

Run from ``services/chat_service``: ``.venv\\Scripts\\python.exe -m pytest tests``.
The DB membership check and the message handler are replaced by fakes, so no DB,
Redis or LLM is touched. Covers ``api/websocket.py`` (frame, message and per-socket
rate checks) and ``services/websocket_chat_actions.py`` (per-user LLM budget and
in-flight cap).
"""

import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

# Imports in this service are relative to src/ (see .claude/rules/backend.md).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault(
    "DATABASE_URL", "postgresql+asyncpg://test:test@127.0.0.1:1/test-only"
)
os.environ.setdefault("JWT_SECRET_KEY", "test-only-secret")

from api import websocket as ws_api  # noqa: E402
from services import websocket_chat_actions as actions  # noqa: E402

ROOM = "5"


def _token(user_id: str = "7") -> str:
    """Return a valid access JWT for ``user_id`` (signed with the test secret)."""
    return jwt.encode(
        {
            "user_id": user_id,
            "sub": user_id,
            "type": "access",
            "exp": datetime.now(timezone.utc) + timedelta(minutes=5),
        },
        os.environ["JWT_SECRET_KEY"],
        algorithm="HS256",
    )


class _AllowMembership:
    """Stand-in for ChatRepository: every user is a participant."""

    def __init__(self, session):
        """Ignore the session."""

    async def is_participant(self, chat_room_id, user_id):
        """Always True."""
        return True


@pytest.fixture
def handled(monkeypatch):
    """Replace the send handler and the DB pieces; returns the list of handled messages."""
    calls: list[str] = []

    async def fake_handle(**kwargs):
        """Record the content of each message that reaches the handler."""
        calls.append(kwargs["content"])

    @asynccontextmanager
    async def fake_session():
        """Stand-in for the background DB session."""
        yield None

    monkeypatch.setattr(ws_api, "handle_ws_user_send_message", fake_handle)
    monkeypatch.setattr(ws_api, "ChatRepository", _AllowMembership)
    monkeypatch.setattr(ws_api, "get_background_session", fake_session)
    return calls


@pytest.fixture
def client():
    """App with only the WebSocket router mounted, like main.py does."""
    app = FastAPI()
    app.include_router(ws_api.router, prefix="/api/v1")
    return TestClient(app)


def _send(ws, content: str) -> None:
    """Send one ``send_message`` frame with the given text."""
    ws.send_text(json.dumps({"action": "send_message", "content": content}))


def test_oversized_frame_gets_error_and_is_not_handled(client, handled, monkeypatch):
    """A frame over CHAT_MAX_FRAME_CHARS gets an error frame and never reaches the handler."""
    monkeypatch.setattr(ws_api, "CHAT_MAX_FRAME_CHARS", 100)
    with client.websocket_connect(f"/api/v1/ws/chat/{ROOM}?token={_token()}") as ws:
        ws.send_text("x" * 200)
        frame = ws.receive_json()
        assert frame["action"] == "error"
        assert frame["chat_room_id"] == ROOM
        assert "too large" in frame["detail"]
    # The refused frame never reached the handler.
    assert handled == []


def test_overlong_message_is_refused_not_handled(client, handled, monkeypatch):
    """Message text over CHAT_MAX_MESSAGE_CHARS gets an error frame and is not handled."""
    monkeypatch.setattr(ws_api, "CHAT_MAX_MESSAGE_CHARS", 10)
    with client.websocket_connect(f"/api/v1/ws/chat/{ROOM}?token={_token()}") as ws:
        _send(ws, "y" * 11)
        frame = ws.receive_json()
        assert frame["action"] == "error"
        assert "too long" in frame["detail"]
    assert handled == []


def test_per_socket_rate_limit_refuses_extra_messages(client, handled, monkeypatch):
    """After CHAT_MSG_RATE messages in the window, further ones get an error and are dropped."""
    monkeypatch.setattr(ws_api, "CHAT_MSG_RATE", 2)
    monkeypatch.setattr(ws_api, "CHAT_MSG_RATE_WINDOW_SECONDS", 60)
    with client.websocket_connect(f"/api/v1/ws/chat/{ROOM}?token={_token()}") as ws:
        _send(ws, "one")
        _send(ws, "two")
        _send(ws, "three")
        frame = ws.receive_json()
        assert frame["action"] == "error"
        assert "too fast" in frame["detail"]
    assert handled == ["one", "two"]


# --- @model limits (services/websocket_chat_actions.py) ---------------------------


class _RecordingSocket:
    """Sender socket that records the frames it is sent."""

    def __init__(self):
        """Start with no frames."""
        self.frames: list[str] = []

    async def send_text(self, message):
        """Store the frame."""
        self.frames.append(message)


@pytest.fixture
def llm_state(monkeypatch):
    """Reset the module-level LLM limiter and in-flight table; capture follow-up calls."""
    actions._llm_limiter.reset()
    actions._llm_in_flight.clear()
    started: list[dict] = []

    async def fake_followup(**kwargs):
        """Stand-in for the gateway call; records that it ran."""
        started.append(kwargs)

    monkeypatch.setattr(actions, "run_llm_followup_and_broadcast", fake_followup)
    monkeypatch.setattr(actions, "llm_followup_enabled", lambda: True)
    yield started
    actions._llm_limiter.reset()
    actions._llm_in_flight.clear()


def test_in_flight_slot_is_released_after_followup(llm_state):
    """A reserved slot is freed when the wrapped follow-up finishes, so the next prompt runs."""
    assert actions._try_acquire_llm_slot("7") is True
    # Cap of 1 (default): a second prompt while one is in flight is refused.
    assert actions._try_acquire_llm_slot("7") is False
    asyncio.run(_spawn_and_settle("7"))
    assert "7" not in actions._llm_in_flight
    assert actions._try_acquire_llm_slot("7") is True


async def _spawn_and_settle(user_key: str, cancel_first: bool = False) -> None:
    """Spawn the follow-up task, optionally cancel it before it starts, then let it end."""
    actions._spawn_llm_followup_with_slot(user_key, chat_room_id=ROOM)
    if cancel_first:
        for task in asyncio.all_tasks():
            if task.get_name().startswith("llm_followup:"):
                task.cancel()  # before its first step: the coroutine body never runs
    # Let the task finish and its done-callback (the slot release) run.
    await asyncio.sleep(0.01)


def test_slot_released_even_when_followup_raises(monkeypatch):
    """A crashing follow-up still frees the user's slot (done-callback)."""
    actions._llm_in_flight.clear()

    async def boom(**kwargs):
        """Fail like a broken background task."""
        raise RuntimeError("boom")

    monkeypatch.setattr(actions, "run_llm_followup_and_broadcast", boom)
    actions._llm_in_flight["9"] = 1
    asyncio.run(_spawn_and_settle("9"))
    assert "9" not in actions._llm_in_flight


def test_slot_released_when_task_is_cancelled_before_it_starts(llm_state):
    """Cancelled before its first step (e.g. shutdown): the slot is still freed."""
    actions._llm_in_flight["8"] = 1
    asyncio.run(_spawn_and_settle("8", cancel_first=True))
    assert "8" not in actions._llm_in_flight


def test_refused_model_prompt_sends_llm_error_to_sender_only(llm_state, monkeypatch):
    """Over the in-flight cap: no follow-up is spawned and llm_error goes to the sender."""
    monkeypatch.setattr(actions, "CHAT_LLM_MAX_IN_FLIGHT_PER_USER", 1)
    actions._llm_in_flight["7"] = 1  # a follow-up is already running for this user

    # Room broadcast, DB writes and Redis are stubbed; the spawned coroutines are closed
    # without running, so no real work happens.
    monkeypatch.setattr(actions.websocket_service, "broadcast", fake_broadcast_noop())
    monkeypatch.setattr(actions, "redis_client", _NoRedis())
    monkeypatch.setattr(actions, "spawn_background_task", lambda coro, name: coro.close())

    sender = _RecordingSocket()
    asyncio.run(
        actions.handle_ws_user_send_message(
            chat_room_id=ROOM,
            user_id=7,
            content="@model hi",
            raw_token="t",
            chat_service=_NoChatService(),
            is_model_prompt=True,
            sender_socket=sender,
        )
    )
    assert len(sender.frames) == 1
    frame = json.loads(sender.frames[0])
    assert frame["action"] == "llm_error"
    assert frame["detail"] == actions.LLM_LIMIT_DETAIL
    assert llm_state == []  # no LLM call was made


def test_rate_limit_refuses_after_budget(llm_state, monkeypatch):
    """With a per-minute budget of 2, the third admitted prompt for a user is refused."""
    monkeypatch.setattr(actions, "_llm_limiter", actions.SlidingWindowLimiter(2, 60.0))
    assert actions._try_acquire_llm_slot("4") is True
    actions._release_llm_slot("4")
    assert actions._try_acquire_llm_slot("4") is True
    actions._release_llm_slot("4")
    assert actions._try_acquire_llm_slot("4") is False
    # Other users are not affected.
    assert actions._try_acquire_llm_slot("5") is True


def fake_broadcast_noop():
    """Return an async no-op used in place of the room broadcast."""

    async def noop(**kwargs):
        """Do nothing."""

    return noop


class _NoRedis:
    """Stand-in Redis client whose publish is a no-op."""

    async def publish(self, channel, message):
        """Do nothing."""


class _NoChatService:
    """Stand-in ChatService; the persistence helpers are never awaited in these tests."""

    def save_message_background(self, **kwargs):
        """Return a coroutine that does nothing."""

        async def noop():
            """Do nothing."""

        return noop()

    def update_chat_room_last_message(self, **kwargs):
        """Return a coroutine that does nothing."""

        async def noop():
            """Do nothing."""

        return noop()
