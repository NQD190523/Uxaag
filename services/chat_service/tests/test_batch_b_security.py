"""Tests for batch B chat fixes: Redis frame filtering (LEAD 5) and closing a user's
sockets when they leave a room (LEAD 8).

Runs on the in-memory SQLite harness from ``test_room_management`` (no Redis, no
Supabase). Room ``ROOM`` has Alice and Bob as members; Carol is an outsider.
The WebSocket registry is a fresh ``WebSocketService``; sockets are fakes.
"""

import asyncio
import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest

from test_room_management import (  # noqa: F401  (pytest fixtures used by name)
    ALICE,
    BOB,
    CAROL,
    ROOM,
    _as,
    _AsyncSessionAdapter,
    client,
    db,
)

from services import room_list_fanout
from services.websocket import WebSocketService

OTHER_ROOM = 6


class _FakeSocket:
    """Stand-in WebSocket that records the frames sent to it and any close code."""

    def __init__(self, fail_close: bool = False):
        self.sent = []
        self.closed_with = None
        self.fail_close = fail_close

    async def send_text(self, text):
        self.sent.append(text)

    async def close(self, code=1000, reason=None):
        # A failing close models a socket that is already gone.
        if self.fail_close:
            raise RuntimeError("socket already closed")
        self.closed_with = code


@pytest.fixture
def registry(monkeypatch, db):
    """Fresh socket registry, with the fan-out's DB session pointed at SQLite."""
    fresh = WebSocketService()

    @asynccontextmanager
    async def session():
        yield _AsyncSessionAdapter(db)

    monkeypatch.setattr(room_list_fanout, "websocket_service", fresh)
    monkeypatch.setattr(room_list_fanout, "get_background_session", session)
    return fresh


def _valid_frame() -> dict:
    """A well-formed last_message_updated frame as websocket_chat_actions publishes it."""
    return {
        "action": "last_message_updated",
        "chat_room_id": str(ROOM),
        "user_id": str(ALICE),
        "last_message_text": "hello room",
        "last_message_at": "2026-01-01T10:00:00+00:00",
    }


def _connect(registry, room_id, user_id, sock=None):
    """Register a socket for ``user_id`` in ``room_id`` and return it."""
    sock = sock or _FakeSocket()
    asyncio.run(registry.connect(sock, str(room_id), user_id=str(user_id)))
    return sock


# --- LEAD 5: fan-out relays only validated last_message_updated frames -----------------


def test_valid_frame_is_rebuilt_without_extra_fields(registry):
    """A member gets the frame rebuilt from validated fields: injected keys are gone."""
    alice = _connect(registry, ROOM, ALICE)
    frame = _valid_frame()
    frame.update({"admin": True, "password_hash": "x", "llm_reply": "injected"})

    delivered = asyncio.run(room_list_fanout.fan_out_room_list_update(json.dumps(frame)))

    assert delivered == 1
    sent = json.loads(alice.sent[0])
    assert set(sent) == {
        "action", "chat_room_id", "user_id", "last_message_text", "last_message_at"
    }
    assert sent["action"] == "last_message_updated"
    assert sent["chat_room_id"] == str(ROOM)
    assert sent["user_id"] == str(ALICE)
    assert sent["last_message_text"] == "hello room"
    assert sent["last_message_at"] == "2026-01-01T10:00:00+00:00"


def test_numeric_ids_are_accepted_and_normalised(registry):
    """Integer ids from the publisher are rebuilt as strings, as the builder expects."""
    alice = _connect(registry, ROOM, ALICE)
    frame = _valid_frame()
    frame["chat_room_id"] = ROOM
    frame["user_id"] = ALICE

    assert asyncio.run(room_list_fanout.fan_out_room_list_update(json.dumps(frame))) == 1
    sent = json.loads(alice.sent[0])
    assert sent["chat_room_id"] == str(ROOM) and sent["user_id"] == str(ALICE)


@pytest.mark.parametrize(
    "action", ["llm_reply", "chat_message", "llm_error", "anything_else", None]
)
def test_other_actions_are_dropped(registry, action):
    """Only last_message_updated is relayed; other actions (or none) are dropped."""
    alice = _connect(registry, ROOM, ALICE)
    frame = _valid_frame()
    if action is None:
        del frame["action"]
    else:
        frame["action"] = action

    assert asyncio.run(room_list_fanout.fan_out_room_list_update(json.dumps(frame))) == 0
    assert alice.sent == []


@pytest.mark.parametrize(
    "mutate",
    [
        lambda f: f.pop("last_message_at"),  # timestamp missing
        lambda f: f.__setitem__("last_message_at", "not a date"),  # timestamp garbage
        lambda f: f.__setitem__("last_message_at", 1700000000),  # timestamp not a string
        lambda f: f.__setitem__("last_message_text", 42),  # text not a string
        lambda f: f.pop("last_message_text"),  # text missing
        lambda f: f.__setitem__("user_id", {"nested": 1}),  # user id wrong type
        lambda f: f.__setitem__("chat_room_id", True),  # bool is not a room id
        lambda f: f.__setitem__("chat_room_id", "abc"),  # room id not numeric
    ],
)
def test_malformed_last_message_frames_are_dropped(registry, mutate):
    """Fail closed: a frame with a missing or mistyped field is not relayed."""
    alice = _connect(registry, ROOM, ALICE)
    frame = _valid_frame()
    mutate(frame)

    assert asyncio.run(room_list_fanout.fan_out_room_list_update(json.dumps(frame))) == 0
    assert alice.sent == []


@pytest.mark.parametrize("raw", ["not json", "[1, 2]", "42", "null"])
def test_non_object_json_is_dropped(registry, raw):
    """Invalid JSON and JSON that is not an object are dropped without error."""
    alice = _connect(registry, ROOM, ALICE)
    assert asyncio.run(room_list_fanout.fan_out_room_list_update(raw)) == 0
    assert alice.sent == []


def test_dropped_frame_is_not_logged_with_content(registry, monkeypatch):
    """The warning for a dropped frame names no frame content (no message text)."""
    _connect(registry, ROOM, ALICE)
    frame = _valid_frame()
    frame["action"] = "llm_reply"
    frame["last_message_text"] = "SECRET-BODY"
    warnings = []
    monkeypatch.setattr(
        room_list_fanout.logger, "warning", lambda msg, *a, **k: warnings.append(msg % a if a else msg)
    )

    asyncio.run(room_list_fanout.fan_out_room_list_update(json.dumps(frame)))

    assert warnings and all("SECRET-BODY" not in w for w in warnings)


# --- LEAD 8: close_user_in_room --------------------------------------------------------


def test_close_user_in_room_closes_only_that_users_sockets_in_that_room():
    """Alice's sockets in ROOM are closed with 1008 and unregistered; the rest are untouched."""
    reg = WebSocketService()
    alice_a = _connect(reg, ROOM, ALICE)
    alice_b = _connect(reg, ROOM, ALICE)
    bob = _connect(reg, ROOM, BOB)
    alice_elsewhere = _connect(reg, OTHER_ROOM, ALICE)

    closed = asyncio.run(reg.close_user_in_room(str(ALICE), str(ROOM)))

    assert closed == 2
    assert alice_a.closed_with == 1008 and alice_b.closed_with == 1008
    assert bob.closed_with is None
    assert alice_elsewhere.closed_with is None
    assert alice_a not in reg.active_connections.get(str(ROOM), set())
    assert alice_b not in reg.active_connections.get(str(ROOM), set())
    assert bob in reg.active_connections[str(ROOM)]
    assert alice_elsewhere in reg.active_connections[str(OTHER_ROOM)]
    assert alice_a not in reg.socket_users and alice_b not in reg.socket_users


def test_close_user_in_room_unregisters_even_when_close_fails():
    """A socket whose close raises is still unregistered and counted."""
    reg = WebSocketService()
    broken = _connect(reg, ROOM, ALICE, _FakeSocket(fail_close=True))

    assert asyncio.run(reg.close_user_in_room(str(ALICE), str(ROOM))) == 1
    assert str(ROOM) not in reg.active_connections
    assert broken not in reg.socket_users


def test_close_user_in_room_with_no_sockets_returns_zero():
    """Nothing to close: returns 0 and leaves the registry alone."""
    reg = WebSocketService()
    _connect(reg, ROOM, BOB)
    assert asyncio.run(reg.close_user_in_room(str(ALICE), str(ROOM))) == 0
    assert len(reg.active_connections[str(ROOM)]) == 1


def test_disconnect_after_close_is_safe():
    """The websocket endpoint's disconnect path runs after close_user_in_room: no error."""
    reg = WebSocketService()
    sock = _connect(reg, ROOM, ALICE)
    asyncio.run(reg.close_user_in_room(str(ALICE), str(ROOM)))
    reg.disconnect(sock, str(ROOM))  # second unregister must be a no-op
    assert str(ROOM) not in reg.active_connections


# --- LEAD 8: the leave endpoint closes the caller's sockets ----------------------------


def test_leave_closes_callers_sockets(client, monkeypatch):
    """A successful leave asks this worker to close the caller's sockets in the room."""
    from api import endpoints

    close = AsyncMock(return_value=1)
    monkeypatch.setattr(endpoints.websocket_service, "close_user_in_room", close)

    res = client.post(f"/api/v1/chat/rooms/{ROOM}/leave", headers=_as(ALICE))

    assert res.status_code == 200
    close.assert_awaited_once_with(user_id=str(ALICE), room_id=str(ROOM))


def test_leave_succeeds_even_if_closing_sockets_raises(client, monkeypatch):
    """The leave is already committed, so a socket-closing failure must not fail it."""
    from api import endpoints

    close = AsyncMock(side_effect=RuntimeError("registry broke"))
    monkeypatch.setattr(endpoints.websocket_service, "close_user_in_room", close)

    res = client.post(f"/api/v1/chat/rooms/{ROOM}/leave", headers=_as(BOB))

    assert res.status_code == 200
    assert res.json()["chat_room_id"] == str(ROOM)
    close.assert_awaited_once()


def test_non_member_leave_is_refused_and_closes_nothing(client, monkeypatch):
    """A caller who is not a member gets 403 and no socket is closed."""
    from api import endpoints

    close = AsyncMock(return_value=0)
    monkeypatch.setattr(endpoints.websocket_service, "close_user_in_room", close)

    res = client.post(f"/api/v1/chat/rooms/{ROOM}/leave", headers=_as(CAROL))

    assert res.status_code == 403
    close.assert_not_awaited()
