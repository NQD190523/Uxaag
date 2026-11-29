"""Tests for the load-time work (2026-11-30): fewer DB queries per chat request.

1. ``GET /chat/messages/{id}`` gets the caller's status and access check from one
   participant query and the last-message preview from the page itself.
2. Room lists read the caller's status in every room with one batched query instead
   of one query per room.

Runs on the in-memory SQLite harness from ``test_room_management`` (never Supabase).
Room ``ROOM`` has Alice and Bob as members and 120 messages; Carol is an outsider.
"""

import asyncio
from datetime import datetime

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

from models.chat import chatParticipant, chatRoom
from api import endpoints

EMPTY_ROOM = 6
LEFT_ROOM = 7


class _CountingAdapter(_AsyncSessionAdapter):
    """Session adapter that counts the statements the code sends to the DB."""

    def __init__(self, session):
        super().__init__(session)
        self.statements = 0

    async def execute(self, *args, **kwargs):
        self.statements += 1
        return await super().execute(*args, **kwargs)

    async def exec(self, *args, **kwargs):
        self.statements += 1
        return await super().exec(*args, **kwargs)


@pytest.fixture
def more_rooms(db):
    """Alice is also in an empty room, and has left a third room."""
    db.add(chatRoom(chat_room_id=EMPTY_ROOM, chat_room_name="Empty"))
    db.add(chatRoom(chat_room_id=LEFT_ROOM, chat_room_name="Left"))
    db.add(chatParticipant(chat_room_id=EMPTY_ROOM, user_id=ALICE))
    db.add(chatParticipant(
        chat_room_id=LEFT_ROOM, user_id=ALICE, is_active=False, left_at=datetime(2026, 1, 2)
    ))
    db.commit()


def test_history_preview_is_the_newest_message(client):
    """The preview equals the newest message of the page (m119), with its timestamp."""
    body = client.get(f"/api/v1/chat/messages/{ROOM}", headers=_as(ALICE)).json()
    assert body["last_message"]["message"] == "m119"
    assert body["last_message"]["created_at"] == body["messages"][-1]["created_at"]
    assert body["current_user_status"]["is_member"] is True
    assert body["current_user_status"]["is_active"] is True


def test_history_of_empty_room_has_no_preview(client, more_rooms):
    body = client.get(f"/api/v1/chat/messages/{EMPTY_ROOM}", headers=_as(ALICE)).json()
    assert body["messages"] == []
    assert body["last_message"] is None


@pytest.mark.parametrize(
    "room,user", [(ROOM, CAROL), (LEFT_ROOM, ALICE)], ids=["never-member", "left"]
)
def test_history_still_403_for_non_members(client, more_rooms, room, user):
    """The merged access check keeps the old rule: an active participant row is required."""
    res = client.get(f"/api/v1/chat/messages/{room}", headers=_as(user))
    assert res.status_code == 403


def test_batched_statuses_match_single_lookups(db, more_rooms):
    """Every requested room gets an entry, and each equals the one-room lookup."""
    service = endpoints.chat_service
    session = _AsyncSessionAdapter(db)
    room_ids = [ROOM, EMPTY_ROOM, LEFT_ROOM, 999]
    batched = asyncio.run(
        service.get_current_user_chat_room_statuses(room_ids, ALICE, session)
    )
    assert set(batched) == set(room_ids)
    for room_id in room_ids:
        single = asyncio.run(
            service.get_current_user_chat_room_status(room_id, ALICE, session)
        )
        assert batched[room_id] == single
    assert batched[LEFT_ROOM].is_member is True and batched[LEFT_ROOM].is_active is False
    assert batched[999].is_member is False


def test_room_list_query_count_does_not_grow_with_rooms(db, more_rooms):
    """Room list = rooms query + one status query, whatever the number of rooms."""
    service = endpoints.chat_service
    counting = _CountingAdapter(db)

    async def run():
        rooms = await service.get_all_user_chat_rooms(user_id=ALICE, session=counting)
        return rooms, await endpoints._build_user_chat_room_responses(rooms, ALICE, counting)

    rooms, items = asyncio.run(run())
    assert len(rooms) == 2  # ROOM and EMPTY_ROOM; LEFT_ROOM is excluded
    assert [i.current_user_status.is_active for i in items] == [True, True]
    assert counting.statements == 2


def test_profile_room_list_still_hides_content_from_outsiders(client):
    """Carol viewing Alice's rooms: content is hidden, status stays Alice's."""
    rooms = client.get(f"/api/v1/chat/users/{ALICE}/chat-rooms", headers=_as(CAROL)).json()
    assert len(rooms) == 1
    assert rooms[0]["description"] is None
    assert rooms[0]["latest_message"] is None
    assert rooms[0]["current_user_status"]["user_id"] == ALICE
