"""Room-list update fan-out (service layer): deliver ``last_message_updated`` frames
only to members of the room they are about.

Frames arrive from the global Redis channel (``db/redis_client.py``). They carry the
message text, so sending them to every open socket leaked messages to users outside
the room (security review, 2026-11-26). Each frame is now sent only to sockets whose
user is an active participant of the frame's ``chat_room_id``, in whatever room those
sockets have open.

LEAD 5 (Redis frame injection): the Redis channel is not a trusted input. Anything
published there is parsed, filtered to the one allowed action, and the outbound frame
is rebuilt from validated fields with ``ws_payloads.build_last_message_payload``, so
extra keys in a published frame never reach the browser. The outbound frame format is
unchanged, so the UI needs no change for it.
"""

from __future__ import annotations

import json
from datetime import datetime

from shared.logger import get_logger

from db.database import get_background_session
from repositories.chat_repository import ChatRepository
from services.websocket import websocket_service
from services.ws_payloads import build_last_message_payload

logger = get_logger("chat-service")

# The only frame action this fan-out relays. Everything else on the channel is dropped.
_ALLOWED_ACTION = "last_message_updated"


def _as_room_id(value: object) -> int | None:
    """Return ``value`` as an int room id, or None if it is not an int or int-like string.

    Booleans are rejected explicitly because ``bool`` is a subclass of ``int`` in Python.
    """
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        return None
    try:
        return int(value)
    except ValueError:
        return None


def _parse_last_message_frame(raw: str) -> tuple[int, str] | None:
    """Validate a raw Redis frame and rebuild the outbound ``last_message_updated`` JSON.

    SECURITY: only the fields the builder needs are read, each type-checked; the rest
    of the published object is discarded.

    Args:
        raw: The JSON string read from the Redis channel.

    Returns:
        ``(chat_room_id, outbound_json)``, or None if the frame must be dropped (not
        JSON, wrong action, or a missing/mistyped field).
    """
    try:
        data = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict) or data.get("action") != _ALLOWED_ACTION:
        return None

    chat_room_id = _as_room_id(data.get("chat_room_id"))
    user_id = data.get("user_id")
    message = data.get("last_message_text")
    last_message_at = data.get("last_message_at")
    if chat_room_id is None:
        return None
    if not isinstance(user_id, (int, str)) or isinstance(user_id, bool):
        return None
    if not isinstance(message, str):
        return None
    if not isinstance(last_message_at, str):
        return None
    try:
        # The builder re-serialises this with isoformat(), so the timestamp is validated
        # rather than passed through as an arbitrary string.
        updated_at: datetime = datetime.fromisoformat(last_message_at)
    except ValueError:
        return None

    outbound = build_last_message_payload(
        chat_room_id=str(chat_room_id),
        user_id=str(user_id),
        message=message,
        updated_at=updated_at,
    )
    return chat_room_id, outbound


async def fan_out_room_list_update(raw: str) -> int:
    """Send one chat-list update to the local sockets of the room's members.

    Fails closed: a frame that is not a valid ``last_message_updated`` is dropped, and a
    database error propagates (the listener logs it) instead of falling back to everyone.
    The log line for a dropped frame names no frame content.

    Args:
        raw: JSON string read from the Redis channel (expected to be a
            ``last_message_updated`` payload built by ``websocket_chat_actions``).

    Returns:
        Number of sockets the frame was sent to.
    """
    # No open sockets on this worker: nothing to deliver, skip the DB round trip.
    if not websocket_service.has_connections():
        return 0
    parsed = _parse_last_message_frame(raw)
    if parsed is None:
        logger.warning("Room-list frame dropped: not a valid last_message_updated frame")
        return 0
    chat_room_id, outbound = parsed
    async with get_background_session() as session:
        member_ids = await ChatRepository(session=session).get_active_participant_user_ids(
            chat_room_id=chat_room_id
        )
    return await websocket_service.broadcast_to_users(
        message=outbound, user_ids={str(uid) for uid in member_ids}
    )
