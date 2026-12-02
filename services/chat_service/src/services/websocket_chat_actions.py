"""Service layer: orchestration when a user sends a chat message over WebSocket
(local broadcast, DB persistence, Redis chat-list hint, optional LLM follow-up)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Optional

from fastapi import WebSocket
from shared.logger import get_logger
from shared.rate_limit import SlidingWindowLimiter

from core.limits import CHAT_LLM_MAX_IN_FLIGHT_PER_USER, CHAT_LLM_RATE_PER_MINUTE
from services.background_tasks import spawn_background_task
from db.redis_client import redis_client, CHAT_LIST_UPDATES_CHANNEL
from services.chat_service import ChatService
from services.websocket import websocket_service
from services.ws_llm_followup_service import run_llm_followup_and_broadcast
from services.ws_payloads import (
    build_chat_message_payload,
    build_last_message_payload,
    build_llm_error_payload,
    llm_followup_enabled,
)

logger = get_logger("chat-service")

# Per-user @model budget. Per process: with several workers the effective limit is
# multiplied by the worker count (see shared.rate_limit).
_llm_limiter = SlidingWindowLimiter(CHAT_LLM_RATE_PER_MINUTE, 60.0)
# user id -> number of LLM follow-ups running now. Only touched from the event loop
# (no await between check and increment), so no lock is needed.
_llm_in_flight: Dict[str, int] = {}
# Shown to the sender when their @model prompt is refused; the UI toasts it.
LLM_LIMIT_DETAIL = "Too many model requests, try again shortly."


def _try_acquire_llm_slot(user_key: str) -> bool:
    """Reserve one LLM follow-up for ``user_key`` if the in-flight and rate limits allow.

    The in-flight check runs first so a refused prompt does not use up rate budget.

    Returns:
        True if a slot was reserved (the caller must release it); False if refused.
    """
    if _llm_in_flight.get(user_key, 0) >= CHAT_LLM_MAX_IN_FLIGHT_PER_USER:
        return False
    if not _llm_limiter.allow(user_key):
        return False
    _llm_in_flight[user_key] = _llm_in_flight.get(user_key, 0) + 1
    return True


def _release_llm_slot(user_key: str) -> None:
    """Give back a slot reserved by ``_try_acquire_llm_slot`` (never goes below zero)."""
    remaining = _llm_in_flight.get(user_key, 0) - 1
    if remaining > 0:
        _llm_in_flight[user_key] = remaining
    else:
        _llm_in_flight.pop(user_key, None)


def _spawn_llm_followup_with_slot(user_key: str, **kwargs: Any) -> None:
    """Start the LLM follow-up task and release the user's slot when it ends.

    Why a done-callback instead of ``try/finally`` inside the coroutine: a task that is
    cancelled before its first step (e.g. at shutdown) never enters the coroutine body,
    but its done-callbacks still run, so the slot is freed on every path.
    """
    task = spawn_background_task(
        run_llm_followup_and_broadcast(**kwargs),
        name=f"llm_followup:{kwargs.get('chat_room_id')}",
    )
    task.add_done_callback(lambda _task: _release_llm_slot(user_key))


async def handle_ws_user_send_message(
    *,
    chat_room_id: str,
    user_id: Any,
    content: str,
    raw_token: str,
    chat_service: ChatService,
    is_model_prompt: bool = False,
    sender_socket: Optional[WebSocket] = None,
) -> None:
    """Fan out a user message: local WS broadcast, persist, Redis chat-list hint.

    Handles inbound ``action="send_message"``. Emits ``chat_message`` to the room
    (fields in ``ws_payloads.build_chat_message_payload``) and publishes
    ``last_message_updated`` on the Redis chat-list channel.

    The LLM gateway is used only when ``is_model_prompt`` is true and
    ``CHAT_LLM_ENABLED`` is on, and the user is within the @model rate limit and in-flight
    cap. Over those limits the message is still saved and broadcast, but no LLM call is
    made and ``llm_error`` goes to ``sender_socket`` only.

    Args:
        chat_room_id: Room id string from the URL path.
        user_id: Authenticated user id (JWT ``sub``/``user_id`` claim).
        content: Non-empty message text.
        raw_token: The user's JWT, forwarded to the gateway for the LLM call.
        chat_service: Service used for the background DB writes.
        is_model_prompt: True if the message is a prompt for the model.
        sender_socket: The sender's socket, used to send a limit error to the sender only.
            None (no direct socket) means the limit is logged but nothing is sent.
    """
    now = datetime.now()
    outbound = build_chat_message_payload(
        chat_room_id=chat_room_id,
        user_id=str(user_id),
        content=content,
        created_at=now,
        updated_at=now,
        is_model_prompt=is_model_prompt,
        role="user",
    )
    last_message_outbound = build_last_message_payload(
        chat_room_id=chat_room_id,
        user_id=str(user_id),
        message=content,
        updated_at=now,
    )

    # Broadcast first so the room sees the message without waiting on the DB.
    await websocket_service.broadcast(message=outbound, room_id=chat_room_id)

    # Fire-and-forget DB writes: keep the socket loop fast. Tasks are tracked by
    # spawn_background_task (strong reference + failure logging).
    # The ids come from the URL / JWT claim; guard the int conversions so a
    # malformed id skips persistence instead of crashing the socket loop.
    try:
        room_id_int = int(chat_room_id)
        user_id_int = int(user_id)
    except (TypeError, ValueError):
        logger.warning(
            "Message not persisted: non-numeric ids room_id=%s user_id=%s",
            chat_room_id,
            user_id,
        )
    else:
        spawn_background_task(
            chat_service.save_message_background(
                chat_room_id=chat_room_id,
                content=content,
                user_id=user_id_int,
                role="user",
            ),
            name=f"save_message:{chat_room_id}",
        )
        spawn_background_task(
            chat_service.update_chat_room_last_message(
                chat_room_id=room_id_int,
                message=content,
                user_id=user_id_int,
            ),
            name=f"update_last_message:{chat_room_id}",
        )

    # Publish to Redis so every worker pushes the room-list update to its sockets.
    # Failure is non-fatal: the message was already broadcast to this room locally.
    try:
        await redis_client.publish(CHAT_LIST_UPDATES_CHANNEL, last_message_outbound)
    except Exception as pub_err:
        logger.warning(
            "Redis publish failed, chat list updates will not propagate error=%s",
            type(pub_err).__name__,
        )

    if is_model_prompt and llm_followup_enabled():
        user_key = str(user_id)
        if not _try_acquire_llm_slot(user_key):
            # Over the rate or in-flight limit: the message above already went out, so
            # only the model is skipped. Only the sender learns about it (the UI then
            # clears its "generating" state and shows the detail).
            logger.warning(
                "LLM follow-up refused: rate or in-flight limit room_id=%s user_id=%s",
                chat_room_id,
                user_id,
            )
            if sender_socket is not None:
                try:
                    await sender_socket.send_text(
                        build_llm_error_payload(
                            chat_room_id=chat_room_id,
                            detail=LLM_LIMIT_DETAIL,
                        )
                    )
                except Exception as send_err:
                    logger.debug(
                        "llm_error to sender failed error=%s", type(send_err).__name__
                    )
            return
        # The LLM call can take many seconds; run it in the background so the
        # user's socket keeps receiving other frames meanwhile.
        _spawn_llm_followup_with_slot(
            user_key,
            chat_room_id=chat_room_id,
            user_message=content,
            access_token=raw_token,
            chat_service=chat_service,
        )
