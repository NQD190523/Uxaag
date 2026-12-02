"""Collab key (service layer): derive the per-room secret for y-webrtc document rooms.

The browser syncs a document through y-webrtc. Its signaling server only relays messages
and cannot read them when a shared ``password`` is set, but the room name and password
must be shared with the people who are allowed in. Handing the key out only to chat-room
members (see the ``collab-key`` endpoint) is what keeps non-members out of the doc room.

The key is an HMAC-SHA256 of the room id under a server secret, so every room gets a
different key and the secret itself never leaves the server.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import threading

from shared.logger import get_logger

logger = get_logger("document-service")

# Process-wide random fallback, created on first use when COLLAB_KEY_SECRET is unset.
_fallback_secret: bytes | None = None
# Ensures the "secret is unset" warning is logged once per process, not per request.
_warned_missing_secret = False
# Guards the one-time creation and warning when requests run on several threads.
_lock = threading.Lock()


def _collab_secret() -> bytes:
    """Return the HMAC secret: ``COLLAB_KEY_SECRET`` or a per-process random fallback.

    Why the fallback: a missing env var must not crash the service or silently use a
    known value. The cost is that keys change on restart and differ between worker
    processes, so the warning tells operators to set the variable.
    """
    global _fallback_secret, _warned_missing_secret
    configured = os.getenv("COLLAB_KEY_SECRET", "").strip()
    if configured:
        return configured.encode("utf-8")
    with _lock:
        if _fallback_secret is None:
            _fallback_secret = secrets.token_bytes(32)
        if not _warned_missing_secret:
            _warned_missing_secret = True
            # Never log the secret or any derived key; the message is a fixed string.
            logger.warning(
                "COLLAB_KEY_SECRET is not set: using a random per-process secret. "
                "Collaboration keys will change on restart and differ between workers."
            )
        return _fallback_secret


def room_collab_key(chat_room_id: int) -> str:
    """Return the collaboration key for a chat room.

    Args:
        chat_room_id: Chat room whose documents are being edited.

    Returns:
        64 lowercase hex characters (HMAC-SHA256 of ``"collab:<chat_room_id>"``). Stable
        for the same room and secret, different for other rooms.
    """
    message = f"collab:{int(chat_room_id)}".encode("utf-8")
    return hmac.new(_collab_secret(), message, hashlib.sha256).hexdigest()
