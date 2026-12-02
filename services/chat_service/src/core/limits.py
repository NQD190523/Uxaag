"""Chat-service resource limits (config layer): size caps, rate limits and send timeouts.

Every value is an environment variable with a safe default. Invalid or non-positive
values fall back to the default instead of stopping the service from booting. Integer
limits are read once at import; ``send_timeout_seconds()`` is read per call so tests
can change it.
"""

import os


def _env_int(name: str, default: int) -> int:
    """Return a positive int from the environment, or ``default`` if unset/invalid."""
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        return default
    return value if value > 0 else default


# Largest raw WebSocket text frame (characters) accepted before JSON parsing. Keeps a
# single frame from forcing a large parse. uvicorn's byte limit is CHAT_WS_MAX_BYTES.
CHAT_MAX_FRAME_CHARS = _env_int("CHAT_MAX_FRAME_CHARS", 16000)
# Largest chat message text (characters) after coalescing and stripping.
CHAT_MAX_MESSAGE_CHARS = _env_int("CHAT_MAX_MESSAGE_CHARS", 4000)
# Per-socket message budget: CHAT_MSG_RATE messages per CHAT_MSG_RATE_WINDOW_SECONDS.
CHAT_MSG_RATE = _env_int("CHAT_MSG_RATE", 20)
CHAT_MSG_RATE_WINDOW_SECONDS = _env_int("CHAT_MSG_RATE_WINDOW_SECONDS", 10)
# Per-user budget of @model (LLM) follow-ups per minute, and concurrent ones in flight.
CHAT_LLM_RATE_PER_MINUTE = _env_int("CHAT_LLM_RATE_PER_MINUTE", 10)
CHAT_LLM_MAX_IN_FLIGHT_PER_USER = _env_int("CHAT_LLM_MAX_IN_FLIGHT_PER_USER", 1)
# Largest WebSocket message in bytes; passed to uvicorn as ws_max_size in main.py.
CHAT_WS_MAX_BYTES = _env_int("CHAT_WS_MAX_BYTES", 65536)


def send_timeout_seconds() -> float:
    """Return the per-socket send timeout (``CHAT_WS_SEND_TIMEOUT_SECONDS``, default 5).

    Why: one client that stops reading must not delay a room broadcast for everyone else.
    Read per call so tests can monkeypatch the environment.
    """
    try:
        value = float(os.getenv("CHAT_WS_SEND_TIMEOUT_SECONDS", "5"))
    except ValueError:
        return 5.0
    return value if value > 0 else 5.0
