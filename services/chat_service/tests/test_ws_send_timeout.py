"""Tests for slow-socket handling in ``services/websocket.py``.

Run from ``services/chat_service``: ``.venv\\Scripts\\python.exe -m pytest tests``.
A hanging fake socket must not delay the other recipients beyond the send timeout, and
it must be dropped from the registry. No DB, Redis or network is used.
"""

import asyncio
import sys
import time
from pathlib import Path

import pytest

# Imports in this service are relative to src/ (see .claude/rules/backend.md).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from services.websocket import WebSocketService  # noqa: E402


class _FastSocket:
    """Records every frame it receives."""

    def __init__(self):
        """Start with no frames."""
        self.frames: list[str] = []

    async def send_text(self, message):
        """Store the frame immediately."""
        self.frames.append(message)

    async def close(self, code=1000, reason=None):
        """Accept the close (nothing to do)."""
        self.closed_with = code


class _HangingSocket:
    """A client that never reads: ``send_text`` waits far longer than the test timeout."""

    def __init__(self):
        """Remember how the close was called, if at all."""
        self.closed_with = None

    async def send_text(self, message):
        """Block until cancelled (simulates a full TCP buffer)."""
        await asyncio.sleep(30)

    async def close(self, code=1000, reason=None):
        """Record the close code so the test can check 1013 was used."""
        self.closed_with = code


@pytest.fixture
def service(monkeypatch):
    """Fresh registry with a tiny send timeout (0.1 s)."""
    monkeypatch.setenv("CHAT_WS_SEND_TIMEOUT_SECONDS", "0.1")
    return WebSocketService()


def test_hanging_socket_does_not_delay_others_and_is_dropped(service):
    """Two fast sockets get the frame promptly; the hanging one times out and is removed."""
    fast_a, fast_b, hanging = _FastSocket(), _FastSocket(), _HangingSocket()

    async def scenario():
        """Register the three sockets and broadcast once in a single event loop."""
        for sock in (fast_a, fast_b, hanging):
            await service.connect(sock, "7")
        await service.broadcast("hi", "7")

    started = time.monotonic()
    asyncio.run(scenario())
    elapsed = time.monotonic() - started

    assert fast_a.frames == ["hi"] and fast_b.frames == ["hi"]
    # Far below the 30 s the hanging send would take; only the 0.1 s timeout is paid.
    assert elapsed < 2.0
    assert hanging not in service.active_connections.get("7", set())
    assert fast_a in service.active_connections["7"]
    assert hanging.closed_with == 1013


def test_broadcast_to_users_counts_only_successful_sends(service):
    """broadcast_to_users returns the delivered count and drops the timed-out socket."""
    fast, hanging = _FastSocket(), _HangingSocket()
    service.active_connections["3"] = {fast, hanging}
    service.socket_users[fast] = "10"
    service.socket_users[hanging] = "10"

    delivered = asyncio.run(service.broadcast_to_users("payload", {"10"}))

    assert delivered == 1
    assert fast.frames == ["payload"]
    assert hanging not in service.active_connections["3"]


def test_failing_socket_is_dropped_with_1011(service):
    """A socket whose send raises is removed and closed with 1011 (not a timeout)."""

    class _BrokenSocket(_FastSocket):
        async def send_text(self, message):
            raise RuntimeError("transport gone")

    good, broken = _FastSocket(), _BrokenSocket()
    service.active_connections["5"] = {good, broken}

    asyncio.run(service.broadcast("x", "5"))

    assert good.frames == ["x"]
    assert broken not in service.active_connections["5"]
    assert broken.closed_with == 1011


def test_bad_timeout_env_falls_back_to_default(monkeypatch):
    """An invalid CHAT_WS_SEND_TIMEOUT_SECONDS uses the 5 s default instead of failing."""
    from core.limits import send_timeout_seconds

    monkeypatch.setenv("CHAT_WS_SEND_TIMEOUT_SECONDS", "not-a-number")
    assert send_timeout_seconds() == 5.0
    monkeypatch.setenv("CHAT_WS_SEND_TIMEOUT_SECONDS", "-1")
    assert send_timeout_seconds() == 5.0
