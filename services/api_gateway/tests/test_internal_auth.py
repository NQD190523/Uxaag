"""Tests for the shared ``GatewaySecretMiddleware`` (``shared.internal_auth``).

Run from ``services/api_gateway``: ``.venv\\Scripts\\python.exe -m pytest tests``.
The middleware is a pure ASGI wrapper, so it is driven directly with fake ``receive`` /
``send`` callables and a recording inner app. No network, DB or real service is used.
The gateway itself does not mount this middleware; its venv is used only because it has
both pytest and the shared library.
"""

import asyncio
import logging

from shared.internal_auth import (
    INTERNAL_SECRET_ENV,
    INTERNAL_SECRET_HEADER,
    GatewaySecretMiddleware,
    get_internal_secret,
)

SECRET = "test-internal-secret-value"


class _RecordingApp:
    """Inner ASGI app that records how often it was called and answers 200."""

    def __init__(self):
        """Start with zero calls."""
        self.calls = 0

    async def __call__(self, scope, receive, send):
        """Count the call and send a minimal 200 response."""
        self.calls += 1
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})


def _http_scope(path="/api/v1/rooms", headers=()):
    """Build an HTTP scope with the given ``(name, value)`` header pairs."""
    return {
        "type": "http",
        "path": path,
        "headers": [(k.encode("latin-1"), v.encode("latin-1")) for k, v in headers],
    }


def _run(middleware, scope):
    """Call the middleware once and return every message it sent."""
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    asyncio.run(middleware(scope, receive, send))
    return sent


def _build(monkeypatch, secret):
    """Set (or unset) the env var, then construct the middleware around a recorder.

    ``monkeypatch`` restores the environment after each test, so no value leaks.
    """
    if secret is None:
        monkeypatch.delenv(INTERNAL_SECRET_ENV, raising=False)
    else:
        monkeypatch.setenv(INTERNAL_SECRET_ENV, secret)
    inner = _RecordingApp()
    return GatewaySecretMiddleware(inner), inner


def test_unset_secret_passes_everything(monkeypatch, caplog):
    """Without a secret every request passes and one warning is logged, no secret."""
    caplog.set_level(logging.WARNING)
    middleware, inner = _build(monkeypatch, None)
    sent = _run(middleware, _http_scope())
    assert inner.calls == 1
    assert sent[0]["status"] == 200
    warnings = [r for r in caplog.records if r.name == "internal-auth"]
    assert len(warnings) == 1
    assert INTERNAL_SECRET_ENV in warnings[0].getMessage()


def test_blank_secret_counts_as_unset(monkeypatch):
    """An empty or whitespace-only value disables the check, like an unset one."""
    monkeypatch.setenv(INTERNAL_SECRET_ENV, "   ")
    assert get_internal_secret() is None
    middleware, inner = _build(monkeypatch, "")
    _run(middleware, _http_scope())
    assert inner.calls == 1


def test_correct_header_passes(monkeypatch):
    """A request carrying the matching secret reaches the app."""
    middleware, inner = _build(monkeypatch, SECRET)
    scope = _http_scope(headers=[(INTERNAL_SECRET_HEADER, SECRET)])
    sent = _run(middleware, scope)
    assert inner.calls == 1
    assert sent[0]["status"] == 200


def test_missing_header_gets_401_and_app_not_called(monkeypatch):
    """No header: 401 JSON from the middleware, inner app never runs."""
    middleware, inner = _build(monkeypatch, SECRET)
    sent = _run(middleware, _http_scope())
    assert inner.calls == 0
    assert sent[0]["status"] == 401
    assert sent[1]["body"] == b'{"detail":"Not authenticated"}'


def test_wrong_header_gets_401_and_app_not_called(monkeypatch):
    """A wrong secret is refused the same way and the secret is not echoed back."""
    middleware, inner = _build(monkeypatch, SECRET)
    scope = _http_scope(headers=[(INTERNAL_SECRET_HEADER, "not-the-secret")])
    sent = _run(middleware, scope)
    assert inner.calls == 0
    assert sent[0]["status"] == 401
    assert SECRET.encode() not in sent[1]["body"]


def test_health_passes_without_header(monkeypatch):
    """Container health probes are reachable without the secret."""
    middleware, inner = _build(monkeypatch, SECRET)
    sent = _run(middleware, _http_scope(path="/health"))
    assert inner.calls == 1
    assert sent[0]["status"] == 200


def test_root_passes_without_header(monkeypatch):
    """The root path is also open, as the module docstring states."""
    middleware, inner = _build(monkeypatch, SECRET)
    _run(middleware, _http_scope(path="/"))
    assert inner.calls == 1


def test_websocket_scope_passes_without_header(monkeypatch):
    """WebSocket connections are not checked (the browser cannot send the secret)."""
    middleware, inner = _build(monkeypatch, SECRET)
    scope = {"type": "websocket", "path": "/api/v1/ws/chat/1", "headers": []}
    _run(middleware, scope)
    assert inner.calls == 1


def test_lifespan_scope_passes_without_header(monkeypatch):
    """Lifespan startup/shutdown must always reach the app."""
    middleware, inner = _build(monkeypatch, SECRET)
    _run(middleware, {"type": "lifespan", "headers": []})
    assert inner.calls == 1


def test_get_internal_secret_reads_env(monkeypatch):
    """The helper returns the configured value, stripped, or None."""
    monkeypatch.setenv(INTERNAL_SECRET_ENV, f"  {SECRET}  ")
    assert get_internal_secret() == SECRET
    monkeypatch.delenv(INTERNAL_SECRET_ENV, raising=False)
    assert get_internal_secret() is None
