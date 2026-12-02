"""Tests that the gateway owns the ``x-client-ip`` header sent upstream.

Run from ``services/api_gateway``: ``.venv\\Scripts\\python.exe -m pytest tests``.
A client-sent ``x-client-ip`` must never reach the upstream; the gateway sets it from
the socket peer. The upstream is an ``httpx.MockTransport``; no network is used.
"""

import os
import sys
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

# Imports in this service are relative to src/ (see .claude/rules/backend.md).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
# core.config refuses to import without a JWT secret; a dummy value is enough here.
os.environ.setdefault("JWT_SECRET_KEY", "test-only-secret")

from api.router import router as gateway_router  # noqa: E402

# Captured before monkeypatching so the patched factory can build a real client.
_REAL_ASYNC_CLIENT = httpx.AsyncClient


@pytest.fixture
def upstream(monkeypatch):
    """Route proxied calls to a recorder; returns the list of upstream requests."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Record the request and answer 200."""
        seen.append(request)
        return httpx.Response(200, json={"ok": True})

    transport = httpx.MockTransport(handler)

    def factory(*args, **kwargs):
        """Return a real AsyncClient that uses the mock transport."""
        kwargs["transport"] = transport
        return _REAL_ASYNC_CLIENT(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", factory)
    return seen


@pytest.fixture
def client():
    """Test client over an app that mounts only the gateway router."""
    app = FastAPI()
    app.include_router(gateway_router)
    return TestClient(app)


def test_client_sent_client_ip_is_replaced(client, upstream):
    """A forged ``x-client-ip`` is dropped and replaced by the socket peer address."""
    client.get("/auth/login", headers={"x-client-ip": "10.66.66.66"})
    assert len(upstream) == 1
    sent = upstream[0].headers.get("x-client-ip")
    assert sent != "10.66.66.66"
    # TestClient's peer is "testclient"; the gateway must still set its own value.
    assert sent == "testclient"


def test_client_ip_is_set_even_without_client_header(client, upstream):
    """Without a client header the gateway still adds its own ``x-client-ip``."""
    client.get("/auth/login")
    assert upstream[0].headers.get("x-client-ip") == "testclient"
