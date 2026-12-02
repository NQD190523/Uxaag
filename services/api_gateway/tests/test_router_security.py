"""Tests for gateway path hardening and the upstream secret header.

Run from ``services/api_gateway``: ``.venv\\Scripts\\python.exe -m pytest tests``.
Covers ``api/router.py`` (dot-segment refusal, before service lookup) and
``api/proxy.py`` (client ``x-internal-secret`` dropped, gateway's own added). The
upstream is replaced with ``httpx.MockTransport``, so no network or real service is used.
"""

import asyncio
import os
import sys
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from shared.internal_auth import INTERNAL_SECRET_ENV

# Imports in this service are relative to src/ (see .claude/rules/backend.md).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
# core.config refuses to import without a JWT secret; a dummy value is enough here.
os.environ.setdefault("JWT_SECRET_KEY", "test-only-secret")

from api.router import gateway_router as gateway_router_handler  # noqa: E402
from api.router import router as gateway_router  # noqa: E402

# Captured before any monkeypatching so the patched factory can still build a real client.
_REAL_ASYNC_CLIENT = httpx.AsyncClient


@pytest.fixture
def upstream(monkeypatch):
    """Route every proxied call to a recorder; returns the list of upstream requests."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        """Record the request and answer 200 like a healthy upstream."""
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
    """Test client over a minimal app that mounts only the gateway router."""
    app = FastAPI()
    app.include_router(gateway_router)
    return TestClient(app)


@pytest.mark.parametrize(
    "path",
    [
        "/auth/%2e%2e/user/matching-users",  # decoded once by Starlette to ".."
        "/auth/%2E%2E/user/matching-users",  # upper-case encoding
        "/auth/%252e%252e/user/matching-users",  # double encoded: needs the 2nd unquote
        "/auth/%2e/user/matching-users",  # single-dot segment
    ],
)
def test_dot_segments_are_refused_and_never_proxied(client, upstream, path):
    """Any dot segment, encoded or double-encoded, gets 400 and no upstream call."""
    res = client.get(path)
    assert res.status_code == 400
    assert upstream == []


@pytest.mark.parametrize(
    "decoded_once",
    [
        # What uvicorn puts in scope["path"] after decoding the raw target once.
        # TestClient decodes twice, so these cases must call the handler directly.
        "auth/%2e%2e/user/matching-users",  # raw %252e%252e
        "auth/..%2f..%2fuser/x",  # raw ..%252f..%252f (encoded slash)
        "auth/%2e%2e%2fuser",  # raw %252e%252e%252f
    ],
)
def test_double_encoded_dot_segments_are_refused(upstream, decoded_once):
    """Double-encoded traversal, including via an encoded slash, gets 400 unproxied."""
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/" + decoded_once,
        "headers": [],
        "query_string": b"",
    }
    with pytest.raises(HTTPException) as exc:
        asyncio.run(gateway_router_handler(Request(scope), service=decoded_once))
    assert exc.value.status_code == 400
    assert upstream == []


def test_normal_path_is_still_routed(client, upstream):
    """A plain path reaches the configured upstream with the prefix stripped."""
    res = client.get("/auth/login")
    assert res.status_code == 200
    assert len(upstream) == 1
    assert upstream[0].url.path.endswith("/login")


def test_client_secret_header_is_dropped_when_unset(client, upstream, monkeypatch):
    """With no gateway secret configured, a client-sent secret is not forwarded."""
    monkeypatch.delenv(INTERNAL_SECRET_ENV, raising=False)
    client.get("/auth/login", headers={"x-internal-secret": "forged"})
    assert "x-internal-secret" not in upstream[0].headers


def test_gateway_adds_its_own_secret_and_drops_the_client_one(
    client, upstream, monkeypatch
):
    """With the secret configured, upstream sees only the gateway's value."""
    monkeypatch.setenv(INTERNAL_SECRET_ENV, "gateway-secret-value")
    client.get("/auth/login", headers={"x-internal-secret": "forged"})
    assert upstream[0].headers["x-internal-secret"] == "gateway-secret-value"
