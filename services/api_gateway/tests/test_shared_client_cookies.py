"""Tests that the gateway's shared upstream client never carries cookies between requests.

Why: since 2026-11-30 the gateway reuses one ``httpx.AsyncClient`` (``api/proxy.py``).
With httpx's default cookie jar it would store a user's ``refresh_token`` from an auth
response and send it on later requests of other users that have no ``Cookie`` header.

Run from ``services/api_gateway``: ``.venv\\Scripts\\python.exe -m pytest tests``.
No network: upstream answers come from ``httpx.MockTransport``.
"""

import asyncio
import os
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("JWT_SECRET_KEY", "test-only-secret")

from api import proxy  # noqa: E402


def _client_with_mock_upstream(seen: list):
    """Shared client whose upstream records each request's Cookie header.

    The first answer sets a refresh cookie, like auth-service's login does.
    """

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("cookie"))
        return httpx.Response(
            200, headers={"set-cookie": "refresh_token=ALICE; Path=/; HttpOnly"}
        )

    asyncio.run(proxy.close_http_client())
    client = proxy.get_http_client()
    # Private attribute, test-only: route requests to the mock instead of the network.
    client._transport = httpx.MockTransport(handler)
    return client


def test_set_cookie_is_not_replayed_to_the_next_caller():
    seen: list = []
    client = _client_with_mock_upstream(seen)

    async def run():
        first = await client.get("http://127.0.0.1:8006/api/v1/auth/login")
        # Next caller has no cookie; also another upstream on the same host.
        await client.get("http://127.0.0.1:8006/api/v1/auth/refresh")
        await client.get("http://127.0.0.1:8005/api/v1/chat/user-chat-rooms")
        return first

    first = asyncio.run(run())
    # The browser still receives Set-Cookie (proxy.py copies response headers)...
    assert "refresh_token=ALICE" in first.headers["set-cookie"]
    # ...but the client stored nothing and sent nothing afterwards.
    assert len(client.cookies.jar) == 0
    assert seen == [None, None, None]
    asyncio.run(proxy.close_http_client())


def test_callers_own_cookie_header_is_still_forwarded():
    seen: list = []
    client = _client_with_mock_upstream(seen)

    async def run():
        await client.get(
            "http://127.0.0.1:8006/api/v1/auth/refresh",
            headers={"cookie": "refresh_token=BOB"},
        )

    asyncio.run(run())
    assert seen == ["refresh_token=BOB"]
    asyncio.run(proxy.close_http_client())
