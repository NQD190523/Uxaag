"""Tests for auth brute-force limits and the async bcrypt helpers.

Run from ``services/auth_service``: ``.venv\\Scripts\\python.exe -m pytest tests``.
The DB session is overridden with a stub and the service calls are replaced by fakes,
so no database is touched. The point is that a refused request never reaches the
service (no DB, no bcrypt) and that the limit keys behave as documented.
"""

import asyncio
import os
import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

# Imports in this service are relative to src/ (see .claude/rules/backend.md).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://test:test@127.0.0.1:1/test-only")
os.environ.setdefault("JWT_SECRET_KEY", "test-only-secret")
os.environ.setdefault("JWT_ALGORITHM", "HS256")

from api import endpoints  # noqa: E402
from core.security import hash_password_async, verify_password_async  # noqa: E402
from db.database import get_async_session  # noqa: E402
from shared.rate_limit import SlidingWindowLimiter  # noqa: E402

LOGIN = "/api/v1/auth/login"
REGISTER = "/api/v1/auth/register"
BODY = {"email": "Alice@Example.com", "password": "password123"}


@pytest.fixture
def calls(monkeypatch):
    """Replace the service methods with fakes that count calls and always refuse.

    A refused call raises ValueError, which the router maps to 401/400, so an allowed
    request is visible as a non-429 status code.
    """
    counts = {"login": 0, "register": 0}

    async def fake_login(self, login_data, session):
        """Count the call and refuse the login."""
        counts["login"] += 1
        raise ValueError("Invalid email or password")

    async def fake_register(self, data, session):
        """Count the call and refuse the registration."""
        counts["register"] += 1
        raise ValueError("Email is already registered")

    monkeypatch.setattr(endpoints.auth_service.__class__, "login_user", fake_login)
    monkeypatch.setattr(endpoints.auth_service.__class__, "register_user", fake_register)
    return counts


@pytest.fixture
def client(calls):
    """App with the auth router; DB dependency stubbed; limiters reset for each test."""
    for limiter in (
        endpoints._login_email_limiter,
        endpoints._login_ip_limiter,
        endpoints._register_ip_limiter,
    ):
        limiter.reset()
    app = FastAPI()
    app.include_router(endpoints.router, prefix="/api/v1")
    app.dependency_overrides[get_async_session] = lambda: None
    return TestClient(app)


def test_login_email_limit_returns_429_before_service(client, calls, monkeypatch):
    """After the per-email budget, login gets 429 + Retry-After and the service is not called."""
    monkeypatch.setattr(endpoints, "_login_email_limiter", SlidingWindowLimiter(2, 60))
    for _ in range(2):
        assert client.post(LOGIN, json=BODY, headers={"x-client-ip": "1.1.1.1"}).status_code == 401
    res = client.post(LOGIN, json=BODY, headers={"x-client-ip": "1.1.1.1"})
    assert res.status_code == 429
    assert res.json() == {"detail": "Too many attempts, try again later."}
    assert int(res.headers["Retry-After"]) >= 1
    assert calls["login"] == 2


def test_email_key_is_case_insensitive(client, calls, monkeypatch):
    """"Alice@x" and "alice@x" share one budget."""
    monkeypatch.setattr(endpoints, "_login_email_limiter", SlidingWindowLimiter(1, 60))
    headers = {"x-client-ip": "2.2.2.2"}
    assert client.post(LOGIN, json=BODY, headers=headers).status_code == 401
    lower = {"email": "alice@example.com", "password": "password123"}
    assert client.post(LOGIN, json=lower, headers=headers).status_code == 429


def test_login_ip_limit_applies_across_emails(client, calls, monkeypatch):
    """One client IP cannot try many different emails past the per-IP budget."""
    monkeypatch.setattr(endpoints, "_login_ip_limiter", SlidingWindowLimiter(2, 60))
    headers = {"x-client-ip": "3.3.3.3"}
    for n in range(2):
        body = {"email": f"user{n}@example.com", "password": "password123"}
        assert client.post(LOGIN, json=body, headers=headers).status_code == 401
    body = {"email": "user9@example.com", "password": "password123"}
    assert client.post(LOGIN, json=body, headers=headers).status_code == 429


def test_different_client_ips_have_separate_budgets(client, calls, monkeypatch):
    """The IP comes from x-client-ip, so two gateway-reported clients do not share a budget."""
    monkeypatch.setattr(endpoints, "_login_ip_limiter", SlidingWindowLimiter(1, 60))
    body = {"email": "a@example.com", "password": "password123"}
    assert client.post(LOGIN, json=body, headers={"x-client-ip": "4.4.4.4"}).status_code == 401
    assert client.post(LOGIN, json=body, headers={"x-client-ip": "4.4.4.4"}).status_code == 429
    assert client.post(LOGIN, json=body, headers={"x-client-ip": "5.5.5.5"}).status_code == 401


def test_register_ip_limit_returns_429_before_service(client, calls, monkeypatch):
    """Register is limited per IP; the refused call never reaches the service."""
    monkeypatch.setattr(endpoints, "_register_ip_limiter", SlidingWindowLimiter(1, 60))
    body = {"email": "new@example.com", "password": "password123", "full_name": "New"}
    headers = {"x-client-ip": "6.6.6.6"}
    assert client.post(REGISTER, json=body, headers=headers).status_code == 400
    res = client.post(REGISTER, json=body, headers=headers)
    assert res.status_code == 429
    assert calls["register"] == 1


def test_per_ip_limits_are_off_by_default(client, calls):
    """Default config: the per-IP limits are 0 (off), because browser logins all reach
    the gateway from the Next.js server's IP and would otherwise share one budget."""
    from core.config import setting

    assert setting.LOGIN_RATE_PER_IP == 0
    assert setting.REGISTER_RATE_PER_IP == 0
    body = {"email": "new@example.com", "password": "password123", "full_name": "New"}
    for _ in range(10):
        assert client.post(REGISTER, json=body).status_code == 400


def test_bcrypt_async_helpers_round_trip():
    """The async helpers hash and verify with the same scheme as SecurityUtil."""

    async def scenario():
        """Hash then verify right and wrong passwords off the event loop."""
        hashed = await hash_password_async("correct horse")
        assert await verify_password_async("correct horse", hashed) is True
        assert await verify_password_async("wrong password", hashed) is False
        # A malformed stored hash is a mismatch, not an error.
        assert await verify_password_async("x", "not-a-bcrypt-hash") is False

    asyncio.run(scenario())
