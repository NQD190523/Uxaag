"""Tests for batch B auth fixes: logout (LEAD 9) and refresh-token rotation (LEAD 7).

Covers the single-use consume, reuse detection (revoke all of the user's tokens),
row-lock ordering, single commit, rollback on failure, and the ``POST /logout``
cookie clearing.

No DB: repositories are in-memory fakes, the session is a counting stub. The
endpoint module is imported with ``db.database`` and ``core.config`` replaced by
stubs, so no engine is created and no ``.env`` is read.

Run from ``services/auth_service``: ``.venv\\Scripts\\python.exe -m pytest tests``.
"""

import asyncio
import importlib
import sys
import types
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

# Imports in this service are relative to src/ (see .claude/rules/backend.md).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from core.security import SecurityUtil  # noqa: E402
from services import auth_service as auth_mod  # noqa: E402
from services.auth_service import AuthService  # noqa: E402

SECRET = "test-only-secret"
FUTURE = datetime.utcnow() + timedelta(days=1)
PAST = datetime.utcnow() - timedelta(days=1)


def _service() -> AuthService:
    """AuthService with a real SecurityUtil and a throwaway secret."""
    return AuthService(
        security_util=SecurityUtil(
            jwt_secret_key=SECRET,
            access_token_expire_minutes=30,
            refresh_token_expire_days=7,
        )
    )


class _Session:
    """Session stub that counts commits and rollbacks."""

    def __init__(self):
        self.commits = 0
        self.rollbacks = 0

    async def commit(self):
        self.commits += 1

    async def rollback(self):
        self.rollbacks += 1


class _Repo:
    """In-memory RefreshTokenRepository. ``rows`` is keyed by raw token; ``events``
    records the order of the calls that matter for the rotation."""

    rows: dict = {}
    events: list = []

    def __init__(self, session):
        pass

    async def get_by_token(self, token):
        return _Repo.rows.get(token)

    async def lock_user_row(self, user_id):
        _Repo.events.append(("lock", user_id))

    async def consume(self, token):
        row = _Repo.rows.get(token)
        if row is not None and not row.revoked and row.expires_at > datetime.utcnow():
            row.revoked = True
            _Repo.events.append(("consume", token))
            return row.user_id
        return None

    async def create(self, user_id, token, expires_at, *, commit=True):
        _Repo.events.append(("create", commit))

    async def revoke_all_for_user(self, user_id):
        _Repo.events.append(("revoke_all", user_id))
        for row in _Repo.rows.values():
            if row.user_id == user_id:
                row.revoked = True

    async def revoke_by_token(self, token):
        _Repo.events.append(("revoke", token))
        row = _Repo.rows.get(token)
        if row is None:
            return False
        row.revoked = True
        return True


class _Users:
    """UserRepository stand-in: returns ``user`` for any id (None = deleted user)."""

    user = None

    def __init__(self, session):
        pass

    async def get_user_by_id(self, user_id):
        return _Users.user


@pytest.fixture
def fakes(monkeypatch):
    """Patch the repositories used by AuthService with fresh in-memory state."""
    _Repo.rows = {
        "good": SimpleNamespace(user_id=42, revoked=False, expires_at=FUTURE),
        # Rotated long ago: a replay of it is theft.
        "reused": SimpleNamespace(
            user_id=42, revoked=True, expires_at=FUTURE,
            last_used_at=datetime.now() - timedelta(minutes=5),
        ),
        # Rotated a second ago by a concurrent refresh (e.g. a second tab).
        "raced": SimpleNamespace(
            user_id=42, revoked=True, expires_at=FUTURE,
            last_used_at=datetime.now() - timedelta(seconds=1),
        ),
        "expired": SimpleNamespace(
            user_id=42, revoked=False, expires_at=PAST, last_used_at=None
        ),
    }
    _Repo.events = []
    _Users.user = SimpleNamespace(user_id=42, email="u@example.com", is_active=True)
    monkeypatch.setattr(auth_mod, "RefreshTokenRepository", _Repo)
    monkeypatch.setattr(auth_mod, "UserRepository", _Users)
    return _Repo


# --- Service: refresh rotation ---------------------------------------------------------


def test_success_locks_then_consumes_and_commits_once(fakes):
    """Happy path: lock the user row, consume the old token, stage the new one, commit once."""
    session = _Session()
    result = asyncio.run(_service().refresh_token("good", session))

    assert result.token.refresh_token  # new raw token is issued
    kinds = [e[0] for e in fakes.events]
    assert kinds == ["lock", "consume", "create"]  # lock is taken before the consume
    assert ("create", False) in fakes.events  # insert is staged, not committed
    assert session.commits == 1
    assert session.rollbacks == 0


def test_reused_token_revokes_all_user_tokens_and_is_rejected(fakes):
    """Replaying a rotated token ends every session of that user and returns a 401-class error."""
    session = _Session()
    with pytest.raises(ValueError, match="revoked"):
        asyncio.run(_service().refresh_token("reused", session))

    assert ("revoke_all", 42) in fakes.events
    assert not any(e[0] == "create" for e in fakes.events)  # no new token issued
    assert session.rollbacks >= 1


def test_token_rotated_moments_ago_is_rejected_without_revoking_all(fakes):
    """Losing a race with a concurrent rotation (two tabs) is not treated as theft."""
    session = _Session()
    with pytest.raises(ValueError, match="revoked"):
        asyncio.run(_service().refresh_token("raced", session))

    assert not any(e[0] == "revoke_all" for e in fakes.events)
    assert not any(e[0] == "create" for e in fakes.events)


def test_unknown_token_is_rejected_before_any_lock(fakes):
    """An unknown token is refused without touching the user row or consuming anything."""
    session = _Session()
    with pytest.raises(ValueError, match="Invalid refresh token"):
        asyncio.run(_service().refresh_token("nope", session))
    assert fakes.events == []


def test_expired_token_is_rejected(fakes):
    """An expired token is refused with the expiry reason, and nothing is issued."""
    session = _Session()
    with pytest.raises(ValueError, match="expired"):
        asyncio.run(_service().refresh_token("expired", session))
    assert not any(e[0] == "create" for e in fakes.events)


def test_failure_after_consume_rolls_back(fakes):
    """If the user was deleted after the token was consumed, the transaction is rolled back."""
    _Users.user = None
    session = _Session()
    with pytest.raises(ValueError, match="User not found"):
        asyncio.run(_service().refresh_token("good", session))
    assert session.rollbacks == 1
    assert session.commits == 0
    assert not any(e[0] == "create" for e in fakes.events)


# --- Service: logout -------------------------------------------------------------------


def test_logout_revokes_the_presented_token(fakes):
    """Logout revokes exactly the token it was given."""
    asyncio.run(_service().logout("good", _Session()))
    assert ("revoke", "good") in fakes.events


def test_logout_without_token_is_a_noop(fakes):
    """No cookie: nothing is looked up or revoked."""
    asyncio.run(_service().logout(None, _Session()))
    assert fakes.events == []


# --- Endpoints: POST /logout and reuse over HTTP ---------------------------------------


@pytest.fixture
def endpoints(monkeypatch):
    """Import ``api.endpoints`` with DB and config replaced by stubs (no engine, no .env)."""
    cfg = types.ModuleType("core.config")
    cfg.setting = SimpleNamespace(
        JWT_SECRET_KEY=SECRET,
        JWT_ALGORITHM="HS256",
        ACCESS_TOKEN_EXPIRE_MINUTES=30,
        REFRESH_TOKEN_EXPIRE_DAYS=7,
        # Login/register rate limits (api/endpoints.py reads them at import).
        LOGIN_RATE_PER_EMAIL=10,
        LOGIN_RATE_PER_IP=30,
        REGISTER_RATE_PER_IP=5,
    )
    db = types.ModuleType("db.database")

    async def _no_session():
        yield None

    db.get_async_session = _no_session
    monkeypatch.setitem(sys.modules, "core.config", cfg)
    monkeypatch.setitem(sys.modules, "db.database", db)
    monkeypatch.delitem(sys.modules, "api.endpoints", raising=False)
    module = importlib.import_module("api.endpoints")
    yield module
    sys.modules.pop("api.endpoints", None)


@pytest.fixture
def client(endpoints, fakes):
    """TestClient for the auth router with the session dependency stubbed out."""
    app = FastAPI()
    app.include_router(endpoints.router, prefix="/api/v1")
    app.dependency_overrides[endpoints.get_async_session] = lambda: _Session()
    return TestClient(app)


def _cleared(set_cookie: str) -> bool:
    """True if a Set-Cookie header expires the refresh cookie (max-age=0)."""
    return set_cookie.startswith("refresh_token=") and "max-age=0" in set_cookie.lower()


def test_logout_revokes_cookie_token_and_clears_cookie(client, fakes):
    """POST /logout with the cookie: 204, the token is revoked, the cookie is deleted."""
    client.cookies.set("refresh_token", "good")
    res = client.post("/api/v1/auth/logout")

    assert res.status_code == 204
    assert ("revoke", "good") in fakes.events
    assert _cleared(res.headers["set-cookie"])


def test_logout_without_cookie_still_succeeds(client, fakes):
    """No cookie: 204 and a cookie-clearing header, and no revoke is attempted."""
    res = client.post("/api/v1/auth/logout")

    assert res.status_code == 204
    assert fakes.events == []
    assert _cleared(res.headers["set-cookie"])


def test_logout_clears_cookie_even_if_revoke_fails(client, fakes, monkeypatch):
    """A DB error during revoke is logged; the client still gets the cookie cleared."""

    async def _boom(self, token):
        raise RuntimeError("db down")

    monkeypatch.setattr(_Repo, "revoke_by_token", _boom)
    client.cookies.set("refresh_token", "good")
    res = client.post("/api/v1/auth/logout")

    assert res.status_code == 204
    assert _cleared(res.headers["set-cookie"])


def test_refresh_over_http_with_reused_token_returns_401(client, fakes):
    """The endpoint maps the reuse rejection to 401 and revokes the user's tokens."""
    client.cookies.set("refresh_token", "reused")
    res = client.post("/api/v1/auth/refresh")

    assert res.status_code == 401
    assert ("revoke_all", 42) in fakes.events
