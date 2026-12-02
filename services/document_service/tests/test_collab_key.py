"""Tests for the collab-key endpoint and derivation (services/collab_key.py).

Run from ``services/document_service``: ``.venv\\Scripts\\python.exe -m pytest tests``.
chat-service is never called: ``fetch_room_membership`` is replaced by a fake, and the
storage root is pointed at a temp folder before the router module (which creates its
singletons at import) is loaded.
"""

import os
import re
import sys
import tempfile
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

# Imports in this service are relative to src/ (see .claude/rules/backend.md).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
# Keep the router's import-time storage folder out of the repo.
os.environ.setdefault("DOCUMENT_STORAGE_ROOT", tempfile.mkdtemp(prefix="doc-test-"))

from api import endpoints  # noqa: E402
from services import collab_key, room_access  # noqa: E402

AUTH = {"x-user-id": "7", "Authorization": "Bearer test-token"}
HEX64 = re.compile(r"^[0-9a-f]{64}$")


@pytest.fixture
def client(monkeypatch):
    """App with the real documents router mounted at ``/api/v1``, membership faked."""
    state = {"answer": True}

    async def fake_fetch(*, chat_room_id, authorization):
        return state["answer"]

    room_access.clear_membership_cache()
    monkeypatch.setattr(room_access, "fetch_room_membership", fake_fetch)
    monkeypatch.setenv("COLLAB_KEY_SECRET", "test-secret-value")
    app = FastAPI()
    app.include_router(endpoints.router, prefix="/api/v1")
    test_client = TestClient(app)
    test_client.state = state  # type: ignore[attr-defined]
    yield test_client
    room_access.clear_membership_cache()


def test_member_gets_64_hex_key(client):
    """A member receives the room key with ``Cache-Control: no-store``."""
    res = client.get("/api/v1/documents/chat-room/5/collab-key", headers=AUTH)
    assert res.status_code == 200
    body = res.json()
    assert body["chat_room_id"] == 5
    assert HEX64.match(body["room_key"])
    assert res.headers["cache-control"] == "no-store"


def test_key_is_stable_per_room_and_differs_between_rooms(client):
    first = client.get("/api/v1/documents/chat-room/5/collab-key", headers=AUTH).json()
    again = client.get("/api/v1/documents/chat-room/5/collab-key", headers=AUTH).json()
    other = client.get("/api/v1/documents/chat-room/6/collab-key", headers=AUTH).json()
    assert first["room_key"] == again["room_key"]
    assert first["room_key"] != other["room_key"]


def test_non_member_gets_403(client):
    client.state["answer"] = False
    res = client.get("/api/v1/documents/chat-room/5/collab-key", headers=AUTH)
    assert res.status_code == 403
    assert "room_key" not in res.text


def test_unset_secret_still_works_and_warns_once(client, monkeypatch):
    """Without COLLAB_KEY_SECRET the endpoint still answers, and warns a single time."""
    monkeypatch.delenv("COLLAB_KEY_SECRET", raising=False)
    monkeypatch.setattr(collab_key, "_fallback_secret", None)
    monkeypatch.setattr(collab_key, "_warned_missing_secret", False)
    warnings = []

    class FakeLogger:
        """Records warnings instead of writing them to the log file."""

        def warning(self, message, *args):
            warnings.append(message)

    monkeypatch.setattr(collab_key, "logger", FakeLogger())

    first = client.get("/api/v1/documents/chat-room/5/collab-key", headers=AUTH)
    second = client.get("/api/v1/documents/chat-room/5/collab-key", headers=AUTH)
    assert first.status_code == 200 and HEX64.match(first.json()["room_key"])
    # The per-process fallback keeps the key stable within the process.
    assert first.json()["room_key"] == second.json()["room_key"]
    assert len(warnings) == 1
    assert "per-process secret" in warnings[0]
