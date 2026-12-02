"""Tests for the ``POST /llm/chat`` input caps, per-user rate limit and error detail.

Run from ``services/rag_service``: ``.venv\\Scripts\\python.exe -m pytest tests``.
The LLM graph is replaced by a fake, so no Ollama/Gemma call is made.
NOTE: rag-service has no venv in this checkout; these tests were written but not run.
"""

import sys
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

# Imports in this service are relative to src/ (see .claude/rules/backend.md).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from api import llm as llm_api  # noqa: E402


@pytest.fixture
def client(monkeypatch):
    """App with only the LLM router; the rate limiter starts empty for each test."""
    llm_api._llm_limiter.reset()
    app = FastAPI()
    app.include_router(llm_api.router, prefix="/api/v1/rag")
    return TestClient(app)


def _fake_graph(monkeypatch, reply="ok", error=None):
    """Replace the graph call; returns the list of prompts it received."""
    calls: list[str] = []

    async def fake(message, system_prompt=None):
        calls.append(message)
        if error is not None:
            raise error
        return reply

    monkeypatch.setattr(llm_api, "run_llm_graph", fake)
    return calls


def test_message_over_cap_is_rejected_before_llm(client, monkeypatch):
    """A message longer than LLM_MAX_MESSAGE_CHARS gets 422 and no graph call."""
    calls = _fake_graph(monkeypatch)
    res = client.post(
        "/api/v1/rag/llm/chat",
        json={"message": "x" * (llm_api.LLM_MAX_MESSAGE_CHARS + 1)},
    )
    assert res.status_code == 422
    assert calls == []


def test_system_prompt_over_cap_is_rejected(client, monkeypatch):
    """A system prompt longer than LLM_MAX_SYSTEM_PROMPT_CHARS gets 422."""
    calls = _fake_graph(monkeypatch)
    res = client.post(
        "/api/v1/rag/llm/chat",
        json={"message": "hi", "system_prompt": "x" * (llm_api.LLM_MAX_SYSTEM_PROMPT_CHARS + 1)},
    )
    assert res.status_code == 422
    assert calls == []


def test_per_user_limit_returns_429_with_retry_after(client, monkeypatch):
    """After LLM_RATE_PER_MINUTE calls the same user gets 429 and Retry-After."""
    calls = _fake_graph(monkeypatch)
    headers = {"x-user-id": "42"}
    for _ in range(llm_api.LLM_RATE_PER_MINUTE):
        assert client.post("/api/v1/rag/llm/chat", json={"message": "hi"}, headers=headers).status_code == 200
    res = client.post("/api/v1/rag/llm/chat", json={"message": "hi"}, headers=headers)
    assert res.status_code == 429
    assert int(res.headers["Retry-After"]) >= 1
    assert len(calls) == llm_api.LLM_RATE_PER_MINUTE


def test_other_user_is_not_limited(client, monkeypatch):
    """One user's exhausted budget does not block a different user."""
    _fake_graph(monkeypatch)
    for _ in range(llm_api.LLM_RATE_PER_MINUTE):
        client.post("/api/v1/rag/llm/chat", json={"message": "hi"}, headers={"x-user-id": "1"})
    res = client.post("/api/v1/rag/llm/chat", json={"message": "hi"}, headers={"x-user-id": "2"})
    assert res.status_code == 200


def test_provider_error_detail_is_generic(client, monkeypatch):
    """Provider error text (may hold URLs or keys) is not echoed in the 502 detail."""
    _fake_graph(monkeypatch, error=RuntimeError("connect to http://secret-host:11434 failed"))
    res = client.post("/api/v1/rag/llm/chat", json={"message": "hi"})
    assert res.status_code == 502
    assert "secret-host" not in res.text
    assert res.json()["detail"] == "LLM request failed. Try again later."
