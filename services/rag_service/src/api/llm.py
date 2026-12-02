"""LLM chat router (router layer): ``POST /api/v1/rag/llm/chat``.

Thin HTTP wrapper around ``llm_graph.run_llm_graph`` (LangGraph + ChatOllama, Gemma by
default). chat-service calls it through the gateway for ``@model`` messages.

NOTE: main.py mounts this router under ``/api/v1/rag`` so the gateway path
``/rag/llm/chat`` resolves to ``/api/v1/rag/llm/chat`` (bug G3 fixed).
"""

import os

from fastapi import APIRouter, Header, HTTPException
from pydantic import BaseModel, Field
from shared.logger import get_logger
from shared.rate_limit import SlidingWindowLimiter

from services.llm_graph.openai_compatible_graph import run_llm_graph


def _env_int(name: str, default: int) -> int:
    """Read a positive int from the environment; fall back to ``default`` when unset or invalid.

    Why: a typo in a limit env var must not stop the service from booting.
    """
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        return default
    return value if value > 0 else default


# Input size caps (pydantic rejects larger bodies with 422, before any LLM call).
LLM_MAX_MESSAGE_CHARS = _env_int("LLM_MAX_MESSAGE_CHARS", 8000)
LLM_MAX_SYSTEM_PROMPT_CHARS = _env_int("LLM_MAX_SYSTEM_PROMPT_CHARS", 4000)
# Per-user request budget per minute; each LLM call is slow and costs money.
LLM_RATE_PER_MINUTE = _env_int("LLM_RATE_PER_MINUTE", 10)
# Per-process limiter: with several workers the effective limit is multiplied by the
# worker count (see shared.rate_limit).
_llm_limiter = SlidingWindowLimiter(LLM_RATE_PER_MINUTE, 60.0)

router = APIRouter(prefix="/llm", tags=["llm"])
logger = get_logger("rag-service")


class LLMChatRequest(BaseModel):
    """Request body for ``POST /llm/chat``: user message plus an optional system prompt."""

    message: str = Field(
        ...,
        min_length=1,
        max_length=LLM_MAX_MESSAGE_CHARS,
        description="User message to send to the LLM",
    )
    system_prompt: str | None = Field(
        None,
        max_length=LLM_MAX_SYSTEM_PROMPT_CHARS,
        description="Optional system prompt (role, tone, constraints)",
    )


class LLMChatResponse(BaseModel):
    """Response body for ``POST /llm/chat``: ``success`` flag and the model's reply text."""

    success: bool
    reply: str


@router.post("/chat", response_model=LLMChatResponse)
async def llm_chat(
    body: LLMChatRequest,
    x_user_id: str | None = Header(default=None, alias="x-user-id"),
):
    """POST /llm/chat (full path ``/api/v1/rag/llm/chat``) - run the LLM graph and return its reply.

    Auth: none checked here; the gateway protects the prefix. The ``x-user-id`` header
    (set by the gateway) keys the per-user rate limit; without it all such calls share
    the ``anonymous`` bucket.
    Body: ``LLMChatRequest`` (``message`` 1..``LLM_MAX_MESSAGE_CHARS`` chars, optional
    ``system_prompt`` up to ``LLM_MAX_SYSTEM_PROMPT_CHARS``).
    Returns: ``LLMChatResponse``. Provider settings come from env: ``GEMMA_BASE_URL`` /
    ``OLLAMA_BASE_URL``, ``GEMMA_MODEL``, ``GEMMA_API_KEY``, ``LLM_TEMPERATURE``,
    ``LLM_NUM_PREDICT`` (see ``services/llm_graph/config.py``).
    Errors: 400 (``ValueError`` from the graph), 422 (body too long), 429 (rate limit,
    with ``Retry-After``), 502 (provider call failed; generic detail, no provider text).
    """
    key = (x_user_id or "").strip() or "anonymous"
    if not _llm_limiter.allow(key):
        # Retry-After tells well-behaved clients when a slot frees up (whole seconds).
        retry_after = max(1, int(_llm_limiter.retry_after(key) + 0.999))
        logger.warning("LLM request rate limited: retry_after=%d", retry_after)
        raise HTTPException(
            status_code=429,
            detail="Too many model requests, try again shortly.",
            headers={"Retry-After": str(retry_after)},
        )
    try:
        reply = await run_llm_graph(
            body.message,
            system_prompt=body.system_prompt,
        )
        return LLMChatResponse(success=True, reply=reply)
    except ValueError as e:
        logger.warning("LLM request rejected: reason=%s", e)
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        # Provider errors can contain URLs or keys, so the response and the log carry
        # only the exception type; the traceback was already logged by the model node.
        logger.error("LLM request failed: error_type=%s", type(e).__name__)
        raise HTTPException(
            status_code=502,
            detail="LLM request failed. Try again later.",
        ) from e
