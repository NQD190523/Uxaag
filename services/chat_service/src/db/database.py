"""Database layer: async SQLAlchemy engine and session helpers for chat-service.

Connects to the shared Supabase Postgres (URL from ``config``). Use
``get_async_session`` for HTTP requests and ``get_background_session`` for
WebSocket / ``asyncio.create_task`` work that outlives a request.
"""

import asyncio
from contextlib import asynccontextmanager
from typing import AsyncGenerator, AsyncIterator
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine, async_sessionmaker
from sqlmodel.ext.asyncio.session import AsyncSession
from core.config import config
from shared.logger import get_logger

# Get configured logger
logger = get_logger("chat-service")
# Create an asynchronous SQLAlchemy engine
engine: AsyncEngine = create_async_engine (
        config.get_database_url(),
        echo=False,  # Set to True to log every SQL statement (noisy)
        future=True,
        # SECURITY: keep bound values (message text, ids) out of DB error messages,
        # which end up in logs/chat-service/*.log via logger.exception.
        hide_parameters=True,
        # Recycle pooled connections every 5 minutes so ones dropped by the DB/pooler
        # are replaced. No pool_pre_ping: it sent an extra round trip (~230 ms to the
        # us-east-2 pooler) before every request's first query.
        pool_recycle=300,
        connect_args={
            # asyncpg options: TLS disabled and a 60 s per-query timeout.
            "ssl": False,
            "command_timeout": 60,
        },
)

# Session factory, create new session every request
async_session_factory = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)

# Dependency to get DB session
async def get_async_session() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency yielding one request-scoped async session.

    The session is closed when the request finishes.

    Yields:
        An ``AsyncSession`` (``expire_on_commit=False``, ``autoflush=False``).
    """
    async with async_session_factory() as session:
        yield session
    
# For websocket/background flows where explicit context management is needed.
@asynccontextmanager
async def get_background_session() -> AsyncIterator[AsyncSession]:
    """Provide an explicit async context manager for non-request DB work.

    Why: request-scoped sessions are closed when the HTTP/WebSocket handler
    returns, so fire-and-forget tasks must open their own session.

    Yields:
        A fresh ``AsyncSession`` that is always closed on exit.
    """
    async with async_session_factory() as session:
        try:
            yield session
        finally:
            await session.close()


# Connections opened by ``warm_pool`` at startup. Why: opening one to the remote pooler
# takes ~1 s (TCP + auth handshake), which the first requests after a restart paid.
POOL_WARM_CONNECTIONS = 3
# Upper bound for the whole warm-up, in seconds.
WARM_TIMEOUT_SECONDS = 10


async def warm_pool(connections: int = POOL_WARM_CONNECTIONS) -> None:
    """Open a few pooled DB connections up front so early requests skip the handshake.

    Never raises: a DB that is down at startup must not stop the service from
    booting (requests then fail and log on their own).

    Args:
        connections: How many connections to open concurrently (below the
            engine's default ``pool_size`` of 5, so they all stay pooled).
    """

    async def _open_one() -> None:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))

    try:
        # Capped so a DB that is down cannot hold up startup for asyncpg's 60 s
        # default connect timeout.
        await asyncio.wait_for(
            asyncio.gather(*(_open_one() for _ in range(connections))),
            timeout=WARM_TIMEOUT_SECONDS,
        )
        logger.info("DB pool warmed connections=%d", connections)
    except Exception as e:
        # Only the exception class: its text can include the DB host.
        logger.warning("DB pool warm-up failed error=%s", type(e).__name__)
