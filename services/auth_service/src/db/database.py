"""Async database engine and per-request session dependency (config/infrastructure layer).

Builds the SQLAlchemy async engine for the shared Supabase Postgres and exposes
``get_async_session`` for FastAPI ``Depends``.
"""

import os
from typing import AsyncGenerator
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine, async_sessionmaker
from sqlmodel.ext.asyncio.session import AsyncSession
from core.config import setting
from shared.db_ssl import resolve_db_ssl

# Create an asynchronous SQLAlchemy
engine: AsyncEngine = create_async_engine (
        setting.DATABASE_URL,
        echo=False,  # Set to False in production
        future=True,
        # SECURITY: keep bound values (tokens, emails, password hashes) out of DB error
        # messages, which end up in logs/auth-service/*.log via logger.exception.
        hide_parameters=True,
        pool_pre_ping=True,
        pool_recycle=300,
        # TLS: DB_SSL overrides the default. Unset means TLS for remote hosts and none for
        # localhost (see shared/db_ssl.py). Invalid DB_SSL raises at import, so the
        # service fails to start instead of connecting without TLS.
        # command_timeout is in seconds.
        connect_args={
            "ssl": resolve_db_ssl(setting.DATABASE_URL, os.getenv("DB_SSL")),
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
    """FastAPI dependency yielding one ``AsyncSession`` per request.

    The session is closed when the request finishes. Commits and rollbacks are
    done by the repositories, not here.

    Yields:
        An open async SQLModel session bound to the shared engine.
    """
    async with async_session_factory() as session:
        yield session
