"""TLS mode for the shared Postgres connection (shared layer, used by auth and chat).

Both services pass the result as asyncpg's ``ssl`` connect argument. The rule:

* ``DB_SSL`` env var, when set: ``disable`` -> ``False`` (no TLS); ``prefer``,
  ``require`` or ``verify-full`` are passed to asyncpg unchanged. Any other value is an
  error, so a typo cannot silently turn TLS off.
* ``DB_SSL`` unset: a local host (``localhost``, ``127.0.0.1``, ``::1``) gets no TLS, as
  for a developer's own Postgres; any other host (Supabase) requires TLS.

Why: the database is hosted remotely, so the connection must be encrypted by default.
Local development still works without certificates.

SECURITY: the URL is parsed but never logged or echoed. Parse errors are re-raised
without the original message, because SQLAlchemy's message contains the URL.
"""

from __future__ import annotations

from sqlalchemy.engine import make_url

# Hosts that mean "this machine": plain connection is fine there.
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
# Values of DB_SSL that map to asyncpg sslmode strings (disable is handled separately).
_SSL_MODES = frozenset({"prefer", "require", "verify-full"})


def resolve_db_ssl(database_url: str, env_value: str | None) -> bool | str:
    """Return the asyncpg ``ssl`` argument for the database connection.

    Args:
        database_url: The SQLAlchemy URL (``DATABASE_URL``). Only its host is read.
        env_value: The raw ``DB_SSL`` value, or ``None`` when the variable is unset.

    Returns:
        ``False`` (no TLS), or one of ``"prefer"``, ``"require"``, ``"verify-full"``.

    Raises:
        ValueError: ``DB_SSL`` has an unknown value, or the URL cannot be parsed. The
            message never includes the URL.
    """
    raw = (env_value or "").strip().lower()
    if raw:
        if raw == "disable":
            return False
        if raw in _SSL_MODES:
            return raw
        raise ValueError(
            "DB_SSL must be one of: disable, prefer, require, verify-full "
            "(unrecognised value given; check the service .env)"
        )

    try:
        host = make_url(database_url).host or ""
    except Exception:  # noqa: BLE001 - re-raised without the URL in the message
        raise ValueError("DATABASE_URL could not be parsed") from None
    # Why host-based default: local Postgres usually has no certificate, but a remote
    # host must not fall back to plaintext just because DB_SSL was forgotten.
    return False if host.lower() in LOCAL_HOSTS else "require"
