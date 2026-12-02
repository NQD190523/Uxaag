"""Tests for the DB TLS rule in ``libs/shared/shared/db_ssl.py``.

Pure function tests: no database connection and no engine is created. The helper is in
the shared lib, so auth-service's venv (which installs ``shared`` in develop mode) can
import it directly.
"""

import pytest

from shared.db_ssl import resolve_db_ssl

SUPABASE_URL = "postgresql+asyncpg://user:pw@aws-0-eu.pooler.supabase.com:6543/postgres"
LOCAL_URL = "postgresql+asyncpg://user:pw@localhost:5432/postgres"


@pytest.mark.parametrize(
    "value, expected",
    [
        ("disable", False),
        ("prefer", "prefer"),
        ("require", "require"),
        ("verify-full", "verify-full"),
        ("  REQUIRE  ", "require"),  # whitespace and case are normalised
    ],
)
def test_explicit_db_ssl_values(value, expected):
    """Each DB_SSL value maps to the asyncpg argument, whatever the host is."""
    assert resolve_db_ssl(SUPABASE_URL, value) == expected
    assert resolve_db_ssl(LOCAL_URL, value) == expected


@pytest.mark.parametrize("value", ["on", "true", "verify-ca", "requir"])
def test_unknown_db_ssl_value_is_refused(value):
    """A typo must fail loudly, not silently turn TLS off."""
    with pytest.raises(ValueError, match="DB_SSL must be one of"):
        resolve_db_ssl(SUPABASE_URL, value)


@pytest.mark.parametrize("unset", [None, ""])
def test_unset_remote_host_requires_tls(unset):
    """Without DB_SSL, a remote host (Supabase) gets TLS."""
    assert resolve_db_ssl(SUPABASE_URL, unset) == "require"


@pytest.mark.parametrize(
    "url",
    [
        "postgresql+asyncpg://u:p@localhost:5432/db",
        "postgresql+asyncpg://u:p@127.0.0.1:5432/db",
        "postgresql+asyncpg://u:p@[::1]:5432/db",
    ],
)
def test_unset_local_host_has_no_tls(url):
    """Local Postgres (no certificate) keeps working without configuration."""
    assert resolve_db_ssl(url, None) is False


def test_unparseable_url_error_hides_the_url():
    """The error must not echo the URL, which can contain the password."""
    # A non-numeric port makes SQLAlchemy raise with a message; the URL must not leak in ours.
    secret_url = "postgresql+asyncpg://user:TOPSECRET@host:notaport/db"
    with pytest.raises(ValueError) as info:
        resolve_db_ssl(secret_url, None)
    assert "TOPSECRET" not in str(info.value)
    assert info.value.__cause__ is None  # raised with "from None": no chained traceback
