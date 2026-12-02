"""Auth service configuration (config layer).

Loads settings (database URL, JWT secret/algorithm, token lifetimes) from the
environment / the service's own ``.env`` into a single ``setting`` object.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Setting(BaseSettings):
    """Typed environment settings for the auth service.

    Required keys (no default): ``DATABASE_URL``, ``JWT_SECRET_KEY``,
    ``JWT_ALGORITHM``. The JWT secret must match the one used by the API gateway,
    otherwise the gateway rejects tokens issued here.
    """

    DATABASE_URL: str
    JWT_SECRET_KEY: str
    JWT_ALGORITHM: str
    # Token lifetimes. Plain ints (no trailing commas, which would make them
    # tuples); pydantic parses the env-var strings with int().
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7
    # Attempts per 60 s window for brute-force protection (0 = off). Checked before any
    # bcrypt or DB work (api/endpoints.py). The per-IP limits are OFF by default: login and
    # signup reach the gateway from the Next.js server, so every user shares that server's
    # IP and a per-IP limit would throttle the whole site. Enable them only once the real
    # browser IP is forwarded in a trusted way.
    LOGIN_RATE_PER_EMAIL: int = 10
    LOGIN_RATE_PER_IP: int = 0
    REGISTER_RATE_PER_IP: int = 0

    # Reads auth_service/.env (src/core/config.py -> parents[2] is the service root);
    # unknown keys are ignored.
    model_config = SettingsConfigDict(
        env_file=str(Path(__file__).resolve().parents[2] / ".env"),
        env_file_encoding="utf-8",
        extra="ignore"
    )
    
# Module-level singleton, built at import time (fails fast if a required key is missing).
setting  = Setting()