"""Security helpers for the auth service (utility layer).

Password hashing (SHA-256 pre-hash + bcrypt), JWT access-token creation/verification
and opaque refresh-token generation. Used by ``AuthService`` and the auth router.
"""

import asyncio
import os
import secrets
from datetime import datetime, timedelta
import hashlib
from typing import Any, Dict, Optional
import bcrypt
import jwt
from jwt import InvalidTokenError

from shared.logger import get_logger

logger = get_logger("auth-service")


def _env_int(name: str, default: int) -> int:
    """Return a positive int from the environment, or ``default`` if unset/invalid."""
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        return default
    return value if value > 0 else default


# bcrypt is CPU-heavy (about 0.2-0.3 s per call at the default cost). Running it in a worker
# thread keeps the event loop free; this semaphore caps how many run at once so a burst of
# logins cannot starve the thread pool. Created at import (read once per process).
_BCRYPT_SEMAPHORE = asyncio.Semaphore(_env_int("BCRYPT_MAX_CONCURRENT", 4))


def _sha256_digest(password: str) -> bytes:
    """Return the 32-byte SHA-256 digest of a password (bcrypt's 72-byte input limit guard)."""
    return hashlib.sha256(password.encode("utf-8")).digest()


async def hash_password_async(password: str) -> str:
    """Hash a password with bcrypt in a worker thread (same scheme as ``SecurityUtil.hash_password``).

    Args:
        password: Plain-text password.

    Returns:
        The bcrypt hash as a UTF-8 string.
    """
    async with _BCRYPT_SEMAPHORE:
        return await asyncio.to_thread(SecurityUtil.hash_password, password)


async def verify_password_async(plain_password: str, hashed_password: str) -> bool:
    """Check a password against a stored hash in a worker thread (same scheme as ``verify_password``).

    Errors (malformed hash, etc.) are treated as a mismatch, as in the sync version.

    Args:
        plain_password: Password supplied by the user.
        hashed_password: Stored bcrypt hash.

    Returns:
        True on match, False otherwise.
    """

    def _check() -> bool:
        """Run the bcrypt comparison; any failure means no match."""
        try:
            return bcrypt.checkpw(_sha256_digest(plain_password), hashed_password.encode("utf-8"))
        except Exception:
            return False

    async with _BCRYPT_SEMAPHORE:
        return await asyncio.to_thread(_check)


class SecurityUtil:
    """Utility class for security-related functions like password hashing and token management."""
    
    def __init__(self, jwt_secret_key: str, jwt_algorithm: str = "HS256",
                 access_token_expire_minutes: int = 30,
                 refresh_token_expire_days: int = 7):
        """Store signing configuration.

        Args:
            jwt_secret_key: HMAC secret for signing JWTs. SECURITY: must equal the
                gateway's ``JWT_SECRET_KEY`` and must never be logged.
            jwt_algorithm: JWT signing algorithm (the gateway must accept the same one).
            access_token_expire_minutes: Access-token lifetime in minutes.
            refresh_token_expire_days: Refresh-token lifetime in days (used for DB expiry).
        """
        self.jwt_secret_key = jwt_secret_key
        self.jwt_algorithm = jwt_algorithm
        self.access_token_expire_minutes = access_token_expire_minutes
        self.refresh_token_expire_days = refresh_token_expire_days
        
    @staticmethod
    def hash_password(password: str) -> str:
        """Hash a password for storage.

        SECURITY: the password is first reduced to a fixed 32-byte SHA-256 digest so
        bcrypt's 72-byte input limit cannot silently truncate long passwords, then
        hashed with bcrypt and a fresh random salt.

        Args:
            password: Plain-text password.

        Returns:
            The bcrypt hash as a UTF-8 string (safe to store in ``hashed_password``).
        """
        sha256_hash = hashlib.sha256(password.encode("utf-8")).digest()
        hashed = bcrypt.hashpw(sha256_hash, bcrypt.gensalt())
        return hashed.decode('utf-8')

    def verify_password(self, plain_password: str, hashed_password: str) -> bool:
        """Check a plain password against a stored hash (same SHA-256 + bcrypt scheme).

        Args:
            plain_password: Password supplied by the user.
            hashed_password: Stored bcrypt hash.

        Returns:
            True on match; False on mismatch or any error (errors are logged).
        """
        try:
            sha256_hash = hashlib.sha256(plain_password.encode("utf-8")).digest()
            return bcrypt.checkpw(sha256_hash, hashed_password.encode('utf-8'))
        except Exception as e:
            logger.exception("Password verification failed")
            return False
        
    def _create_access_token(self, data: Dict[str, Any]) -> str:
        """Create a signed JWT access token.

        SECURITY: this token is what the gateway verifies on every protected request.
        The ``type: access`` claim is added here and the gateway rejects any token
        whose ``type`` is not ``"access"`` (so refresh tokens cannot call APIs).

        Args:
            data: Claims to embed (``user_id``, ``email``, ``sub``).

        Returns:
            Encoded JWT whose ``exp`` is now + ``access_token_expire_minutes`` (UTC).
        """
        to_encode = data.copy()
        expire = datetime.utcnow() + timedelta(minutes=self.access_token_expire_minutes)
        to_encode.update({"exp": expire, "type": "access"})
        return jwt.encode(to_encode, self.jwt_secret_key, algorithm=self.jwt_algorithm)
        
    def _create_refresh_token(self, data: Dict[str, Any]) -> str:
        """Create a JWT refresh token (legacy, unused by AuthService).

        Prefer ``generate_random_refresh_token`` which is stored in the DB and revocable.
        """
        to_encode = data.copy()
        expire = datetime.utcnow() + timedelta(days=self.refresh_token_expire_days)
        to_encode.update({"exp": expire, "type": "refresh"})
        return jwt.encode(to_encode, self.jwt_secret_key, algorithm=self.jwt_algorithm)

    @staticmethod
    def generate_random_refresh_token() -> str:
        """Generate a cryptographically random opaque refresh token.

        SECURITY: uses ``secrets`` (CSPRNG), 48 random bytes (~64 URL-safe chars). The
        value is stored in the DB and sent to the client as an HttpOnly cookie.
        """
        return secrets.token_urlsafe(48)

    @staticmethod
    def hash_refresh_token(token: str) -> str:
        """Return the value stored in the DB for a refresh token: ``"sha256:" + hex``.

        SECURITY: only this digest is stored, so a DB leak does not expose usable
        refresh tokens. A plain SHA-256 (no salt, no bcrypt) is enough here because the
        input is 48 random bytes, not a guessable password, and it keeps the lookup an
        indexed equality match.
        Why the prefix: rows written before hashing hold the raw token; the prefix makes
        hashed and legacy rows impossible to confuse.
        """
        return "sha256:" + hashlib.sha256(token.encode("utf-8")).hexdigest()

    def _verify_token(self, token: str) -> Optional[Dict[str, Any]]:
        """Verify a JWT's signature and expiry.

        SECURITY: only the configured algorithm is accepted (``algorithms=[...]``), which
        prevents algorithm-confusion attacks.

        Args:
            token: Encoded JWT from the ``Authorization: Bearer`` header.

        Returns:
            The decoded claims, or None if the token is invalid or expired.
        """
        try:
            payload = jwt.decode(token, self.jwt_secret_key, algorithms=[self.jwt_algorithm])
            return payload
        except InvalidTokenError:
            return None