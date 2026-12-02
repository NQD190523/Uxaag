"""
Refresh token repository for persisting and looking up refresh tokens.

Layer: repository. Async queries on the ``RefreshToken`` table; each write method
commits and rolls back on error.
"""

from datetime import datetime
from typing import Optional

from sqlalchemy import and_, not_, or_, select, update

from shared.logger import get_logger
from core.security import SecurityUtil
from models.user import RefreshToken, User

from repositories.user_repository import AsyncBaseRepository

logger = get_logger("auth-service")


def _matches(token: str):
    """SQL condition matching the row of a RAW refresh token.

    Matches the hashed form (every row written since hashing) or, for legacy rows that
    still hold the raw token, the exact value.
    SECURITY: the exact-value branch skips ``sha256:`` rows. Without that, a stored
    digest read from a DB leak would itself work as a refresh token (it equals its
    own row), which is exactly what hashing is meant to prevent. Callers must
    therefore always pass the raw token, never ``record.token``.
    TODO(security): drop the exact-value branch once legacy rows have expired
    (refresh lifetime is 7 days, so after 2026-12-01).
    """
    return or_(
        RefreshToken.token == SecurityUtil.hash_refresh_token(token),
        and_(
            RefreshToken.token == token,
            not_(RefreshToken.token.startswith("sha256:")),
        ),
    )


class RefreshTokenRepository(AsyncBaseRepository):
    """Repository for refresh token storage and lookup.

    Callers always pass the raw token; hashing happens here so it cannot be forgotten.
    """

    async def create(
        self, user_id: int, token: str, expires_at: datetime, *, commit: bool = True
    ) -> RefreshToken:
        """Persist a refresh token for a user. Only its SHA-256 digest is stored.

        Args:
            user_id: Owner of the token.
            token: Raw random token sent to the client (hashed before insert).
            expires_at: Expiry as a naive UTC datetime.
            commit: If False, only stage the row. The caller then commits (or rolls back)
                the whole unit of work, as refresh rotation does so the insert and the
                consume of the old token land together.

        Returns:
            The created row.

        Raises:
            Exception: Any DB error, after rollback.
        """
        try:
            record = RefreshToken(
                user_id=user_id,
                token=SecurityUtil.hash_refresh_token(token),
                expires_at=expires_at,
                revoked=False,
            )
            self.session.add(record)
            if commit:
                await self.session.commit()
                await self.session.refresh(record)
            logger.debug("Refresh token created user_id=%s committed=%s", user_id, commit)
            return record
        except Exception as e:
            await self.session.rollback()
            logger.debug("Refresh token create failed user_id=%s", user_id)
            raise

    async def lock_user_row(self, user_id: int) -> None:
        """Take a row lock on the user (``SELECT ... FOR UPDATE``) for this transaction.

        Why: refresh rotation and password change both lock this row first, so a
        password change cannot interleave with a refresh and leave a new token alive.
        The lock is released by the commit or rollback that ends the caller's transaction.

        Args:
            user_id: The user whose row is locked. A missing row locks nothing.

        Raises:
            Exception: Any DB error (the caller rolls back).
        """
        await self.session.execute(
            select(User).where(User.user_id == user_id).with_for_update()
        )

    async def consume(self, token: str) -> Optional[int]:
        """Atomically mark a raw refresh token as used, if it is still valid.

        One conditional UPDATE: the row must match, be unrevoked and unexpired. Two
        requests with the same token cannot both win this statement. Does NOT commit;
        the caller commits with the rest of the rotation.

        Args:
            token: Raw refresh token from the cookie.

        Returns:
            The owning user's id if the token was consumed, otherwise None (unknown,
            already used, or expired). The caller tells these apart by re-reading the row.

        Raises:
            Exception: Any DB error (the caller rolls back).
        """
        result = await self.session.execute(
            update(RefreshToken)
            .where(_matches(token))
            .where(RefreshToken.revoked == False)  # noqa: E712 (SQL comparison)
            .where(RefreshToken.expires_at > datetime.utcnow())
            .values(revoked=True, last_used_at=datetime.now())
            .returning(RefreshToken.user_id)
        )
        row = result.first()
        return int(row[0]) if row is not None else None

    async def get_by_token(self, token: str) -> Optional[RefreshToken]:
        """Find the row for a raw refresh token (hashed match, or a legacy plain row).

        Returns:
            The matching row, or None if absent. DB errors are logged and also yield None.
        """
        try:
            # populate_existing: refresh re-reads the row after taking the user lock, and
            # without it SQLAlchemy would return the identity-map copy from before the lock.
            result = await self.session.execute(
                select(RefreshToken)
                .where(_matches(token))
                .execution_options(populate_existing=True)
            )
            return result.scalar_one_or_none()
        except Exception as e:
            logger.debug("Refresh token lookup failed")
            return None

    async def revoke_by_token(self, token: str) -> bool:
        """Mark a refresh token as revoked (used on rotation).

        Returns:
            True if a row was updated.

        Raises:
            Exception: Any DB error, after rollback.
        """
        try:
            result = await self.session.execute(
                update(RefreshToken)
                .where(_matches(token))
                .values(revoked=True)
            )
            await self.session.commit()
            logger.debug("Refresh token revoked")
            return result.rowcount > 0
        except Exception as e:
            await self.session.rollback()
            logger.debug("Refresh token revoke failed")
            raise

    async def revoke_all_for_user(self, user_id: int) -> int:
        """Revoke every still-active refresh token of a user.

        Used after a password change so other sessions cannot keep refreshing.

        Args:
            user_id: Owner whose tokens are revoked.

        Returns:
            Number of rows that were newly revoked.

        Raises:
            Exception: Any DB error, after rollback.
        """
        try:
            # Lock the user row first so a concurrent refresh for this user either finishes
            # before we revoke, or waits and then sees its token already revoked.
            await self.lock_user_row(user_id)
            result = await self.session.execute(
                update(RefreshToken)
                .where(RefreshToken.user_id == user_id)
                .where(RefreshToken.revoked == False)  # noqa: E712 (SQL comparison)
                .values(revoked=True)
            )
            await self.session.commit()
            logger.info("Refresh tokens revoked count=%s user_id=%s", result.rowcount, user_id)
            return result.rowcount
        except Exception as e:
            await self.session.rollback()
            logger.debug("Refresh tokens revoke failed user_id=%s", user_id)
            raise

    async def update_last_used(self, token: str) -> bool:
        """Update last_used_at for a refresh token (audit trail).

        Returns:
            True if a row was updated.

        Raises:
            Exception: Any DB error, after rollback.
        """
        try:
            result = await self.session.execute(
                update(RefreshToken)
                .where(_matches(token))
                .values(last_used_at=datetime.now())
            )
            await self.session.commit()
            return result.rowcount > 0
        except Exception as e:
            await self.session.rollback()
            logger.debug("Refresh token last_used_at update failed")
            raise
