"""In-process sliding-window rate limiter (shared utility, used by several services).

Each key (user id, client IP, room id, socket, ...) keeps a deque of hit timestamps
from the last ``window_seconds``. A hit is allowed while fewer than ``limit`` hits are
inside the window; denied hits are *not* recorded, so a blocked caller is not locked
out for longer by its own retries.

Scope and limits:
- Per process: every worker keeps its own counters. With several uvicorn workers or
  containers the effective limit is ``limit * workers``. A Redis-backed limiter is
  needed for a global limit.
- Single-threaded by design: it is meant for asyncio code running on one event loop, so
  no lock is taken. Do not share one instance across threads.
- Memory is bounded by ``max_keys``. When that many keys are tracked, the whole table
  is cleared (same simple reset as ``document_service.room_access``). This fails open
  for keys that were being tracked at that moment, which is an accepted trade-off.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Callable, Deque, Dict, Optional


class SlidingWindowLimiter:
    """Allow at most ``limit`` hits per key in any ``window_seconds`` span."""

    def __init__(
        self,
        limit: int,
        window_seconds: float,
        *,
        max_keys: int = 50_000,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        """Create a limiter.

        Args:
            limit: Maximum hits per key inside the window. ``0`` disables the limiter
                (every hit is allowed and nothing is tracked), so a limit can be turned off
                from config.
            window_seconds: Window length in seconds (must be > 0).
            max_keys: Hard cap on the number of tracked keys before a full reset.
            clock: Monotonic time source; injectable so tests need no monkeypatching.
                Defaults to ``time.monotonic`` (wall-clock jumps must not change limits).

        Raises:
            ValueError: If ``limit`` is negative or ``window_seconds`` is not positive.
        """
        if limit < 0:
            raise ValueError("limit must be >= 0")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        self._limit = int(limit)
        self._window = float(window_seconds)
        self._max_keys = max(1, int(max_keys))
        self._clock = clock or time.monotonic
        # key -> timestamps (monotonic seconds) of hits that were allowed, oldest first.
        self._hits: Dict[str, Deque[float]] = {}

    def _prune(self, key: str, now: float) -> Optional[Deque[float]]:
        """Drop hits older than the window; forget the key when nothing is left.

        Returns:
            The key's live deque, or None when the key is not tracked any more.
        """
        hits = self._hits.get(key)
        if hits is None:
            return None
        cutoff = now - self._window
        # Hits are appended in time order, so the oldest are always at the left.
        while hits and hits[0] <= cutoff:
            hits.popleft()
        if not hits:
            del self._hits[key]
            return None
        return hits

    def allow(self, key: str) -> bool:
        """Record a hit for ``key`` if it is within the limit.

        Args:
            key: Caller identity. Keys are independent of each other.

        Returns:
            True if the hit was allowed (and recorded); False if the key is over the limit
            (nothing is recorded in that case).
        """
        if self._limit == 0:
            return True  # disabled
        now = self._clock()
        hits = self._prune(key, now)
        if hits is not None and len(hits) >= self._limit:
            return False
        if key not in self._hits:
            # Cap check happens only when a new key would be added, so existing keys
            # keep their history until the table is reset.
            if len(self._hits) >= self._max_keys:
                self._hits.clear()
            self._hits[key] = deque()
        self._hits[key].append(now)
        return True

    def retry_after(self, key: str) -> float:
        """Return seconds until ``key`` may hit again (0.0 if it may hit now).

        Used for the ``Retry-After`` header of a 429 response. Does not record a hit.
        """
        now = self._clock()
        hits = self._prune(key, now)
        if hits is None or len(hits) < self._limit:
            return 0.0
        # The limit is hit again once the oldest hit in the window leaves it.
        return max(0.0, hits[0] + self._window - now)

    def reset(self) -> None:
        """Forget every key (used by tests and by services that need a clean slate)."""
        self._hits.clear()
