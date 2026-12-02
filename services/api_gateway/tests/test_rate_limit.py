"""Tests for ``shared.rate_limit.SlidingWindowLimiter``.

Run from ``services/api_gateway``: ``.venv\\Scripts\\python.exe -m pytest tests``.
Uses an injected fake clock, so no real waiting and no monkeypatching of ``time``.
"""

import pytest
from shared.rate_limit import SlidingWindowLimiter


class FakeClock:
    """Manually advanced monotonic clock."""

    def __init__(self) -> None:
        """Start at t=0."""
        self.now = 0.0

    def __call__(self) -> float:
        """Return the current fake time."""
        return self.now


@pytest.fixture
def clock():
    """Fresh fake clock per test."""
    return FakeClock()


def test_allows_up_to_limit_then_blocks(clock):
    """Hits up to the limit pass; the next one in the window is refused."""
    limiter = SlidingWindowLimiter(3, 60, clock=clock)
    assert [limiter.allow("u1") for _ in range(3)] == [True, True, True]
    assert limiter.allow("u1") is False


def test_denied_hits_are_not_recorded(clock):
    """Refused calls do not extend the block: recovery is timed from the allowed hits."""
    limiter = SlidingWindowLimiter(1, 10, clock=clock)
    assert limiter.allow("u1") is True
    clock.now = 5
    assert limiter.allow("u1") is False
    clock.now = 10  # the only allowed hit (t=0) has left the window
    assert limiter.allow("u1") is True


def test_recovers_after_window(clock):
    """Once the oldest hit leaves the window, the key may hit again."""
    limiter = SlidingWindowLimiter(2, 60, clock=clock)
    assert limiter.allow("u1")
    clock.now = 30
    assert limiter.allow("u1")
    assert limiter.allow("u1") is False
    clock.now = 60  # first hit (t=0) expires
    assert limiter.allow("u1") is True
    assert limiter.allow("u1") is False


def test_keys_are_independent(clock):
    """Exhausting one key does not affect another."""
    limiter = SlidingWindowLimiter(1, 60, clock=clock)
    assert limiter.allow("alice")
    assert limiter.allow("alice") is False
    assert limiter.allow("bob") is True


def test_retry_after_reports_wait_time(clock):
    """retry_after is 0 while allowed and the remaining window time once blocked."""
    limiter = SlidingWindowLimiter(1, 60, clock=clock)
    assert limiter.retry_after("u1") == 0.0
    limiter.allow("u1")
    clock.now = 20
    assert limiter.retry_after("u1") == pytest.approx(40.0)
    # retry_after does not record a hit.
    assert limiter.allow("u1") is False


def test_key_cap_resets_table(clock):
    """Reaching ``max_keys`` clears the table (bounded memory, same as room_access)."""
    limiter = SlidingWindowLimiter(1, 60, max_keys=2, clock=clock)
    assert limiter.allow("a")
    assert limiter.allow("b")
    assert limiter.allow("a") is False
    # Adding a third key resets the table, so "a" is allowed again.
    assert limiter.allow("c")
    assert limiter.allow("a") is True


@pytest.mark.parametrize("limit,window", [(-1, 60), (1, 0)])
def test_invalid_config_is_rejected(limit, window):
    """A negative limit or a non-positive window raises ValueError."""
    with pytest.raises(ValueError):
        SlidingWindowLimiter(limit, window)


def test_limit_zero_disables_the_limiter():
    """limit=0 means "off": every hit is allowed and nothing is tracked."""
    limiter = SlidingWindowLimiter(0, 60)
    assert all(limiter.allow("k") for _ in range(100))
    assert limiter.retry_after("k") == 0.0
