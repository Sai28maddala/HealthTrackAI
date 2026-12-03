import pytest

from healthtrack.ratelimit import RateLimiter


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return FakeClock()


def test_allows_up_to_the_limit_then_blocks(clock):
    limiter = RateLimiter(3, 60, clock)
    assert [limiter.allow("a") for _ in range(4)] == [True, True, True, False]


def test_keys_are_limited_independently(clock):
    limiter = RateLimiter(1, 60, clock)
    assert limiter.allow("a") and limiter.allow("b")
    assert not limiter.allow("a")


def test_window_slides_so_old_requests_expire(clock):
    limiter = RateLimiter(2, 60, clock)
    limiter.allow("a")
    clock.now += 30
    limiter.allow("a")
    assert not limiter.allow("a")
    clock.now += 30  # the first request is now exactly one window old
    assert limiter.allow("a")
    assert not limiter.allow("a")


def test_retry_after_counts_down_to_the_oldest_request_expiring(clock):
    limiter = RateLimiter(1, 60, clock)
    assert limiter.retry_after("a") == 0
    limiter.allow("a")
    clock.now += 20.5
    assert limiter.retry_after("a") == 40


def test_blocked_requests_do_not_extend_the_wait(clock):
    limiter = RateLimiter(1, 60, clock)
    limiter.allow("a")
    for _ in range(5):
        clock.now += 10
        limiter.allow("a")
    assert limiter.retry_after("a") == 10


def test_expired_keys_are_forgotten(clock):
    limiter = RateLimiter(5, 60, clock)
    for ip in ("a", "b", "c"):
        limiter.allow(ip)
    clock.now += 61
    limiter.allow("d")
    assert set(limiter._hits) == {"d"}


@pytest.mark.parametrize("max_requests, window", [(0, 60), (1, 0), (-1, 10)])
def test_rejects_invalid_settings(max_requests, window):
    with pytest.raises(ValueError):
        RateLimiter(max_requests, window)
