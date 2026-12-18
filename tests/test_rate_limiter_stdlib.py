"""Stdlib unittest checks for SlidingWindowRateLimiter."""

import unittest

from app.rate_limiter import SlidingWindowRateLimiter


class RateLimiterStdlibTests(unittest.TestCase):
    def test_sliding_window_allows_within_limit_and_blocks_excess(self) -> None:
        clock_now = [100.0]
        limiter = SlidingWindowRateLimiter(
            max_requests=2,
            window_seconds=60,
            clock=lambda: clock_now[0],
        )

        self.assertTrue(limiter.check_and_consume("127.0.0.1").allowed)
        self.assertTrue(limiter.check_and_consume("127.0.0.1").allowed)

        blocked = limiter.check_and_consume("127.0.0.1")
        self.assertFalse(blocked.allowed)
        self.assertGreaterEqual(blocked.retry_after_seconds, 1)

        # Advance clock past the 60s window
        clock_now[0] += 61.0
        self.assertTrue(limiter.check_and_consume("127.0.0.1").allowed)


if __name__ == "__main__":
    unittest.main()
