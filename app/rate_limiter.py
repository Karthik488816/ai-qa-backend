"""In-memory sliding-window request throttling per client key."""

from collections import deque
from dataclasses import dataclass
from threading import Lock
import time
from typing import Callable


@dataclass(frozen=True)
class RateLimitResult:
    allowed: bool
    retry_after_seconds: int = 0
    remaining: int = 0


class SlidingWindowRateLimiter:
    """Thread-safe sliding window rate limiter for FastAPI endpoints."""

    def __init__(
        self,
        max_requests: int = 15,
        window_seconds: int = 60,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.max_requests = max(1, max_requests)
        self.window_seconds = max(1, window_seconds)
        self._clock = clock or time.monotonic
        self._hits: dict[str, deque[float]] = {}
        self._lock = Lock()

    def check_and_consume(self, client_key: str) -> RateLimitResult:
        now = self._clock()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._hits.setdefault(client_key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                oldest = bucket[0]
                retry_after = max(1, int((oldest + self.window_seconds - now) + 0.999))
                return RateLimitResult(
                    allowed=False,
                    retry_after_seconds=retry_after,
                    remaining=0,
                )

            bucket.append(now)
            remaining = max(0, self.max_requests - len(bucket))
            return RateLimitResult(allowed=True, remaining=remaining)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()
