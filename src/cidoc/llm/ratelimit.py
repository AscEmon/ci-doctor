"""Client-side requests-per-minute limit and backoff on transient errors (429, 5xx).

Every retry prints one line (to stderr): the attempt that failed, its status, the wait,
and whether a rate limit looks per-minute or per-day from the error text.
"""

import re
import sys
import time
from collections import deque
from collections.abc import Callable

from tenacity import (
    RetryCallState,
    Retrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from cidoc.llm.base import RateLimitedError, TransientError

WINDOW_S = 60.0
MAX_ATTEMPTS = 5
_exponential = wait_exponential(multiplier=1, min=1, max=60)

PER_DAY = "per-day"
PER_MINUTE = "per-minute"
DAILY_QUOTA_MESSAGE = "daily quota reached; rerun later, finished items are cached"
_PER_DAY = re.compile(r"per[ _-]?day|daily|\bRPD\b", re.I)
_PER_MINUTE = re.compile(r"per[ _-]?minute|\bRPM\b|\bTPM\b", re.I)


def limit_window(text: str) -> str | None:
    """PER_DAY or PER_MINUTE as the error text suggests (per-day wins), else None."""
    if _PER_DAY.search(text):
        return PER_DAY
    if _PER_MINUTE.search(text):
        return PER_MINUTE
    return None


def retry_line(attempt: int, max_attempts: int, exc: BaseException | None, wait: float) -> str:
    """One line about a retry, e.g. "attempt 1/5 failed: 429, waiting 12s; looks per-minute"."""
    status = getattr(exc, "status", None) or type(exc).__name__
    line = f"attempt {attempt}/{max_attempts} failed: {status}, waiting {wait:.0f}s"
    if isinstance(exc, RateLimitedError):
        window = limit_window(str(exc))
        line += f"; limit looks {window}" if window else "; limit window unknown"
    return line


def print_to_stderr(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


class RateLimiter:
    """At most `rpm` requests in any 60-second window."""

    def __init__(
        self,
        rpm: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if rpm < 1:
            raise ValueError("rpm must be at least 1")
        self.rpm = rpm
        self._clock = clock
        self._sleep = sleep
        self._sent: deque[float] = deque()

    def acquire(self) -> None:
        """Block until one more request fits in the window, then record it."""
        while True:
            now = self._clock()
            while self._sent and now - self._sent[0] >= WINDOW_S:
                self._sent.popleft()
            if len(self._sent) < self.rpm:
                self._sent.append(now)
                return
            self._sleep(self._sent[0] + WINDOW_S - now)


def backoff_wait(state: RetryCallState) -> float:
    """Exponential backoff, but never shorter than the delay the API asked for."""
    wait = _exponential(state)
    exc = state.outcome.exception() if state.outcome else None
    if isinstance(exc, TransientError) and exc.retry_after:
        wait = max(wait, exc.retry_after)
    return wait


def call_with_backoff[T](
    fn: Callable[[], T],
    limiter: RateLimiter,
    sleep: Callable[[float], None] = time.sleep,
    max_attempts: int = MAX_ATTEMPTS,
    notify: Callable[[str], None] = print_to_stderr,
) -> tuple[T, int]:
    """Call `fn` within the rate limit, retrying TransientError. Returns (result, attempts).

    Other errors propagate at once; after `max_attempts` the last TransientError does.
    Before each wait, `notify` gets one retry_line.
    """
    attempts = 0

    def attempt() -> T:
        nonlocal attempts
        attempts += 1
        limiter.acquire()
        return fn()

    retrying = Retrying(
        stop=stop_after_attempt(max_attempts),
        retry=retry_if_exception_type(TransientError),
        wait=backoff_wait,
        sleep=sleep,
        reraise=True,
        before_sleep=lambda state: notify(
            retry_line(
                state.attempt_number,
                max_attempts,
                state.outcome.exception() if state.outcome else None,
                state.next_action.sleep if state.next_action else 0.0,
            )
        ),
    )
    return retrying(attempt), attempts
