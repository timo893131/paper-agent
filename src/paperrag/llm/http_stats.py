"""Count the HTTP attempts behind one LLM call.

The provider SDKs retry 429s and 5xx on their own, so a slow call can be a fast model behind
minutes of rate-limit waits. Every provider's HTTP client gets these event hooks; a provider
wraps each SDK call in `track()` and attaches the result to its response. Hooks run on the
thread that sends the request, and an SDK call (with all its retries) runs on one thread, so a
thread-local is enough and concurrent requests on other threads are not mixed in.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

_local = threading.local()


@dataclass
class CallStats:
    attempts: int = 0  # HTTP requests sent (1 = no retry)
    rate_limited: int = 0  # responses with status 429
    server_errors: int = 0  # responses with status >= 500
    _sent_at: list[float] = field(default_factory=list)

    @property
    def retry_wait_ms(self) -> float:
        """Time between the first and the last attempt: rate-limit waits plus failed tries."""
        if len(self._sent_at) < 2:
            return 0.0
        return round((self._sent_at[-1] - self._sent_at[0]) * 1000, 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempts": self.attempts,
            "rate_limited": self.rate_limited,
            "server_errors": self.server_errors,
            "retry_wait_ms": self.retry_wait_ms,
        }


def _on_request(_request) -> None:
    stats: CallStats | None = getattr(_local, "stats", None)
    if stats is not None:
        stats.attempts += 1
        stats._sent_at.append(time.perf_counter())


def _on_response(response) -> None:
    stats: CallStats | None = getattr(_local, "stats", None)
    if stats is not None:
        if response.status_code == 429:
            stats.rate_limited += 1
        elif response.status_code >= 500:
            stats.server_errors += 1


def event_hooks() -> dict[str, list]:
    return {"request": [_on_request], "response": [_on_response]}


@contextmanager
def track() -> Iterator[CallStats]:
    """Collect the attempts of the SDK call made inside the block (on this thread)."""
    previous = getattr(_local, "stats", None)
    stats = _local.stats = CallStats()
    try:
        yield stats
    finally:
        _local.stats = previous
