"""Retry with backoff + circuit breaker for external I/O (OpenAI/Groq/Qdrant).

Single responsibility: generic resilience primitives with no knowledge of
which client they wrap. Callers decide which exceptions are transient.
"""

from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal, TypeVar

_log = logging.getLogger(__name__)

T = TypeVar("T")

CircuitState = Literal["closed", "open", "half_open"]


class CircuitOpenError(Exception):
    """Raised when a call is rejected because the circuit breaker is open."""


@dataclass
class RetryConfig:
    """Backoff parameters for `with_retry`.

    Delay per attempt is `base_delay * 2**attempt`, capped at `max_delay`,
    plus up to `jitter` seconds of random jitter.
    """

    max_attempts: int = 3
    base_delay: float = 0.5
    max_delay: float = 8.0
    jitter: float = 0.0
    retryable_exceptions: tuple[type[Exception], ...] = (Exception,)


def with_retry(
    fn: Callable[[], T],
    config: RetryConfig,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call `fn` with exponential-backoff retry on retryable exceptions.

    Re-raises the last exception once `config.max_attempts` is reached.
    Non-retryable exceptions propagate immediately without retry.
    """
    attempt = 0
    while True:
        attempt += 1
        try:
            return fn()
        except config.retryable_exceptions as exc:
            if attempt >= config.max_attempts:
                _log.error(
                    "retry exhausted after %d attempts: %s", attempt, exc
                )
                raise
            delay = min(config.base_delay * (2 ** (attempt - 1)), config.max_delay)
            if config.jitter:
                delay += random.uniform(0, config.jitter)
            _log.warning(
                "attempt %d/%d failed, retrying in %.2fs: %s",
                attempt, config.max_attempts, delay, exc,
            )
            sleep(delay)


@dataclass
class CircuitBreaker:
    """Fails fast after `failure_threshold` consecutive failures.

    Opens on the threshold, rejects calls with CircuitOpenError while open,
    and probes a single call after `recovery_timeout` seconds (half-open):
    success closes the circuit, failure reopens it.
    """

    failure_threshold: int
    recovery_timeout: float
    clock: Callable[[], float] = field(default=time.monotonic)

    _failures: int = field(default=0, init=False)
    _opened_at: float | None = field(default=None, init=False)
    _state: CircuitState = field(default="closed", init=False)

    @property
    def state(self) -> CircuitState:
        if (
            self._state == "open"
            and self._opened_at is not None
            and self.clock() - self._opened_at >= self.recovery_timeout
        ):
            return "half_open"
        return self._state

    def call(self, fn: Callable[[], T]) -> T:
        current = self.state
        if current == "open":
            raise CircuitOpenError("circuit breaker is open — failing fast")

        try:
            result = fn()
        except Exception:
            self._failures += 1
            if current == "half_open" or self._failures >= self.failure_threshold:
                self._trip()
            raise
        else:
            self._reset()
            return result

    def _trip(self) -> None:
        self._state = "open"
        self._opened_at = self.clock()
        _log.error(
            "circuit breaker opened after %d consecutive failures", self._failures
        )

    def _reset(self) -> None:
        self._failures = 0
        self._opened_at = None
        self._state = "closed"
