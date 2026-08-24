"""Unit tests for core/resilience.py — retry with backoff + circuit breaker.

No real network calls: failures are simulated with fake functions that raise
on the first N invocations, mirroring transient errors from Groq/OpenAI/Qdrant.
"""

from __future__ import annotations

import pytest

from rag_condominios.core.resilience import (
    CircuitBreaker,
    CircuitOpenError,
    RetryConfig,
    with_retry,
)


class _TransientError(Exception):
    """Stand-in for RateLimitError/APITimeoutError/APIConnectionError."""


class _PermanentError(Exception):
    """Stand-in for AuthenticationError/BadRequestError — never retried."""


def _make_flaky(fail_times: int, exc: type[Exception] = _TransientError):
    """Return a callable that raises `exc` on its first `fail_times` calls,
    then returns the call count on every subsequent call."""
    calls = {"n": 0}

    def _fn() -> int:
        calls["n"] += 1
        if calls["n"] <= fail_times:
            raise exc("transient failure")
        return calls["n"]

    return _fn, calls


class TestRetryConfig:
    def test_succeeds_after_transient_failures_below_max_attempts(self) -> None:
        fn, calls = _make_flaky(fail_times=2)
        config = RetryConfig(max_attempts=5, base_delay=0, retryable_exceptions=(_TransientError,))

        result = with_retry(fn, config=config)

        assert result == 3
        assert calls["n"] == 3

    def test_raises_after_exhausting_max_attempts(self) -> None:
        fn, calls = _make_flaky(fail_times=10)
        config = RetryConfig(max_attempts=3, base_delay=0, retryable_exceptions=(_TransientError,))

        with pytest.raises(_TransientError):
            with_retry(fn, config=config)

        assert calls["n"] == 3

    def test_does_not_retry_non_retryable_exceptions(self) -> None:
        fn, calls = _make_flaky(fail_times=10, exc=_PermanentError)
        config = RetryConfig(max_attempts=5, base_delay=0, retryable_exceptions=(_TransientError,))

        with pytest.raises(_PermanentError):
            with_retry(fn, config=config)

        assert calls["n"] == 1

    def test_backoff_delay_grows_exponentially(self) -> None:
        delays: list[float] = []
        config = RetryConfig(
            max_attempts=4,
            base_delay=1.0,
            max_delay=10.0,
            jitter=0.0,
            retryable_exceptions=(_TransientError,),
        )
        fn, _ = _make_flaky(fail_times=3)

        with_retry(fn, config=config, sleep=delays.append)

        assert delays == [1.0, 2.0, 4.0]

    def test_backoff_delay_capped_at_max_delay(self) -> None:
        delays: list[float] = []
        config = RetryConfig(
            max_attempts=5,
            base_delay=10.0,
            max_delay=15.0,
            jitter=0.0,
            retryable_exceptions=(_TransientError,),
        )
        fn, _ = _make_flaky(fail_times=4)

        with_retry(fn, config=config, sleep=delays.append)

        assert delays == [10.0, 15.0, 15.0, 15.0]


class TestCircuitBreaker:
    def test_starts_closed_and_allows_calls(self) -> None:
        breaker = CircuitBreaker(failure_threshold=3, recovery_timeout=60)
        assert breaker.call(lambda: 42) == 42

    def test_opens_after_reaching_failure_threshold(self) -> None:
        breaker = CircuitBreaker(failure_threshold=3, recovery_timeout=60)

        def _boom() -> None:
            raise _TransientError("down")

        for _ in range(3):
            with pytest.raises(_TransientError):
                breaker.call(_boom)

        assert breaker.state == "open"

    def test_fails_fast_without_calling_fn_when_open(self) -> None:
        breaker = CircuitBreaker(failure_threshold=1, recovery_timeout=60)
        calls = {"n": 0}

        def _boom() -> None:
            calls["n"] += 1
            raise _TransientError("down")

        with pytest.raises(_TransientError):
            breaker.call(_boom)
        assert breaker.state == "open"

        with pytest.raises(CircuitOpenError):
            breaker.call(_boom)

        assert calls["n"] == 1  # second call never reached _boom

    def test_half_opens_after_recovery_timeout_and_closes_on_success(self) -> None:
        fake_time = {"now": 0.0}
        breaker = CircuitBreaker(
            failure_threshold=1,
            recovery_timeout=30,
            clock=lambda: fake_time["now"],
        )

        with pytest.raises(_TransientError):
            breaker.call(lambda: (_ for _ in ()).throw(_TransientError("down")))
        assert breaker.state == "open"

        fake_time["now"] = 31.0
        assert breaker.state == "half_open"

        result = breaker.call(lambda: "recovered")

        assert result == "recovered"
        assert breaker.state == "closed"

    def test_half_open_failure_reopens_circuit(self) -> None:
        fake_time = {"now": 0.0}
        breaker = CircuitBreaker(
            failure_threshold=1,
            recovery_timeout=30,
            clock=lambda: fake_time["now"],
        )

        with pytest.raises(_TransientError):
            breaker.call(lambda: (_ for _ in ()).throw(_TransientError("down")))

        fake_time["now"] = 31.0
        assert breaker.state == "half_open"

        with pytest.raises(_TransientError):
            breaker.call(lambda: (_ for _ in ()).throw(_TransientError("still down")))

        assert breaker.state == "open"
