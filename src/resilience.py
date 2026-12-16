"""Resilience utilities: exponential backoff with jitter and Circuit Breaker."""

from __future__ import annotations

import random
import time
from enum import Enum
from typing import Callable, Optional, Tuple, Type, TypeVar

T = TypeVar("T")


class CircuitState(str, Enum):
    """Circuit breaker states."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreakerOpenError(RuntimeError):
    """Raised when a call is attempted while the circuit breaker is OPEN."""


class CircuitBreaker:
    """Circuit Breaker with Closed, Open, and Half-Open states."""

    def __init__(
        self,
        failure_threshold: int = 3,
        recovery_timeout: float = 60.0,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if recovery_timeout < 0:
            raise ValueError("recovery_timeout must be >= 0")

        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self._clock = clock
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.last_failure_time: Optional[float] = None

    def allow_request(self) -> bool:
        """Return True if a request is permitted under the current circuit state."""
        if self.state == CircuitState.CLOSED:
            return True
        if self.state == CircuitState.OPEN:
            assert self.last_failure_time is not None
            if (self._clock() - self.last_failure_time) >= self.recovery_timeout:
                self.state = CircuitState.HALF_OPEN
                return True
            return False
        # HALF_OPEN allows a probe request through
        return True

    def record_success(self) -> None:
        """Reset failure count and close the circuit."""
        self.failure_count = 0
        self.last_failure_time = None
        self.state = CircuitState.CLOSED

    def record_failure(self) -> None:
        """Record a failure and transition to OPEN when threshold is reached."""
        self.failure_count += 1
        self.last_failure_time = self._clock()
        if self.state == CircuitState.HALF_OPEN or self.failure_count >= self.failure_threshold:
            self.state = CircuitState.OPEN


def compute_backoff_delay(
    attempt: int,
    *,
    base_delay: float = 0.5,
    max_delay: float = 30.0,
    rng: Callable[[float, float], float] = random.uniform,
) -> float:
    """Calculate full-jitter exponential backoff delay for zero-based attempt index."""
    ceiling = min(max_delay, base_delay * (2**attempt))
    return rng(0.0, ceiling)


def exponential_backoff_with_jitter(
    func: Callable[[], T],
    *,
    max_retries: int = 3,
    base_delay: float = 0.5,
    max_delay: float = 30.0,
    retryable_exceptions: Tuple[Type[BaseException], ...] = (Exception,),
    circuit_breaker: Optional[CircuitBreaker] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    rng: Callable[[float, float], float] = random.uniform,
) -> T:
    """Execute `func` with exponential backoff + full jitter and CircuitBreaker protection.

    If a retryable exception exposes a numeric `retry_after` attribute (e.g., HTTP 429),
    the wait honors `retry_after` plus a small jitter component.
    """
    if circuit_breaker is not None and not circuit_breaker.allow_request():
        raise CircuitBreakerOpenError("Circuit breaker is OPEN; request blocked.")

    last_exc: Optional[BaseException] = None
    for attempt in range(max_retries + 1):
        try:
            result = func()
            if circuit_breaker is not None:
                circuit_breaker.record_success()
            return result
        except retryable_exceptions as exc:
            last_exc = exc
            if circuit_breaker is not None:
                circuit_breaker.record_failure()
                if circuit_breaker.state == CircuitState.OPEN:
                    break
            if attempt >= max_retries:
                break
            retry_after = getattr(exc, "retry_after", None)
            if isinstance(retry_after, (int, float)) and retry_after >= 0:
                delay = float(retry_after) + rng(0.0, min(0.5, base_delay))
            else:
                delay = compute_backoff_delay(
                    attempt,
                    base_delay=base_delay,
                    max_delay=max_delay,
                    rng=rng,
                )
            sleep_fn(delay)

    assert last_exc is not None
    raise last_exc


# Backwards-compatible alias
retry_with_backoff = exponential_backoff_with_jitter
