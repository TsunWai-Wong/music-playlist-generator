"""Bounded retry and provider fallback for structured model calls."""

import logging
import random
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .base import ResponseT, StructuredProvider, StructuredResponse
from .errors import AllProvidersFailed, ErrorClass, Failure, classify_error


@dataclass(frozen=True)
class ProviderChoice:
    """One provider/model option in fallback order."""

    name: str
    provider: StructuredProvider
    model: str | None = None
    max_attempts: int = 2

    def __post_init__(self) -> None:
        """Reject unusable provider names and attempt limits."""
        if not self.name.strip():
            raise ValueError("ProviderChoice.name must not be blank")
        if self.max_attempts < 1:
            raise ValueError("ProviderChoice.max_attempts must be at least 1")

    @property
    def selected_model(self) -> str:
        """Return the explicitly selected model or the provider default."""
        return self.model or self.provider.default_model


class ModelGateway:
    """Ask providers in order, with bounded retries for transient failures."""

    choices: tuple[ProviderChoice, ...]
    backoff_seconds: float
    _sleep: Callable[[float], None]
    _jitter: Callable[[float, float], float]

    def __init__(
        self,
        choices: Sequence[ProviderChoice],
        *,
        backoff_seconds: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[float, float], float] = random.uniform,
    ) -> None:
        """Configure ordered choices and injectable retry timing functions."""
        if not choices:
            raise ValueError("ModelGateway requires at least one provider choice")
        if backoff_seconds < 0:
            raise ValueError("backoff_seconds must not be negative")

        self.choices = tuple(choices)
        self.backoff_seconds = backoff_seconds
        self._sleep = sleep
        self._jitter = jitter

    def generate(
        self,
        prompt: str,
        response_model: type[ResponseT],
        *,
        system: str | None = None,
    ) -> StructuredResponse[ResponseT]:
        """Return the first valid response or raise after bounded failure."""

        failures: list[Failure] = []
        for choice in self.choices:
            for attempt in range(1, choice.max_attempts + 1):
                try:
                    return choice.provider.generate(
                        prompt,
                        response_model,
                        system=system,
                        model=choice.model,
                    )
                except Exception as caught:
                    failures.append(
                        Failure(
                            provider=choice.name,
                            model=choice.selected_model,
                            attempt=attempt,
                            error=caught,
                        )
                    )
                    error_class = classify_error(caught)

                    if error_class is ErrorClass.PERMANENT:
                        raise
                    if error_class is ErrorClass.UNAVAILABLE:
                        logging.getLogger(__name__).warning(
                            "%s/%s is unavailable (%s); trying fallback",
                            choice.name,
                            choice.selected_model,
                            type(caught).__name__,
                        )
                        break
                    if attempt == choice.max_attempts:
                        logging.getLogger(__name__).warning(
                            "%s/%s exhausted %d attempts; trying fallback",
                            choice.name,
                            choice.selected_model,
                            choice.max_attempts,
                        )
                        break

                    delay = self._retry_delay(attempt)
                    logging.getLogger(__name__).warning(
                            "%s/%s failed (%s), attempt %d/%d; retrying in %.2fs",
                            choice.name,
                            choice.selected_model,
                            type(caught).__name__,
                        attempt,
                        choice.max_attempts,
                        delay,
                    )
                    self._sleep(delay)

        all_failed = AllProvidersFailed(failures)
        if failures:
            raise all_failed from failures[-1].error
        raise all_failed

    def _retry_delay(self, attempt: int) -> float:
        """Calculate exponential equal-jitter delay for one retry number."""
        multiplier = float(2 ** (attempt - 1))
        ceiling = self.backoff_seconds * multiplier
        return ceiling / 2 + self._jitter(0.0, ceiling / 2)
