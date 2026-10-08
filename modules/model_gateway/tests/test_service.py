from collections.abc import Sequence
from typing import Any

import pytest
from pydantic import BaseModel

from model_gateway import (
    AllProvidersFailed,
    ModelGateway,
    ProviderChoice,
    StructuredResponse,
)


class Result(BaseModel):
    """Small typed result returned by the fake providers."""

    value: int


class StatusError(RuntimeError):
    """Provider-style exception carrying an HTTP status code."""

    def __init__(self, status_code: int) -> None:
        """Create an error with the supplied HTTP status code."""
        super().__init__(f"provider returned {status_code}")
        self.status_code = status_code


class FakeProvider:
    """Return or raise queued outcomes while recording every call."""

    default_model = "fake-default"

    def __init__(self, outcomes: Sequence[Exception | int]) -> None:
        """Store the ordered outcomes consumed by subsequent calls."""
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        prompt: str,
        response_model: type[BaseModel],
        *,
        system: str | None = None,
        model: str | None = None,
    ) -> StructuredResponse[Any]:
        """Return the next integer result or raise the next exception."""
        self.calls.append(
            {
                "prompt": prompt,
                "response_model": response_model,
                "system": system,
                "model": model,
            }
        )
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return StructuredResponse(
            output=Result(value=outcome),
            model=model or self.default_model,
        )


def test_retries_transient_failure_then_returns_result() -> None:
    """A transient failure should retry the same provider once."""
    provider = FakeProvider([TimeoutError("timed out"), 7])
    waits: list[float] = []
    gateway = ModelGateway(
        [ProviderChoice("primary", provider, max_attempts=2)],
        backoff_seconds=1,
        sleep=waits.append,
        jitter=lambda _start, end: end,
    )

    response = gateway.generate("prompt", Result, system="system")

    assert response.output.value == 7
    assert len(provider.calls) == 2
    assert waits == [1]


def test_unavailable_provider_falls_through_without_retry() -> None:
    """An unavailable primary should immediately use its fallback."""
    primary = FakeProvider([StatusError(429)])
    backup = FakeProvider([9])
    gateway = ModelGateway(
        [
            ProviderChoice("primary", primary, max_attempts=3),
            ProviderChoice("backup", backup, model="backup-model"),
        ],
        sleep=lambda _delay: None,
    )

    response = gateway.generate("prompt", Result)

    assert response.output.value == 9
    assert len(primary.calls) == 1
    assert backup.calls[0]["model"] == "backup-model"


def test_permanent_error_stops_before_fallback() -> None:
    """A permanent request error should stop the provider chain."""
    primary = FakeProvider([ValueError("broken request")])
    backup = FakeProvider([9])
    gateway = ModelGateway(
        [ProviderChoice("primary", primary), ProviderChoice("backup", backup)]
    )

    with pytest.raises(ValueError, match="broken request"):
        gateway.generate("prompt", Result)

    assert backup.calls == []


def test_exhaustion_keeps_structured_failures() -> None:
    """Exhaustion should retain each failed provider attempt for diagnosis."""
    primary = FakeProvider([TimeoutError("one"), TimeoutError("two")])
    gateway = ModelGateway(
        [ProviderChoice("primary", primary, max_attempts=2)],
        backoff_seconds=0,
        sleep=lambda _delay: None,
    )

    with pytest.raises(AllProvidersFailed) as caught:
        gateway.generate("prompt", Result)

    assert [failure.attempt for failure in caught.value.failures] == [1, 2]
    assert all(failure.provider == "primary" for failure in caught.value.failures)


def test_rejects_invalid_gateway_configuration() -> None:
    """The gateway should reject empty choices and invalid attempt counts."""
    with pytest.raises(ValueError, match="at least one"):
        ModelGateway([])

    provider = FakeProvider([1])
    with pytest.raises(ValueError, match="max_attempts"):
        ProviderChoice("primary", provider, max_attempts=0)
