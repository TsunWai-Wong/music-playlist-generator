"""Provider-independent model failure classification."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any


class ErrorClass(Enum):
    """How the gateway should react to a failed provider call."""

    TRANSIENT = "transient"
    UNAVAILABLE = "unavailable"
    PERMANENT = "permanent"


class StructuredOutputError(ValueError):
    """The provider returned content that did not match the requested model."""


class ProviderUnavailable(RuntimeError):
    """A provider client cannot be constructed or used in this environment."""


@dataclass(frozen=True)
class Failure:
    """One failed attempt retained when every provider is exhausted."""

    provider: str
    model: str
    attempt: int
    error: Exception


class AllProvidersFailed(RuntimeError):
    """Every configured provider choice failed or was unavailable."""

    def __init__(self, failures: Sequence[Failure]) -> None:
        """Store individual failures and build a provider-safe summary."""
        self.failures = tuple(failures)
        summary = ", ".join(
            f"{failure.provider}/{failure.model} attempt {failure.attempt}: "
            f"{type(failure.error).__name__}"
            for failure in self.failures
        )
        super().__init__(f"All model providers failed ({summary})")


_BY_TYPE = (
    ("APIConnectionError", ErrorClass.TRANSIENT),
    ("APITimeoutError", ErrorClass.TRANSIENT),
    ("ConnectionError", ErrorClass.TRANSIENT),
    ("InternalServerError", ErrorClass.TRANSIENT),
    ("JSONDecodeError", ErrorClass.TRANSIENT),
    ("StructuredOutputError", ErrorClass.TRANSIENT),
    ("TimeoutError", ErrorClass.TRANSIENT),
    ("ValidationError", ErrorClass.TRANSIENT),
    ("AuthenticationError", ErrorClass.UNAVAILABLE),
    ("NotFoundError", ErrorClass.UNAVAILABLE),
    ("PermissionDeniedError", ErrorClass.UNAVAILABLE),
    ("ProviderUnavailable", ErrorClass.UNAVAILABLE),
    ("RateLimitError", ErrorClass.UNAVAILABLE),
)

_BY_STATUS = (
    (408, ErrorClass.TRANSIENT),
    (409, ErrorClass.TRANSIENT),
    (500, ErrorClass.TRANSIENT),
    (502, ErrorClass.TRANSIENT),
    (503, ErrorClass.TRANSIENT),
    (504, ErrorClass.TRANSIENT),
    (401, ErrorClass.UNAVAILABLE),
    (403, ErrorClass.UNAVAILABLE),
    (404, ErrorClass.UNAVAILABLE),
    (413, ErrorClass.UNAVAILABLE),
    (429, ErrorClass.UNAVAILABLE),
    (529, ErrorClass.UNAVAILABLE),
)

_BY_MESSAGE = (
    (
        ErrorClass.UNAVAILABLE,
        (
            "rate limit",
            "quota",
            "overloaded",
            "capacity",
            "context length",
            "context window",
            "token limit",
            "model not found",
            "api key",
            "unsupported",
        ),
    ),
    (
        ErrorClass.TRANSIENT,
        (
            "timeout",
            "timed out",
            "connection",
            "temporarily",
            "try again",
            "invalid json",
            "failed to parse",
            "malformed",
        ),
    ),
)


def classify_error(error: Exception) -> ErrorClass:
    """Classify an SDK exception without importing any provider SDK."""

    error_type = type(error).__name__
    by_type = next(
        (error_class for name, error_class in _BY_TYPE if name == error_type), None
    )
    if by_type is not None:
        return by_type

    status: Any = getattr(error, "status_code", None) or getattr(error, "code", None)
    by_status = next(
        (
            error_class
            for expected_status, error_class in _BY_STATUS
            if expected_status == status
        ),
        None,
    )
    if isinstance(status, int) and by_status is not None:
        return by_status

    message = str(error).lower()
    for error_class, signals in _BY_MESSAGE:
        if any(signal in message for signal in signals):
            return error_class

    return ErrorClass.PERMANENT
