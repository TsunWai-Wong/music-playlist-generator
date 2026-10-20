"""What a failed model call means.

Every provider raises its own exception types, but the caller only ever needs
one of a few answers: ask the same model again, ask again after a wait, ask the
next model, or stop.
Deciding that here rather than on each adapter is what lets the rule be written
once and read in one place — the reason Provider no longer carries its own
is_retryable.
"""

from enum import Enum


class ErrorClass(Enum):
    """How LLMService should react to one failed call."""

    # A blip. The same model may well answer if asked again — a dropped
    # connection, a 500, or output that came back malformed and would probably
    # be sampled differently the second time.
    TRANSIENT = "transient"

    # Rate limited or overloaded (HTTP 429 or 529). Waiting clears it, so a
    # caller with one model asks again later. A chain does not wait: LLMService
    # gives the next model a turn, exactly as for UNAVAILABLE.
    RATE_LIMITED = "rate_limited"

    # This model cannot take the call: out of quota, unknown, no credentials, or
    # asked for more context than it has. Waiting will not fix that soon enough
    # to be worth waiting for, so the next model gets a turn.
    UNAVAILABLE = "unavailable"

    # The request itself is wrong — a broken tool schema, a malformed argument.
    # Every model would reject it identically, so nothing is retried.
    PERMANENT = "permanent"


class StructuredOutputError(ValueError):
    """A provider's output did not match the Pydantic model that was asked for."""


# Checked first: a class name is exact where a message is a guess. Matching the
# name rather than the type keeps this module free of any provider SDK import,
# and separates pairs no message could — the SDK's PermissionDeniedError means
# try another provider, while the built-in PermissionError is a locked file.
_BY_TYPE = {
    "APIConnectionError": ErrorClass.TRANSIENT,
    "APITimeoutError": ErrorClass.TRANSIENT,
    "ConnectionError": ErrorClass.TRANSIENT,
    "InternalServerError": ErrorClass.TRANSIENT,
    # httpx's base class for timeouts, refused or dropped connections and
    # protocol errors. The Gemini SDK lets these through unwrapped.
    "TransportError": ErrorClass.TRANSIENT,
    # Output that missed its schema is a prompt or schema bug that every retry
    # would repeat while billing for it, so it is surfaced, not retried.
    "JSONDecodeError": ErrorClass.PERMANENT,
    "StructuredOutputError": ErrorClass.PERMANENT,
    "ValidationError": ErrorClass.PERMANENT,
    "TimeoutError": ErrorClass.TRANSIENT,
    "AuthenticationError": ErrorClass.UNAVAILABLE,
    "NotFoundError": ErrorClass.UNAVAILABLE,
    "PermissionDeniedError": ErrorClass.UNAVAILABLE,
    "ProviderUnavailable": ErrorClass.UNAVAILABLE,
    "RateLimitError": ErrorClass.RATE_LIMITED,
    # Another provider may well accept the file this one refused.
    "UnsupportedFile": ErrorClass.UNAVAILABLE,
}

# Checked second, and only for codes that mean one thing. 400 is deliberately
# absent: it covers both a broken request and a prompt that is too long, and
# only the message can tell those apart.
_BY_STATUS = {
    408: ErrorClass.TRANSIENT,
    409: ErrorClass.TRANSIENT,
    500: ErrorClass.TRANSIENT,
    502: ErrorClass.TRANSIENT,
    503: ErrorClass.TRANSIENT,
    504: ErrorClass.TRANSIENT,
    401: ErrorClass.UNAVAILABLE,
    403: ErrorClass.UNAVAILABLE,
    404: ErrorClass.UNAVAILABLE,
    413: ErrorClass.UNAVAILABLE,
    429: ErrorClass.RATE_LIMITED,
    529: ErrorClass.RATE_LIMITED,
}

# Checked last: a provider with no typed exceptions and no status code leaves
# nothing but the text. Unavailable runs first so that "context length
# exceeded", which arrives as an ordinary 400, is not read as a caller bug.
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
            "out of memory",
            "no space left",
            "model not found",
            "does not exist",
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
        ),
    ),
)


def classify_error(error: Exception) -> ErrorClass:
    """Decide what to do about one failed model call.

    Three sources of evidence, strongest first: the exception's class name (or
    that of a parent class, so one entry covers a family such as httpx's
    timeouts), its HTTP status, then its message. Anything matching none of them
    is treated as permanent — better to surface a bug than to spend the whole
    chain on it.
    """
    for error_type in type(error).__mro__:
        by_type = _BY_TYPE.get(error_type.__name__)
        if by_type is not None:
            return by_type

    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    if isinstance(status, int) and status in _BY_STATUS:
        return _BY_STATUS[status]

    message = str(error).lower()
    for error_class, signals in _BY_MESSAGE:
        if any(signal in message for signal in signals):
            return error_class

    return ErrorClass.PERMANENT
