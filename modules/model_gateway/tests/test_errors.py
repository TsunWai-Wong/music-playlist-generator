from model_gateway import ErrorClass, StructuredOutputError, classify_error


class StatusError(RuntimeError):
    """Exception carrying the HTTP status shape used by provider SDKs."""

    def __init__(self, status_code: int) -> None:
        """Create an error with the supplied HTTP status code."""
        super().__init__(f"request failed with {status_code}")
        self.status_code = status_code


def test_classifies_structured_output_as_transient() -> None:
    """Malformed sampled output should be safe to request again."""
    assert (
        classify_error(StructuredOutputError("malformed response"))
        is ErrorClass.TRANSIENT
    )


def test_classifies_rate_limit_as_unavailable() -> None:
    """A rate-limited provider should hand work to the next choice."""
    assert classify_error(StatusError(429)) is ErrorClass.UNAVAILABLE


def test_unknown_programming_error_is_permanent() -> None:
    """Unknown caller defects should not spend retries or fallbacks."""
    assert classify_error(ValueError("broken request")) is ErrorClass.PERMANENT
