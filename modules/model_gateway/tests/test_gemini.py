from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel, Field

from model_gateway import GeminiProvider, StructuredOutputError


class Score(BaseModel):
    """Structured evaluator response used by the Gemini adapter tests."""

    relevance: float = Field(ge=0, le=1)
    reason: str


class FakeModels:
    """Record a Gemini generate-content request and return a fixed response."""

    def __init__(self, response: Any) -> None:
        """Store the fixed response returned by the fake client."""
        self.response = response
        self.last_request: dict[str, Any] | None = None

    def generate_content(self, **kwargs: Any) -> Any:
        """Record keyword arguments and return the configured response."""
        self.last_request = kwargs
        return self.response


class FakeClient:
    """Minimal client shape consumed by :class:`GeminiProvider`."""

    def __init__(self, response: Any) -> None:
        """Expose a fake models resource for the supplied response."""
        self.models = FakeModels(response)


def config_as_dict(**kwargs: Any) -> dict[str, Any]:
    """Represent an SDK config as a directly assertable dictionary."""
    return kwargs


def test_generates_and_validates_structured_output() -> None:
    """Parsed provider data should become a typed response with usage."""
    raw = SimpleNamespace(
        parsed={"relevance": 0.8, "reason": "Matches the theme"},
        text=None,
        usage_metadata=SimpleNamespace(
            prompt_token_count=10,
            candidates_token_count=4,
            total_token_count=14,
        ),
    )
    client = FakeClient(raw)
    provider = GeminiProvider(
        model="gemini-test", client=client, config_factory=config_as_dict
    )

    response = provider.generate(
        "Evaluate this song", Score, system="Return a structured score"
    )

    assert response.output == Score(relevance=0.8, reason="Matches the theme")
    assert response.model == "gemini-test"
    assert response.usage is not None
    assert response.usage.total_tokens == 14
    assert client.models.last_request == {
        "model": "gemini-test",
        "contents": "Evaluate this song",
        "config": {
            "response_mime_type": "application/json",
            "response_schema": Score,
            "system_instruction": "Return a structured score",
        },
    }


def test_falls_back_to_json_text_when_parsed_value_is_missing() -> None:
    """JSON text should be validated when the SDK omits its parsed value."""
    raw = SimpleNamespace(
        parsed=None,
        text='{"relevance": 0.6, "reason": "Partial fit"}',
        usage_metadata=None,
    )
    provider = GeminiProvider(
        client=FakeClient(raw), config_factory=config_as_dict
    )

    response = provider.generate("Evaluate", Score)

    assert response.output.relevance == 0.6
    assert response.usage is None


def test_rejects_invalid_structured_output() -> None:
    """Schema-invalid provider output should become a gateway error."""
    raw = SimpleNamespace(
        parsed={"relevance": 2, "reason": "Out of range"},
        text=None,
        usage_metadata=None,
    )
    provider = GeminiProvider(
        client=FakeClient(raw), config_factory=config_as_dict
    )

    with pytest.raises(StructuredOutputError, match="did not match Score"):
        provider.generate("Evaluate", Score)
