"""Tests for the Gemini adapter's structured generation.

The adapter is built with a dummy API key, which opens no connection, and its
client is swapped for a fake that records the request and returns a canned SDK
response. No network and no Gemini account are needed.
"""

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast

import pytest
from google.genai import Client
from pydantic import BaseModel, ValidationError

from pop_can.agent import ModelGateway, Usage
from pop_can.agent.providers.errors import StructuredOutputError
from pop_can.agent.providers.gemini_provider import GeminiProvider

DEFAULT_MODEL = "default-model"
VALID_JSON = '{"relevance": 0.5, "reason": "fits"}'


class Score(BaseModel):
    """The response model the adapter is asked for."""

    relevance: float
    reason: str


@dataclass
class FakeModels:
    """Stand-in for the SDK's ``models`` resource.

    Attributes:
        response: What every ``generate_content`` call returns.
        requests: The keyword arguments of every call, in order.
    """

    response: Any
    requests: list[dict[str, Any]] = field(default_factory=list)

    def generate_content(self, **kwargs: Any) -> Any:
        """Record the request and return the canned response."""
        self.requests.append(kwargs)
        return self.response


def make_provider(response: Any) -> tuple[GeminiProvider, FakeModels]:
    """A real adapter whose SDK client answers every call with ``response``."""
    provider = GeminiProvider(model=DEFAULT_MODEL, api_key="test-key")
    models = FakeModels(response)
    provider.client = cast(Client, SimpleNamespace(models=models))
    return provider, models


def ask(gateway: ModelGateway, model: str | None = None, timeout: float = 5.0) -> Score:
    """Workflow-style code: asks any gateway for a ``Score``."""
    response = gateway.generate(
        "Be strict.", "Rate this song.", Score, model=model, timeout=timeout
    )
    return response.output


def test_a_valid_response_becomes_the_requested_model() -> None:
    parsed = Score(relevance=0.8, reason="matches the theme")
    metadata = SimpleNamespace(
        prompt_token_count=10, candidates_token_count=4, total_token_count=14
    )
    provider, _ = make_provider(
        SimpleNamespace(parsed=parsed, text=None, usage_metadata=metadata)
    )

    response = provider.generate(
        "Be strict.", "Rate this song.", Score, model=None, timeout=5.0
    )

    assert response.output == parsed
    assert response.model == DEFAULT_MODEL
    assert response.usage == Usage(input_tokens=10, output_tokens=4, total_tokens=14)


def test_the_adapter_can_stand_in_for_a_gateway() -> None:
    provider, _ = make_provider(
        SimpleNamespace(parsed=Score(relevance=1, reason="x"), usage_metadata=None)
    )

    assert ask(provider) == Score(relevance=1, reason="x")


def test_the_request_carries_the_prompt_schema_model_and_timeout() -> None:
    provider, models = make_provider(
        SimpleNamespace(parsed=Score(relevance=1, reason="x"), usage_metadata=None)
    )

    response = provider.generate(
        "Be strict.", "Rate this song.", Score, model="model-a", timeout=7.5
    )

    (request,) = models.requests
    config = request["config"]
    assert response.model == "model-a"
    assert request["model"] == "model-a"
    assert request["contents"] == "Rate this song."
    assert config.system_instruction == "Be strict."
    assert config.response_mime_type == "application/json"
    assert config.response_schema is Score
    assert config.http_options.timeout == 7500


def test_json_text_is_validated_when_the_sdk_parsed_nothing() -> None:
    provider, _ = make_provider(
        SimpleNamespace(parsed=None, text=VALID_JSON, usage_metadata=None)
    )

    response = provider.generate(
        "Be strict.", "Rate this song.", Score, model=None, timeout=5.0
    )

    assert response.output == Score(relevance=0.5, reason="fits")
    assert response.usage is None


def test_unreported_token_counts_become_zero() -> None:
    metadata = SimpleNamespace(
        prompt_token_count=10, candidates_token_count=None, total_token_count=10
    )
    provider, _ = make_provider(
        SimpleNamespace(parsed=None, text=VALID_JSON, usage_metadata=metadata)
    )

    response = provider.generate(
        "Be strict.", "Rate this song.", Score, model=None, timeout=5.0
    )

    assert response.usage == Usage(input_tokens=10, output_tokens=0, total_tokens=10)


@pytest.mark.parametrize(
    "text",
    ['{"relevance": "high"}', "not json", "", None],
    ids=["wrong-field-type", "not-json", "empty", "missing"],
)
def test_invalid_output_raises_a_structured_output_error(text: str | None) -> None:
    provider, _ = make_provider(
        SimpleNamespace(parsed=None, text=text, usage_metadata=None)
    )

    with pytest.raises(StructuredOutputError, match="Score"):
        provider.generate(
            "Be strict.", "Rate this song.", Score, model=None, timeout=5.0
        )


def test_a_mismatch_keeps_the_validation_error_as_its_cause() -> None:
    provider, _ = make_provider(
        SimpleNamespace(parsed=None, text='{"relevance": "high"}', usage_metadata=None)
    )

    with pytest.raises(StructuredOutputError) as raised:
        provider.generate(
            "Be strict.", "Rate this song.", Score, model=None, timeout=5.0
        )

    assert isinstance(raised.value.__cause__, ValidationError)
