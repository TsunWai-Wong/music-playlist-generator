"""Tests for the model gateway contract.

The contract is a protocol, so it is tested with a tiny fake that does not
inherit from it: if the fake can be passed where a ``ModelGateway`` is expected,
any provider shaped like it can be too. The last test imports the contract in a
fresh interpreter to check that using it loads no provider and no vendor SDK.
"""

import subprocess
import sys
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from pop_can.agent import ModelGateway, StructuredResponse, Usage

ROOT = Path(__file__).resolve().parents[3]

FORBIDDEN_MODULES = ("openai", "google", "anthropic", "pop_can.agent.providers")

LOADED_FORBIDDEN_MODULES = textwrap.dedent(
    """
    import sys

    import pop_can.agent
    import pop_can.agent.models

    forbidden = sys.argv[1:]
    loaded = [
        name
        for name in sys.modules
        if any(name == module or name.startswith(module + ".") for module in forbidden)
    ]
    print("\\n".join(loaded))
    sys.exit(1 if loaded else 0)
    """
)


class Greeting(BaseModel):
    """The response model the workflow code under test asks for."""

    text: str


@dataclass
class Call:
    """The arguments of one ``generate`` call."""

    system: str
    prompt: str
    response_model: type[BaseModel]
    model: str | None
    timeout: float


@dataclass
class FakeGateway:
    """Stand-in for a provider that answers every call with the same payload.

    Attributes:
        payload: The fields of the response, validated as the requested model.
        usage: The usage every response reports.
        calls: Every call made, in order.
    """

    payload: dict[str, str]
    usage: Usage | None = None
    calls: list[Call] = field(default_factory=list)

    def generate[T: BaseModel](
        self,
        system: str,
        prompt: str,
        response_model: type[T],
        *,
        model: str | None,
        timeout: float,
    ) -> StructuredResponse[T]:
        """Record the call and answer it with the payload."""
        self.calls.append(Call(system, prompt, response_model, model, timeout))
        return StructuredResponse(
            output=response_model.model_validate(self.payload),
            model=model or "fake-default",
            usage=self.usage,
        )


def greet(gateway: ModelGateway, model: str | None) -> StructuredResponse[Greeting]:
    """Workflow-style code: asks any gateway for a ``Greeting``."""
    return gateway.generate(
        "Be friendly.", "Say hello.", Greeting, model=model, timeout=5.0
    )


def test_workflow_code_gets_a_typed_response_from_any_gateway() -> None:
    gateway = FakeGateway(payload={"text": "hello"})

    response = greet(gateway, model=None)

    assert response.output == Greeting(text="hello")


@pytest.mark.parametrize("model", [None, "model-a"])
def test_the_request_reaches_the_gateway_unchanged(model: str | None) -> None:
    gateway = FakeGateway(payload={"text": "hello"})

    greet(gateway, model=model)

    assert gateway.calls == [Call("Be friendly.", "Say hello.", Greeting, model, 5.0)]


def test_the_response_names_the_model_and_reports_usage() -> None:
    usage = Usage(input_tokens=12, output_tokens=3, total_tokens=15)
    gateway = FakeGateway(payload={"text": "hello"}, usage=usage)

    response = greet(gateway, model="model-a")

    assert response.model == "model-a"
    assert response.usage == usage


def test_usage_may_be_unreported() -> None:
    response = greet(FakeGateway(payload={"text": "hello"}), model=None)

    assert response.usage is None


def test_usage_rejects_negative_counts() -> None:
    with pytest.raises(ValidationError):
        Usage(input_tokens=-1, output_tokens=0, total_tokens=0)


def test_using_the_contract_loads_no_provider_or_vendor_sdk() -> None:
    result = subprocess.run(
        [sys.executable, "-c", LOADED_FORBIDDEN_MODULES, *FORBIDDEN_MODULES],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, f"loaded:\n{result.stdout}{result.stderr}"
