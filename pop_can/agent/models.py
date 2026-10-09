"""The contract between the playlist workflow and any model provider.

The workflow asks a ``ModelGateway`` for an instance of a Pydantic model and
gets it back in a ``StructuredResponse``. It never sees a vendor SDK: Gemini,
OpenAI or a local OpenAI-compatible server each sit behind this interface, and
a test can stand in for all of them with a few lines.

This module imports nothing but Pydantic, so using the contract never loads a
provider.
"""

from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field


class Usage(BaseModel):
    """Token counts reported for one model call.

    Reported by the provider's API rather than estimated locally, so they are
    the numbers that were actually billed. Providers name them differently
    (input/output, prompt/completion, prompt/candidates); an implementation
    maps its own names onto these three.

    Attributes:
        input_tokens: Tokens in the system text and the prompt.
        output_tokens: Tokens in the generated response.
        total_tokens: Tokens billed for the call.
    """

    model_config = ConfigDict(frozen=True)

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class StructuredResponse[T: BaseModel](BaseModel):
    """A validated model response and the metadata of the call that made it.

    Attributes:
        output: The response, already validated as the requested model.
        model: The model that answered.
        usage: Token counts, or ``None`` when the provider did not report them.
    """

    model_config = ConfigDict(frozen=True)

    output: T
    model: str
    usage: Usage | None


class ModelGateway(Protocol):
    """What the workflow needs from a model: one typed response per call."""

    def generate[T: BaseModel](
        self,
        system: str,
        prompt: str,
        response_model: type[T],
        *,
        model: str | None,
        timeout: float,
    ) -> StructuredResponse[T]:
        """Generate one response and validate it as ``response_model``.

        An implementation raises instead of returning output that does not
        validate.

        Args:
            system: The system text.
            prompt: The user text.
            response_model: The Pydantic model the response must match.
            model: The model to use, or ``None`` for the provider's default.
            timeout: Seconds to wait for the provider before giving up.

        Returns:
            The validated response with the model that answered and its usage.
        """
        ...
