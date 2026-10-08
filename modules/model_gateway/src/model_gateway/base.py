"""Provider-neutral contracts for structured model responses."""

from typing import Any, Generic, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_TIMEOUT = 60.0

ResponseT = TypeVar("ResponseT", bound=BaseModel)


class Usage(BaseModel):
    """Normalized token usage for one provider call."""

    model_config = ConfigDict(frozen=True)

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)


class StructuredResponse(BaseModel, Generic[ResponseT]):
    """A validated provider response plus portable call metadata."""

    model_config = ConfigDict(frozen=True)

    output: ResponseT
    model: str
    usage: Usage | None = None
    raw: Any = Field(default=None, exclude=True, repr=False)


class StructuredProvider(Protocol):
    """The only provider behavior required by :class:`ModelGateway`."""

    default_model: str

    def generate(
        self,
        prompt: str,
        response_model: type[ResponseT],
        *,
        system: str | None = None,
        model: str | None = None,
    ) -> StructuredResponse[ResponseT]:
        """Generate and validate one structured response."""
        ...

