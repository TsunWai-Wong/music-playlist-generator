"""Structured-output adapter for the optional Google Gemini SDK."""

from collections.abc import Callable
from typing import Any

from pydantic import ValidationError

from .base import (
    DEFAULT_TIMEOUT,
    ResponseT,
    StructuredResponse,
    Usage,
)
from .errors import ProviderUnavailable, StructuredOutputError

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


class GeminiProvider:
    """Translate one typed generation request to and from google-genai.

    The SDK is imported only when a real client is needed. ``client`` and
    ``config_factory`` are injection seams for unit tests and compatible
    clients; ordinary application code should omit both.
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        api_key: str | None = None,
        timeout: float | None = DEFAULT_TIMEOUT,
        client: Any = None,
        config_factory: Callable[..., Any] | None = None,
    ) -> None:
        """Create a lazy real client or accept injected SDK-compatible objects."""
        if client is None:
            try:
                from google import genai
                from google.genai import types
            except Exception as error:
                raise ProviderUnavailable(
                    "Gemini support requires a compatible google-genai install"
                ) from error

            client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(timeout=int(timeout * 1000))
                if timeout
                else None,
            )
            config_factory = types.GenerateContentConfig

        self.client = client
        self._config_factory = config_factory or dict
        self.default_model = model or DEFAULT_GEMINI_MODEL

    def generate(
        self,
        prompt: str,
        response_model: type[ResponseT],
        *,
        system: str | None = None,
        model: str | None = None,
    ) -> StructuredResponse[ResponseT]:
        """Generate content and validate it against ``response_model``."""

        config: dict[str, Any] = {
            "response_mime_type": "application/json",
            "response_schema": response_model,
        }
        if system is not None:
            config["system_instruction"] = system

        selected_model = model or self.default_model
        response = self.client.models.generate_content(
            model=selected_model,
            contents=prompt,
            config=self._config_factory(**config),
        )

        output = self._parse_output(response, response_model)
        metadata = getattr(response, "usage_metadata", None)
        usage = (
            Usage(
                input_tokens=getattr(metadata, "prompt_token_count", 0) or 0,
                output_tokens=getattr(metadata, "candidates_token_count", 0) or 0,
                total_tokens=getattr(metadata, "total_token_count", 0) or 0,
            )
            if metadata is not None
            else None
        )
        return StructuredResponse[ResponseT](
            output=output,
            model=selected_model,
            usage=usage,
            raw=response,
        )

    @staticmethod
    def _parse_output(
        response: Any, response_model: type[ResponseT]
    ) -> ResponseT:
        """Validate an SDK parsed value or its JSON text fallback."""
        parsed = getattr(response, "parsed", None)
        try:
            if isinstance(parsed, response_model):
                return parsed
            if parsed is not None:
                return response_model.model_validate(parsed)

            text = getattr(response, "text", None)
            if text:
                return response_model.model_validate_json(text)
        except (ValidationError, ValueError, TypeError) as error:
            raise StructuredOutputError(
                f"Gemini output did not match {response_model.__name__}"
            ) from error

        raise StructuredOutputError(
            f"Gemini returned no structured {response_model.__name__} output"
        )
