"""Provider-neutral structured model calls with bounded fallback."""

from .base import DEFAULT_TIMEOUT, StructuredProvider, StructuredResponse, Usage
from .errors import (
    AllProvidersFailed,
    ErrorClass,
    Failure,
    ProviderUnavailable,
    StructuredOutputError,
    classify_error,
)
from .gemini import DEFAULT_GEMINI_MODEL, GeminiProvider
from .service import ModelGateway, ProviderChoice

__all__ = (
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_TIMEOUT",
    "AllProvidersFailed",
    "ErrorClass",
    "Failure",
    "GeminiProvider",
    "ModelGateway",
    "ProviderChoice",
    "ProviderUnavailable",
    "StructuredOutputError",
    "StructuredProvider",
    "StructuredResponse",
    "Usage",
    "classify_error",
)
