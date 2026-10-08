"""Typed application settings, loaded from the environment and an optional .env file.

Build one ``Settings`` at startup and pass it to the components that need it.
There is deliberately no module-level instance: configuration is injected, so
tests and tools can construct their own without touching shared state.
"""

from enum import StrEnum
from typing import Annotated, Self

from pydantic import Field, SecretStr, StringConstraints, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

NonBlankStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class AppEnvironment(StrEnum):
    """Deployment environment the application is running in."""

    DEVELOPMENT = "development"
    TEST = "test"
    PRODUCTION = "production"


class ModelProvider(StrEnum):
    """Model providers the evaluator and the composer can be backed by.

    ``FAKE`` is a deterministic offline stand-in for development and tests; it
    is rejected in production.
    """

    FAKE = "fake"
    GEMINI = "gemini"


class Settings(BaseSettings):
    """Application settings.

    Each field is read from the environment variable of the same name in upper
    case (``database_url`` from ``DATABASE_URL``). Real environment variables
    take precedence over values in ``.env``, and blank values are treated as
    unset so that a copy of ``.env.example`` loads with its defaults.

    Secrets are ``SecretStr``: they are masked in ``repr``, ``str`` and
    serialisation, and validation errors never echo input values. Call
    ``get_secret_value()`` at the point of use.

    Outside production every field has a usable default. With
    ``APP_ENV=production`` the values listed in ``check_production_requirements``
    must be supplied explicitly.

    Attributes:
        app_env: Deployment environment; enables the production checks.
        database_url: PostgreSQL connection URL. When unset, libpq falls back
            to its own ``PG*`` environment variables.
        elasticsearch_url: Elasticsearch base URL.
        elasticsearch_index: Name of the lyrics index.
        evaluator_provider: Provider that scores candidate songs.
        evaluator_model: Model for the evaluator; ``None`` uses the provider
            default.
        composer_provider: Provider that composes the playlist.
        composer_model: Model for the composer; ``None`` uses the provider
            default.
        gemini_api_key: API key for the Gemini provider.
        candidate_pool_min: Smallest candidate pool worth evaluating.
        candidate_pool_max: Largest candidate pool sent to evaluation.
        revision_limit: Revision passes allowed after a failed validation.
        phoenix_collector_endpoint: OpenTelemetry collector (Phoenix) URL.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        hide_input_in_errors=True,
    )

    app_env: AppEnvironment = AppEnvironment.DEVELOPMENT

    database_url: SecretStr | None = None

    elasticsearch_url: NonBlankStr = "http://localhost:9200"
    elasticsearch_index: NonBlankStr = "lyrics"

    evaluator_provider: ModelProvider = ModelProvider.FAKE
    evaluator_model: NonBlankStr | None = None
    composer_provider: ModelProvider = ModelProvider.FAKE
    composer_model: NonBlankStr | None = None
    gemini_api_key: SecretStr | None = None

    candidate_pool_min: int = Field(default=30, ge=1)
    candidate_pool_max: int = Field(default=100, ge=1)
    revision_limit: int = Field(default=1, ge=0, le=1)

    phoenix_collector_endpoint: NonBlankStr = "http://localhost:6006"

    @model_validator(mode="after")
    def check_candidate_pool_bounds(self) -> Self:
        """Reject a candidate pool whose minimum exceeds its maximum.

        Returns:
            The validated settings.

        Raises:
            ValueError: If ``candidate_pool_min`` is greater than
                ``candidate_pool_max``.
        """
        if self.candidate_pool_min > self.candidate_pool_max:
            raise ValueError(
                "CANDIDATE_POOL_MIN must not be greater than CANDIDATE_POOL_MAX"
            )
        return self

    @model_validator(mode="after")
    def check_production_requirements(self) -> Self:
        """Require explicit, non-development values when running in production.

        Every problem is collected into a single error that names the
        environment variables involved and never their values. The rules are:
        ``DATABASE_URL`` is set, ``ELASTICSEARCH_URL`` is set explicitly rather
        than defaulted to localhost, neither provider is ``fake``, and
        ``GEMINI_API_KEY`` is set whenever a provider is ``gemini``.

        Returns:
            The validated settings.

        Raises:
            ValueError: If ``app_env`` is production and any rule is broken.
        """
        if self.app_env is not AppEnvironment.PRODUCTION:
            return self

        problems: list[str] = []
        if self.database_url is None:
            problems.append("DATABASE_URL is required")
        if "elasticsearch_url" not in self.model_fields_set:
            problems.append("ELASTICSEARCH_URL must be set explicitly")

        providers = {
            "EVALUATOR_PROVIDER": self.evaluator_provider,
            "COMPOSER_PROVIDER": self.composer_provider,
        }
        for name, provider in providers.items():
            if provider is ModelProvider.FAKE:
                problems.append(f"{name} must not be 'fake'")
        if ModelProvider.GEMINI in providers.values() and self.gemini_api_key is None:
            problems.append("GEMINI_API_KEY is required when a provider is 'gemini'")

        if problems:
            raise ValueError("Invalid production configuration: " + "; ".join(problems))
        return self
