"""Typed application settings from the environment, ``.env`` and ``config.toml``.

Build one ``Settings`` at startup and pass it to the components that need it.
There is deliberately no module-level instance: configuration is injected, so
tests and tools can construct their own without touching shared state.
"""

from enum import StrEnum
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Self

from pydantic import Field, SecretStr, StringConstraints, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

NonBlankStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class AppEnvironment(StrEnum):
    """Deployment environment the application is running in."""

    DEVELOPMENT = "development"
    TEST = "test"
    PRODUCTION = "production"


class DeciderApi(StrEnum):
    """How a decider's HTTP endpoint is addressed and its response wrapped."""

    SYSTEMONE = "systemone"
    CLOUDFLARE = "cloudflare"


class Settings(BaseSettings):
    """Application settings.

    Values come from two kinds of file. ``.env`` (git-ignored, documented in
    ``.env.example``) holds secrets and values that differ between machines:
    URLs, providers, models, API keys. ``config.toml`` (committed) holds the
    application's tuning: limits, pool sizes and request bounds, with the key
    named after the field. A field belongs to exactly one of the two files.

    Each field can also be set from the environment variable of the same name
    in upper case (``database_url`` from ``DATABASE_URL``). From highest to
    lowest priority the sources are: arguments to ``Settings(...)``, real
    environment variables, ``.env``, ``config.toml``. Blank environment values
    are treated as unset so that a copy of ``.env.example`` loads cleanly.

    Secrets are ``SecretStr``: they are masked in ``repr``, ``str`` and
    serialisation, and validation errors never echo input values. Call
    ``get_secret_value()`` at the point of use.

    The fields set in ``config.toml`` have no default in code, so a missing or
    incomplete file is an error that names the missing settings. Every other
    field has a usable default outside production. With ``APP_ENV=production``
    the values listed in ``check_production_requirements`` must be supplied
    explicitly.

    Attributes:
        app_env: Deployment environment; enables the production checks.
        database_url: PostgreSQL connection URL. When unset, libpq falls back
            to its own ``PG*`` environment variables.
        elasticsearch_url: Elasticsearch base URL.
        elasticsearch_index: Name of the lyrics index.
        evaluation_results_dir: Folder the evaluations write one results file
            into per run.
        evaluator_model: Model name sent to the decider with each request;
            ``None`` lets the decider use its own.
        decider_api: How the decider is reached. ``systemone`` is the Jev API
            (a local ``strands-decider serve`` or TypeSafe's hosted one):
            ``decider_url`` is a base URL and requests go to ``/v1/systemone``
            under it. ``cloudflare`` is a decider model on Cloudflare Workers
            AI (Clef): ``decider_url`` is the model's whole ``/ai/run/...``
            endpoint and the response comes wrapped in a ``result`` field.
        decider_url: Base URL of the decider, or its whole endpoint for
            ``cloudflare``; normally a local ``strands-decider serve``.
        decider_api_key: API key sent to the decider (a Cloudflare API token
            for ``cloudflare``); ``None`` sends no authorization (a local
            server needs none).
        decider_gateway_id: Cloudflare AI Gateway to send the calls through,
            as the ``cf-aig-gateway-id`` header, so that the gateway logs
            them (their prompts and responses too, unless it is set not to);
            ``None`` sends no header, and no gateway then logged the Workers
            AI calls that were tried that way.
        composer_model: Gemini model that composes the playlist.
        gemini_api_key: API key for the Gemini API, which composes the
            playlist and embeds text.
        embedding_model: Gemini model that embeds text, for example
            ``gemini-embedding-2``. The semantic search encodes its queries with
            it and searches the vectors stored under its name; production
            requires it.
        openai_api_key: API key for the OpenAI API, used to try OpenAI's
            embedding models; ``None`` until one is set.
        openai_base_url: Base URL of the OpenAI API.
        candidate_pool_min: Smallest candidate pool worth evaluating.
        candidate_pool_max: Largest candidate pool sent to evaluation.
        similar_seed_count_at_min_variability: How many of the best songs in the
            pool are seeds for a request with the lowest variability; their
            nearest songs join the pool. 0 adds nothing. At most
            ``similar_seed_count_at_max_variability``.
        similar_seed_count_at_max_variability: The same for a request with the
            highest variability. A request between the two extremes gets a count
            in proportion to where its variability lies in the request
            variability range.
        similar_songs_per_seed: Most songs that each seed brings into the pool.
        revision_limit: Extra attempts allowed after the validator rejects a
            playlist. Each one runs with the lowered standard below.
        revision_match_min_dimension: ``match_min_dimension`` for an extra
            attempt. At most ``match_min_dimension``, so the standard can only
            go down. The qualification limit is never lowered.
        revision_candidates_per_song: ``evaluator_candidates_per_song`` for an
            extra attempt. At least ``evaluator_candidates_per_song``, so the
            attempt looks at least as far down the pool.
        evaluator_timeout_seconds: Longest to wait for the decider to answer
            one song, in seconds.
        evaluator_max_attempts: Most times to ask the decider about one song
            when it is rate limited, counting the first; 1 never asks again.
        evaluator_backoff_seconds: Wait before asking again after the first
            rate limit, in seconds; it doubles for each later one.
        evaluator_candidates_per_song: How many candidates to evaluate for each
            song a request asks for; the total is rounded up and never more
            than the pool holds. At least 1, because fewer candidates than
            songs cannot fill the playlist.
        evaluator_candidates_min: Fewest candidates to evaluate for any
            request, however few songs it asks for. The number evaluated is the
            larger of this and the per-song total, and never more than the pool
            holds. At least 1; 1 leaves the per-song total alone.
        evaluator_max_consecutive_failures: Failures in a row after which the
            evaluation of one request stops, leaving the rest of the pool
            unevaluated.
        evaluator_max_workers: Most candidates asked about at once while
            evaluating one request. 1 asks one after another.
        request_song_count_min: Fewest songs a playlist request may ask for.
        request_song_count_max: Most songs a playlist request may ask for.
        request_variability_min: Lowest variability a request may ask for.
        request_variability_max: Highest variability a request may ask for.
        request_variability_default: Variability used when a request omits it.
        request_text_max_length: Longest theme, scenario or list entry, in
            characters.
        request_list_max_items: Most entries allowed in each request list
            (moods, preferred artists, avoid artists, avoid terms).
        form_variability_levels: Variability for each position of the form's
            slider, counted from 1, so the slider accepts whole numbers from 1
            to the length of this list. Ascending, within the request
            variability range.
        passage_max_count: Most evidence passages kept for one song, across
            lyric and description.
        passage_max_length: Longest evidence passage, in characters.
        preferred_artist_boost: Score added on top of a song's text match when
            one of its singers is a preferred artist.
        semantic_preferred_artist_boost: Cosine similarity added, for ranking
            only, to a song in the vector search when one of its singers is a
            preferred artist. It is far smaller than ``preferred_artist_boost``
            because cosine scores of nearby songs differ by hundredths.
        rrf_k: Constant of Reciprocal Rank Fusion, which merges the full-text
            and semantic rankings. Larger values flatten the difference between
            ranks.
        hybrid_text_weight: How much the full-text ranking counts in that
            fusion. Only the ratio to ``hybrid_vector_weight`` changes the
            order of the fused ranking.
        hybrid_vector_weight: How much the semantic ranking counts in that
            fusion.
        vector_hubness_penalty: How much the semantic search pushes down hub
            songs: songs so close to many others that they come up for
            unrelated requests. When it ranks, it subtracts this times a song's
            hubness from the song's similarity. 0 turns it off.
        hubness_neighbours: How many of its nearest songs a song's hubness
            averages over.
        embedding_dimensions: Length of each vector the Gemini embedding model
            returns, from 128 to 3072; 3072 is the model's own length. It must
            equal the size of the vector column of the table the vectors are
            stored in (``curated.song_embeddings_3072``).
        embedding_batch_size: How many texts are embedded in one request.
        embedding_max_attempts: Most times to embed one batch when the API is
            rate limited, counting the first; 1 never asks again.
        embedding_retry_wait_seconds: Wait before asking again after a rate
            limit that names no wait of its own, in seconds.
        embedding_max_wait_seconds: Longest wait accepted when the Gemini
            embeddings API is rate limited, in seconds. A limit that asks for
            more (a per-day quota) stops the run instead, to be run again later.
        embedding_timeout_seconds: Longest to wait for one request to the OpenAI
            embeddings API, in seconds.
        query_plan_max_count: Most search queries in one plan, base and
            associative together. When the base builder would give more, the
            later ones are dropped and the theme query is always kept; the
            associative queries are cut to what is left.
        query_rewriting_enabled: Whether the planner asks a language model to
            add associative queries to the base queries. Off, the plan holds
            only the base queries, made by code from the request's own words,
            with no model call, and the rewriter settings are unused.
        associative_query_count_at_min_variability: How many associative
            queries the rewriter must return for a request with the lowest
            variability. 0 asks for none. At most
            ``associative_query_count_at_max_variability``.
        associative_query_count_at_max_variability: The same for a request with
            the highest variability. A request between the two extremes gets a
            count in proportion to where its variability lies in the request
            variability range. At most ``query_plan_max_count``.
        query_plan_text_max_length: Longest associative query, in characters.
        query_rewriter_model: Gemini model that rewrites a request into search
            queries. ``None`` until one is chosen; needed only while
            ``query_rewriting_enabled`` is true, and production then requires
            it.
        query_rewriter_timeout_seconds: Longest to wait for the rewriter's
            answer, in seconds.
        query_guard_allow_threshold: Lowest probability, from 0 to 1, that the
            decider says a request may proceed, at which the request is
            allowed. A lower probability rejects it.
        match_min_qualification: Lowest qualification, from 0 to 1 (the
            probability that the evaluator says the song is appropriate for the
            playlist), at which an evaluated song counts as a match.
        match_min_dimension: Lowest score, from 0 to 1, that every dimension the
            request asked about (theme, mood, scenario) may have for an
            evaluated song to count as a match.
        match_min_theme_at_max_variability: Lowest theme score for a request
            with the highest variability. A request between the two extremes
            gets a limit in proportion to where its variability lies in the
            request variability range, from ``match_min_dimension`` at the
            lowest. At most ``match_min_dimension``. Mood and scenario keep
            ``match_min_dimension``.
        ranking_weight_theme_at_min_variability: Weight of the theme score in
            a song's ranking score for a request with the lowest variability.
            Above 0, because the theme is always scored.
        ranking_weight_mood_at_min_variability: The same for the mood score.
        ranking_weight_scenario_at_min_variability: The same for the scenario
            score.
        ranking_weight_theme_at_max_variability: Weight of the theme score for
            a request with the highest variability. Above 0.
        ranking_weight_mood_at_max_variability: The same for the mood score.
        ranking_weight_scenario_at_max_variability: The same for the scenario
            score. A request between the two extremes gets weights between
            the two sets, in proportion to where its variability lies in the
            request variability range. Weights need not add up to 1.
        playlist_artist_max_share: Largest share of a playlist that one artist
            may have, above 0 and at most 1. The most songs one artist may have
            is this share of the song count rounded down, and at least 1.
        playlist_artist_repeat_penalty_at_min_variability: Score taken off a song for
            each song already chosen by its most-represented singer, for a
            request with the lowest variability.
        playlist_artist_repeat_penalty_at_max_variability: The same for a request with
            the highest variability. A request between the two extremes gets a
            penalty in proportion to where its variability lies in the request
            variability range.
        phoenix_collector_endpoint: OpenTelemetry collector (Phoenix) URL.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        hide_input_in_errors=True,
        toml_file="config.toml",
    )

    app_env: AppEnvironment = AppEnvironment.DEVELOPMENT

    database_url: SecretStr | None = None

    elasticsearch_url: NonBlankStr = "http://localhost:9200"
    elasticsearch_index: NonBlankStr

    evaluation_results_dir: Path

    evaluator_model: NonBlankStr | None = None
    decider_api: DeciderApi = DeciderApi.SYSTEMONE
    decider_url: NonBlankStr = "http://127.0.0.1:8000"
    decider_api_key: SecretStr | None = None
    decider_gateway_id: NonBlankStr | None = None
    composer_model: NonBlankStr | None = None
    query_rewriter_model: NonBlankStr | None = None
    gemini_api_key: SecretStr | None = None
    embedding_model: NonBlankStr | None = None
    openai_api_key: SecretStr | None = None
    openai_base_url: NonBlankStr = "https://api.openai.com/v1"

    candidate_pool_min: int = Field(ge=1)
    candidate_pool_max: int = Field(ge=1)
    similar_seed_count_at_min_variability: int = Field(ge=0)
    similar_seed_count_at_max_variability: int = Field(ge=0)
    similar_songs_per_seed: int = Field(ge=1)
    revision_limit: int = Field(ge=0, le=1)
    revision_match_min_dimension: float = Field(ge=0, le=1, allow_inf_nan=False)
    revision_candidates_per_song: float = Field(ge=1, allow_inf_nan=False)
    evaluator_timeout_seconds: float = Field(gt=0, allow_inf_nan=False)
    evaluator_max_attempts: int = Field(ge=1)
    evaluator_backoff_seconds: float = Field(ge=0, allow_inf_nan=False)
    evaluator_candidates_per_song: float = Field(ge=1, allow_inf_nan=False)
    evaluator_candidates_min: int = Field(ge=1)
    evaluator_max_consecutive_failures: int = Field(ge=1)
    evaluator_max_workers: int = Field(ge=1)

    request_song_count_min: int = Field(ge=1)
    request_song_count_max: int = Field(ge=1)
    request_variability_min: float = Field(allow_inf_nan=False)
    request_variability_max: float = Field(allow_inf_nan=False)
    request_variability_default: float = Field(allow_inf_nan=False)
    request_text_max_length: int = Field(ge=1)
    request_list_max_items: int = Field(ge=1)
    form_variability_levels: list[float] = Field(min_length=1)

    passage_max_count: int = Field(ge=1)
    passage_max_length: int = Field(ge=1)

    preferred_artist_boost: float = Field(gt=0, allow_inf_nan=False)
    semantic_preferred_artist_boost: float = Field(gt=0, allow_inf_nan=False)

    rrf_k: int = Field(ge=1)
    hybrid_text_weight: float = Field(gt=0, allow_inf_nan=False)
    hybrid_vector_weight: float = Field(gt=0, allow_inf_nan=False)
    vector_hubness_penalty: float = Field(ge=0, allow_inf_nan=False)
    hubness_neighbours: int = Field(ge=1)

    embedding_dimensions: int = Field(ge=128, le=3072)
    embedding_batch_size: int = Field(ge=1)
    embedding_max_attempts: int = Field(ge=1)
    embedding_retry_wait_seconds: float = Field(gt=0, allow_inf_nan=False)
    embedding_max_wait_seconds: float = Field(gt=0, allow_inf_nan=False)
    embedding_timeout_seconds: float = Field(gt=0, allow_inf_nan=False)

    query_plan_max_count: int = Field(ge=1)
    query_rewriting_enabled: bool
    associative_query_count_at_min_variability: int = Field(ge=0)
    associative_query_count_at_max_variability: int = Field(ge=0)
    query_plan_text_max_length: int = Field(ge=1)
    query_rewriter_timeout_seconds: float = Field(gt=0, allow_inf_nan=False)
    query_guard_allow_threshold: float = Field(ge=0, le=1, allow_inf_nan=False)

    match_min_qualification: float = Field(ge=0, le=1, allow_inf_nan=False)
    match_min_dimension: float = Field(ge=0, le=1, allow_inf_nan=False)
    match_min_theme_at_max_variability: float = Field(ge=0, le=1, allow_inf_nan=False)

    ranking_weight_theme_at_min_variability: float = Field(gt=0, allow_inf_nan=False)
    ranking_weight_mood_at_min_variability: float = Field(ge=0, allow_inf_nan=False)
    ranking_weight_scenario_at_min_variability: float = Field(ge=0, allow_inf_nan=False)
    ranking_weight_theme_at_max_variability: float = Field(gt=0, allow_inf_nan=False)
    ranking_weight_mood_at_max_variability: float = Field(ge=0, allow_inf_nan=False)
    ranking_weight_scenario_at_max_variability: float = Field(ge=0, allow_inf_nan=False)

    playlist_artist_max_share: float = Field(gt=0, le=1, allow_inf_nan=False)
    playlist_artist_repeat_penalty_at_min_variability: float = Field(
        ge=0, allow_inf_nan=False
    )
    playlist_artist_repeat_penalty_at_max_variability: float = Field(
        ge=0, allow_inf_nan=False
    )

    phoenix_collector_endpoint: NonBlankStr = "http://localhost:6006"

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Read ``config.toml`` after, and so below, the environment and ``.env``.

        Args:
            settings_cls: The settings class being built.
            init_settings: Arguments passed to ``Settings(...)``.
            env_settings: Real environment variables.
            dotenv_settings: The ``.env`` file.
            file_secret_settings: Secret files, unused here but kept in the
                order pydantic-settings expects.

        Returns:
            The sources from highest to lowest priority.
        """
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            TomlConfigSettingsSource(settings_cls),
            file_secret_settings,
        )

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
    def check_similar_seed_counts(self) -> Self:
        """Reject seed counts that fall as variability rises.

        Returns:
            The validated settings.

        Raises:
            ValueError: If ``similar_seed_count_at_min_variability`` is greater
                than ``similar_seed_count_at_max_variability``.
        """
        if (
            self.similar_seed_count_at_min_variability
            > self.similar_seed_count_at_max_variability
        ):
            raise ValueError(
                "SIMILAR_SEED_COUNT_AT_MIN_VARIABILITY must not be greater than "
                "SIMILAR_SEED_COUNT_AT_MAX_VARIABILITY"
            )
        return self

    @model_validator(mode="after")
    def check_theme_limit(self) -> Self:
        """Reject a theme limit that rises with variability.

        Returns:
            The validated settings.

        Raises:
            ValueError: If ``match_min_theme_at_max_variability`` is greater
                than ``match_min_dimension``.
        """
        if self.match_min_theme_at_max_variability > self.match_min_dimension:
            raise ValueError(
                "MATCH_MIN_THEME_AT_MAX_VARIABILITY must not be greater than "
                "MATCH_MIN_DIMENSION"
            )
        return self

    @model_validator(mode="after")
    def check_revision_standard(self) -> Self:
        """Reject an extra attempt that would be stricter than the first.

        Every problem is collected into a single error that names the
        environment variables involved. The rules are: the match limit for an
        extra attempt is at most the first attempt's, and an extra attempt
        evaluates at least as many candidates per song.

        Returns:
            The validated settings.

        Raises:
            ValueError: If any rule is broken.
        """
        problems: list[str] = []
        if self.revision_match_min_dimension > self.match_min_dimension:
            problems.append(
                "REVISION_MATCH_MIN_DIMENSION must not be greater than "
                "MATCH_MIN_DIMENSION"
            )
        if self.revision_candidates_per_song < self.evaluator_candidates_per_song:
            problems.append(
                "REVISION_CANDIDATES_PER_SONG must not be less than "
                "EVALUATOR_CANDIDATES_PER_SONG"
            )
        if problems:
            raise ValueError("Invalid revision standard: " + "; ".join(problems))
        return self

    @model_validator(mode="after")
    def check_query_plan_counts(self) -> Self:
        """Reject query counts that contradict each other.

        Every problem is collected into a single error that names the
        environment variables involved. The rules are: the associative query
        count at the lowest variability is at most the count at the highest, so
        the count never falls as variability rises, and the count at the highest
        variability is at most the largest plan.

        Returns:
            The validated settings.

        Raises:
            ValueError: If any rule is broken.
        """
        problems: list[str] = []
        if (
            self.associative_query_count_at_min_variability
            > self.associative_query_count_at_max_variability
        ):
            problems.append(
                "ASSOCIATIVE_QUERY_COUNT_AT_MIN_VARIABILITY must not be greater "
                "than ASSOCIATIVE_QUERY_COUNT_AT_MAX_VARIABILITY"
            )
        if self.associative_query_count_at_max_variability > self.query_plan_max_count:
            problems.append(
                "ASSOCIATIVE_QUERY_COUNT_AT_MAX_VARIABILITY must not be greater "
                "than QUERY_PLAN_MAX_COUNT"
            )
        if problems:
            raise ValueError("Invalid query plan counts: " + "; ".join(problems))
        return self

    @model_validator(mode="after")
    def check_request_limits(self) -> Self:
        """Reject playlist request limits that contradict each other.

        Every problem is collected into a single error that names the
        environment variables involved. The rules are: each minimum is at most
        its maximum, the default variability lies between its minimum and
        maximum, and the form's variability levels ascend within that range.

        Returns:
            The validated settings.

        Raises:
            ValueError: If any rule is broken.
        """
        problems: list[str] = []
        if self.request_song_count_min > self.request_song_count_max:
            problems.append(
                "REQUEST_SONG_COUNT_MIN must not be greater than REQUEST_SONG_COUNT_MAX"
            )
        if self.request_variability_min > self.request_variability_max:
            problems.append(
                "REQUEST_VARIABILITY_MIN must not be greater than "
                "REQUEST_VARIABILITY_MAX"
            )
        default_in_range = (
            self.request_variability_min
            <= self.request_variability_default
            <= self.request_variability_max
        )
        if not default_in_range:
            problems.append(
                "REQUEST_VARIABILITY_DEFAULT must be between "
                "REQUEST_VARIABILITY_MIN and REQUEST_VARIABILITY_MAX"
            )
        levels = self.form_variability_levels
        levels_in_range = all(
            self.request_variability_min <= level <= self.request_variability_max
            for level in levels
        )
        levels_ascending = all(low < high for low, high in pairwise(levels))
        if not (levels_in_range and levels_ascending):
            problems.append(
                "FORM_VARIABILITY_LEVELS must be ascending and lie between "
                "REQUEST_VARIABILITY_MIN and REQUEST_VARIABILITY_MAX"
            )

        if problems:
            raise ValueError("Invalid request limits: " + "; ".join(problems))
        return self

    @model_validator(mode="after")
    def check_production_requirements(self) -> Self:
        """Require explicit, non-development values when running in production.

        Every problem is collected into a single error that names the
        environment variables involved and never their values. The rules are:
        ``DATABASE_URL`` is set, ``ELASTICSEARCH_URL`` is set explicitly rather
        than defaulted to localhost, ``DECIDER_URL`` is set explicitly,
        ``GEMINI_API_KEY`` and ``EMBEDDING_MODEL`` are set, which the semantic
        search needs to embed each query, and, while ``query_rewriting_enabled``
        is true, ``QUERY_REWRITER_MODEL`` is set, which the workflow's rewriter
        needs.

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

        if "decider_url" not in self.model_fields_set:
            problems.append("DECIDER_URL must be set explicitly")
        if self.gemini_api_key is None:
            problems.append("GEMINI_API_KEY is required")
        if self.embedding_model is None:
            problems.append("EMBEDDING_MODEL is required")
        if self.query_rewriting_enabled and self.query_rewriter_model is None:
            problems.append(
                "QUERY_REWRITER_MODEL is required while QUERY_REWRITING_ENABLED is true"
            )

        if problems:
            raise ValueError("Invalid production configuration: " + "; ".join(problems))
        return self
