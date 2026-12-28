"""Tests for the typed application settings.

The repository root holds a real, git-ignored ``.env``. Every test therefore
builds ``Settings`` with ``_env_file=None`` (or an explicit temporary file) so
that nothing here depends on, or reads, a developer's local secrets.

``Settings`` reads ``config.toml`` from the working directory. Tests start in
the repository root (see ``tests/conftest.py``), so they load the committed
file; tests of the file mechanics change into a temporary directory that holds
their own copy.
"""

import json
import tomllib
from pathlib import Path

import pytest
from pydantic import ValidationError

from pop_can.config import AppEnvironment, DeciderApi, Settings

ENV_EXAMPLE = Path(__file__).resolve().parents[2] / ".env.example"
CONFIG_TOML = Path(__file__).resolve().parents[2] / "config.toml"

DATABASE_PASSWORD = "s3cret-pw"
DATABASE_URL = f"postgresql://user:{DATABASE_PASSWORD}@db.internal:5432/cantopop"
GEMINI_API_KEY = "sk-test-123"
DECIDER_API_KEY = "dk-test-456"

PRODUCTION_ENV = {
    "APP_ENV": "production",
    "DATABASE_URL": DATABASE_URL,
    "ELASTICSEARCH_URL": "http://es.internal:9200",
    "DECIDER_URL": "http://decider.internal:8000",
    "GEMINI_API_KEY": GEMINI_API_KEY,
    "EMBEDDING_MODEL": "gemini-embedding-2",
}


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove every settings variable so each test sees only what it sets."""
    for field_name in Settings.model_fields:
        monkeypatch.delenv(field_name.upper(), raising=False)


def load_settings(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str | None]
) -> Settings:
    """Apply ``env`` to the process environment and build ``Settings``.

    Args:
        monkeypatch: Fixture used to set and unset variables for this test.
        env: Variable names mapped to values; ``None`` unsets the variable.

    Returns:
        Settings built without reading any ``.env`` file.
    """
    for name, value in env.items():
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    return Settings(_env_file=None)


def test_defaults_load_from_an_empty_environment() -> None:
    """With an empty environment, settings take the code defaults and config.toml."""
    settings = Settings(_env_file=None)

    assert settings.app_env is AppEnvironment.DEVELOPMENT
    assert settings.database_url is None
    assert settings.elasticsearch_url == "http://localhost:9200"
    assert settings.elasticsearch_index == "lyrics"
    assert settings.evaluator_model is None
    assert settings.decider_api is DeciderApi.SYSTEMONE
    assert settings.decider_url == "http://127.0.0.1:8000"
    assert settings.decider_api_key is None
    assert settings.decider_gateway_id is None
    assert settings.evaluator_timeout_seconds == 180
    assert settings.evaluator_max_attempts == 3
    assert settings.evaluator_backoff_seconds == 5.0
    assert settings.evaluator_candidates_per_song == 1.5
    assert settings.evaluator_candidates_min == 30
    assert settings.evaluator_max_consecutive_failures == 3
    assert settings.evaluator_max_workers == 4
    assert settings.composer_model is None
    assert settings.query_rewriter_model is None
    assert settings.query_rewriting_enabled is False
    assert settings.gemini_api_key is None
    assert settings.candidate_pool_min == 30
    assert settings.candidate_pool_max == 100
    assert settings.similar_seed_count_at_min_variability == 0
    assert settings.similar_seed_count_at_max_variability == 3
    assert settings.similar_songs_per_seed == 5
    assert settings.revision_limit == 1
    assert settings.revision_match_min_dimension == 0.3
    assert settings.revision_candidates_per_song == 3.0
    assert settings.request_song_count_min == 1
    assert settings.request_song_count_max == 50
    assert settings.request_variability_min == 0.0
    assert settings.request_variability_max == 1.0
    assert settings.request_variability_default == 0.5
    assert settings.request_text_max_length == 200
    assert settings.request_list_max_items == 20
    assert settings.form_variability_levels == [0.1, 0.3, 0.5, 0.7, 0.9]
    assert settings.passage_max_count == 3
    assert settings.passage_max_length == 200
    assert settings.preferred_artist_boost == 5.0
    assert settings.semantic_preferred_artist_boost == 0.05
    assert settings.rrf_k == 20
    assert settings.hybrid_text_weight == 1.0
    assert settings.hybrid_vector_weight == 1.5
    assert settings.vector_hubness_penalty == 0.25
    assert settings.hubness_neighbours == 10
    assert settings.embedding_model is None
    assert settings.embedding_dimensions == 3072
    assert settings.embedding_batch_size == 16
    assert settings.embedding_max_attempts == 5
    assert settings.embedding_retry_wait_seconds == 60
    assert settings.embedding_max_wait_seconds == 300
    assert settings.embedding_timeout_seconds == 60
    assert settings.openai_api_key is None
    assert settings.openai_base_url == "https://api.openai.com/v1"
    assert settings.query_plan_max_count == 8
    assert settings.associative_query_count_at_min_variability == 0
    assert settings.associative_query_count_at_max_variability == 4
    assert settings.query_plan_text_max_length == 100
    assert settings.query_rewriter_timeout_seconds == 30
    assert settings.query_guard_allow_threshold == 0.5
    assert settings.match_min_qualification == 0.5
    assert settings.match_min_dimension == 0.4
    assert settings.match_min_theme_at_max_variability == 0.2
    assert settings.ranking_weight_theme_at_min_variability == 0.6
    assert settings.ranking_weight_mood_at_min_variability == 0.2
    assert settings.ranking_weight_scenario_at_min_variability == 0.2
    assert settings.ranking_weight_theme_at_max_variability == 0.2
    assert settings.ranking_weight_mood_at_max_variability == 0.6
    assert settings.ranking_weight_scenario_at_max_variability == 0.2
    assert settings.playlist_artist_max_share == 0.3
    assert settings.playlist_artist_repeat_penalty_at_min_variability == 0.0
    assert settings.playlist_artist_repeat_penalty_at_max_variability == 0.15
    assert settings.phoenix_collector_endpoint == "http://localhost:6006"


@pytest.mark.parametrize(
    ("variable", "value", "attribute", "expected"),
    [
        ("APP_ENV", "test", "app_env", AppEnvironment.TEST),
        ("ELASTICSEARCH_URL", "http://es:9200", "elasticsearch_url", "http://es:9200"),
        ("ELASTICSEARCH_INDEX", "songs", "elasticsearch_index", "songs"),
        ("EVALUATOR_MODEL", "eval-model", "evaluator_model", "eval-model"),
        ("DECIDER_API", "cloudflare", "decider_api", DeciderApi.CLOUDFLARE),
        ("DECIDER_GATEWAY_ID", "default", "decider_gateway_id", "default"),
        ("DECIDER_URL", "http://decider:9000", "decider_url", "http://decider:9000"),
        ("EVALUATOR_TIMEOUT_SECONDS", "30", "evaluator_timeout_seconds", 30.0),
        ("EVALUATOR_MAX_ATTEMPTS", "1", "evaluator_max_attempts", 1),
        ("EVALUATOR_BACKOFF_SECONDS", "0", "evaluator_backoff_seconds", 0.0),
        ("EVALUATOR_CANDIDATES_PER_SONG", "1", "evaluator_candidates_per_song", 1.0),
        ("EVALUATOR_CANDIDATES_MIN", "12", "evaluator_candidates_min", 12),
        (
            "EVALUATOR_MAX_CONSECUTIVE_FAILURES",
            "1",
            "evaluator_max_consecutive_failures",
            1,
        ),
        ("EVALUATOR_MAX_WORKERS", "1", "evaluator_max_workers", 1),
        ("COMPOSER_MODEL", "compose-model", "composer_model", "compose-model"),
        (
            "QUERY_REWRITER_MODEL",
            "rewriter-model",
            "query_rewriter_model",
            "rewriter-model",
        ),
        ("CANDIDATE_POOL_MIN", "10", "candidate_pool_min", 10),
        ("CANDIDATE_POOL_MAX", "60", "candidate_pool_max", 60),
        (
            "SIMILAR_SEED_COUNT_AT_MIN_VARIABILITY",
            "1",
            "similar_seed_count_at_min_variability",
            1,
        ),
        (
            "SIMILAR_SEED_COUNT_AT_MAX_VARIABILITY",
            "5",
            "similar_seed_count_at_max_variability",
            5,
        ),
        ("SIMILAR_SONGS_PER_SEED", "8", "similar_songs_per_seed", 8),
        ("REVISION_LIMIT", "0", "revision_limit", 0),
        (
            "REVISION_MATCH_MIN_DIMENSION",
            "0.1",
            "revision_match_min_dimension",
            0.1,
        ),
        (
            "REVISION_CANDIDATES_PER_SONG",
            "5",
            "revision_candidates_per_song",
            5.0,
        ),
        ("REQUEST_SONG_COUNT_MIN", "3", "request_song_count_min", 3),
        ("REQUEST_SONG_COUNT_MAX", "25", "request_song_count_max", 25),
        ("REQUEST_VARIABILITY_MIN", "0.05", "request_variability_min", 0.05),
        ("REQUEST_VARIABILITY_MAX", "0.9", "request_variability_max", 0.9),
        ("REQUEST_VARIABILITY_DEFAULT", "0.3", "request_variability_default", 0.3),
        ("REQUEST_TEXT_MAX_LENGTH", "80", "request_text_max_length", 80),
        ("REQUEST_LIST_MAX_ITEMS", "5", "request_list_max_items", 5),
        ("PASSAGE_MAX_COUNT", "2", "passage_max_count", 2),
        ("PASSAGE_MAX_LENGTH", "120", "passage_max_length", 120),
        ("PREFERRED_ARTIST_BOOST", "2.5", "preferred_artist_boost", 2.5),
        (
            "SEMANTIC_PREFERRED_ARTIST_BOOST",
            "0.1",
            "semantic_preferred_artist_boost",
            0.1,
        ),
        ("RRF_K", "30", "rrf_k", 30),
        ("HYBRID_TEXT_WEIGHT", "0.5", "hybrid_text_weight", 0.5),
        ("HYBRID_VECTOR_WEIGHT", "2", "hybrid_vector_weight", 2.0),
        ("VECTOR_HUBNESS_PENALTY", "0.1", "vector_hubness_penalty", 0.1),
        ("HUBNESS_NEIGHBOURS", "5", "hubness_neighbours", 5),
        ("EMBEDDING_MODEL", "embed-model", "embedding_model", "embed-model"),
        ("EMBEDDING_DIMENSIONS", "1536", "embedding_dimensions", 1536),
        ("EMBEDDING_BATCH_SIZE", "4", "embedding_batch_size", 4),
        ("EMBEDDING_MAX_ATTEMPTS", "1", "embedding_max_attempts", 1),
        ("EMBEDDING_RETRY_WAIT_SECONDS", "0.5", "embedding_retry_wait_seconds", 0.5),
        ("EMBEDDING_MAX_WAIT_SECONDS", "90", "embedding_max_wait_seconds", 90.0),
        ("EMBEDDING_TIMEOUT_SECONDS", "15", "embedding_timeout_seconds", 15.0),
        (
            "OPENAI_BASE_URL",
            "http://proxy:8080/v1",
            "openai_base_url",
            "http://proxy:8080/v1",
        ),
        ("QUERY_PLAN_MAX_COUNT", "8", "query_plan_max_count", 8),
        ("QUERY_REWRITING_ENABLED", "true", "query_rewriting_enabled", True),
        ("QUERY_REWRITING_ENABLED", "false", "query_rewriting_enabled", False),
        (
            "ASSOCIATIVE_QUERY_COUNT_AT_MIN_VARIABILITY",
            "1",
            "associative_query_count_at_min_variability",
            1,
        ),
        (
            "ASSOCIATIVE_QUERY_COUNT_AT_MAX_VARIABILITY",
            "4",
            "associative_query_count_at_max_variability",
            4,
        ),
        ("QUERY_PLAN_TEXT_MAX_LENGTH", "60", "query_plan_text_max_length", 60),
        (
            "QUERY_REWRITER_TIMEOUT_SECONDS",
            "10",
            "query_rewriter_timeout_seconds",
            10.0,
        ),
        ("QUERY_GUARD_ALLOW_THRESHOLD", "0.8", "query_guard_allow_threshold", 0.8),
        ("QUERY_GUARD_ALLOW_THRESHOLD", "0", "query_guard_allow_threshold", 0.0),
        ("QUERY_GUARD_ALLOW_THRESHOLD", "1", "query_guard_allow_threshold", 1.0),
        ("MATCH_MIN_QUALIFICATION", "0.7", "match_min_qualification", 0.7),
        ("MATCH_MIN_DIMENSION", "0.5", "match_min_dimension", 0.5),
        (
            "MATCH_MIN_THEME_AT_MAX_VARIABILITY",
            "0.1",
            "match_min_theme_at_max_variability",
            0.1,
        ),
        (
            "RANKING_WEIGHT_MOOD_AT_MAX_VARIABILITY",
            "1",
            "ranking_weight_mood_at_max_variability",
            1.0,
        ),
        (
            "RANKING_WEIGHT_SCENARIO_AT_MIN_VARIABILITY",
            "0",
            "ranking_weight_scenario_at_min_variability",
            0.0,
        ),
        ("PLAYLIST_ARTIST_MAX_SHARE", "1", "playlist_artist_max_share", 1.0),
        (
            "PLAYLIST_ARTIST_REPEAT_PENALTY_AT_MIN_VARIABILITY",
            "0.05",
            "playlist_artist_repeat_penalty_at_min_variability",
            0.05,
        ),
        (
            "PLAYLIST_ARTIST_REPEAT_PENALTY_AT_MAX_VARIABILITY",
            "0",
            "playlist_artist_repeat_penalty_at_max_variability",
            0.0,
        ),
        (
            "PHOENIX_COLLECTOR_ENDPOINT",
            "http://phoenix:6006",
            "phoenix_collector_endpoint",
            "http://phoenix:6006",
        ),
    ],
)
def test_environment_values_override_defaults(
    monkeypatch: pytest.MonkeyPatch,
    variable: str,
    value: str,
    attribute: str,
    expected: object,
) -> None:
    """Each environment variable replaces its field's default."""
    settings = load_settings(monkeypatch, {variable: value})

    assert getattr(settings, attribute) == expected


def test_secret_environment_values_are_unwrapped_on_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Secrets load from the environment and are readable via get_secret_value."""
    settings = load_settings(
        monkeypatch,
        {
            "DATABASE_URL": DATABASE_URL,
            "GEMINI_API_KEY": GEMINI_API_KEY,
            "DECIDER_API_KEY": DECIDER_API_KEY,
        },
    )

    assert settings.database_url is not None
    assert settings.database_url.get_secret_value() == DATABASE_URL
    assert settings.gemini_api_key is not None
    assert settings.gemini_api_key.get_secret_value() == GEMINI_API_KEY
    assert settings.decider_api_key is not None
    assert settings.decider_api_key.get_secret_value() == DECIDER_API_KEY


def test_blank_values_are_treated_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    """A copied .env.example with empty values falls back to the defaults."""
    settings = load_settings(
        monkeypatch,
        {"DATABASE_URL": "", "EVALUATOR_MODEL": "", "ELASTICSEARCH_URL": ""},
    )

    assert settings.database_url is None
    assert settings.evaluator_model is None
    assert settings.elasticsearch_url == "http://localhost:9200"


def test_dotenv_file_is_loaded_and_environment_takes_precedence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Values come from the file, but a real variable wins over the file."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "ELASTICSEARCH_INDEX=from_file\n"
        "ELASTICSEARCH_URL=http://file:9200\n"
        "DATABASE_URL=\n"
        "UNRELATED_KEY=ignored\n"
    )
    monkeypatch.setenv("ELASTICSEARCH_URL", "http://env:9200")

    settings = Settings(_env_file=env_file)

    assert settings.elasticsearch_index == "from_file"
    assert settings.elasticsearch_url == "http://env:9200"
    assert settings.database_url is None


@pytest.mark.parametrize(
    ("env", "expected_message"),
    [
        (
            {"CANDIDATE_POOL_MIN": "50", "CANDIDATE_POOL_MAX": "20"},
            "CANDIDATE_POOL_MIN must not be greater than CANDIDATE_POOL_MAX",
        ),
        ({"CANDIDATE_POOL_MIN": "0"}, "candidate_pool_min"),
        ({"CANDIDATE_POOL_MAX": "0"}, "candidate_pool_max"),
        (
            {"SIMILAR_SEED_COUNT_AT_MIN_VARIABILITY": "-1"},
            "similar_seed_count_at_min_variability",
        ),
        (
            {"SIMILAR_SEED_COUNT_AT_MAX_VARIABILITY": "-1"},
            "similar_seed_count_at_max_variability",
        ),
        (
            {
                "SIMILAR_SEED_COUNT_AT_MIN_VARIABILITY": "4",
                "SIMILAR_SEED_COUNT_AT_MAX_VARIABILITY": "3",
            },
            "SIMILAR_SEED_COUNT_AT_MIN_VARIABILITY must not be greater than "
            "SIMILAR_SEED_COUNT_AT_MAX_VARIABILITY",
        ),
        ({"SIMILAR_SONGS_PER_SEED": "0"}, "similar_songs_per_seed"),
        ({"REVISION_LIMIT": "2"}, "revision_limit"),
        ({"REVISION_LIMIT": "-1"}, "revision_limit"),
        ({"REVISION_MATCH_MIN_DIMENSION": "-0.1"}, "revision_match_min_dimension"),
        ({"REVISION_MATCH_MIN_DIMENSION": "nan"}, "revision_match_min_dimension"),
        (
            {"REVISION_MATCH_MIN_DIMENSION": "0.5"},
            "REVISION_MATCH_MIN_DIMENSION must not be greater than MATCH_MIN_DIMENSION",
        ),
        (
            {"MATCH_MIN_DIMENSION": "0.2"},
            "REVISION_MATCH_MIN_DIMENSION must not be greater than MATCH_MIN_DIMENSION",
        ),
        ({"REVISION_CANDIDATES_PER_SONG": "0.9"}, "revision_candidates_per_song"),
        ({"REVISION_CANDIDATES_PER_SONG": "nan"}, "revision_candidates_per_song"),
        (
            {"REVISION_CANDIDATES_PER_SONG": "1.2"},
            "REVISION_CANDIDATES_PER_SONG must not be less than "
            "EVALUATOR_CANDIDATES_PER_SONG",
        ),
        (
            {"EVALUATOR_CANDIDATES_PER_SONG": "4"},
            "REVISION_CANDIDATES_PER_SONG must not be less than "
            "EVALUATOR_CANDIDATES_PER_SONG",
        ),
        (
            {"REQUEST_SONG_COUNT_MIN": "30", "REQUEST_SONG_COUNT_MAX": "10"},
            "REQUEST_SONG_COUNT_MIN must not be greater than REQUEST_SONG_COUNT_MAX",
        ),
        (
            {"REQUEST_VARIABILITY_MIN": "0.8", "REQUEST_VARIABILITY_MAX": "0.2"},
            "REQUEST_VARIABILITY_MIN must not be greater than REQUEST_VARIABILITY_MAX",
        ),
        (
            {"REQUEST_VARIABILITY_DEFAULT": "1.5"},
            "REQUEST_VARIABILITY_DEFAULT must be between",
        ),
        ({"REQUEST_VARIABILITY_DEFAULT": "nan"}, "request_variability_default"),
        ({"REQUEST_SONG_COUNT_MIN": "0"}, "request_song_count_min"),
        ({"REQUEST_SONG_COUNT_MAX": "0"}, "request_song_count_max"),
        ({"REQUEST_TEXT_MAX_LENGTH": "0"}, "request_text_max_length"),
        ({"REQUEST_LIST_MAX_ITEMS": "0"}, "request_list_max_items"),
        ({"PASSAGE_MAX_COUNT": "0"}, "passage_max_count"),
        ({"PASSAGE_MAX_LENGTH": "0"}, "passage_max_length"),
        ({"PREFERRED_ARTIST_BOOST": "0"}, "preferred_artist_boost"),
        ({"PREFERRED_ARTIST_BOOST": "nan"}, "preferred_artist_boost"),
        (
            {"SEMANTIC_PREFERRED_ARTIST_BOOST": "0"},
            "semantic_preferred_artist_boost",
        ),
        (
            {"SEMANTIC_PREFERRED_ARTIST_BOOST": "nan"},
            "semantic_preferred_artist_boost",
        ),
        ({"RRF_K": "0"}, "rrf_k"),
        ({"HYBRID_TEXT_WEIGHT": "0"}, "hybrid_text_weight"),
        ({"HYBRID_VECTOR_WEIGHT": "-1"}, "hybrid_vector_weight"),
        ({"HYBRID_VECTOR_WEIGHT": "nan"}, "hybrid_vector_weight"),
        ({"VECTOR_HUBNESS_PENALTY": "-0.1"}, "vector_hubness_penalty"),
        ({"VECTOR_HUBNESS_PENALTY": "nan"}, "vector_hubness_penalty"),
        ({"HUBNESS_NEIGHBOURS": "0"}, "hubness_neighbours"),
        ({"EMBEDDING_MAX_WAIT_SECONDS": "0"}, "embedding_max_wait_seconds"),
        ({"EMBEDDING_MAX_WAIT_SECONDS": "nan"}, "embedding_max_wait_seconds"),
        ({"EMBEDDING_TIMEOUT_SECONDS": "0"}, "embedding_timeout_seconds"),
        ({"EMBEDDING_TIMEOUT_SECONDS": "nan"}, "embedding_timeout_seconds"),
        ({"OPENAI_BASE_URL": "  "}, "openai_base_url"),
        ({"QUERY_PLAN_MAX_COUNT": "0"}, "query_plan_max_count"),
        (
            {"ASSOCIATIVE_QUERY_COUNT_AT_MIN_VARIABILITY": "-1"},
            "associative_query_count_at_min_variability",
        ),
        (
            {"ASSOCIATIVE_QUERY_COUNT_AT_MAX_VARIABILITY": "-1"},
            "associative_query_count_at_max_variability",
        ),
        (
            {
                "ASSOCIATIVE_QUERY_COUNT_AT_MIN_VARIABILITY": "4",
                "ASSOCIATIVE_QUERY_COUNT_AT_MAX_VARIABILITY": "3",
            },
            "ASSOCIATIVE_QUERY_COUNT_AT_MIN_VARIABILITY must not be greater than "
            "ASSOCIATIVE_QUERY_COUNT_AT_MAX_VARIABILITY",
        ),
        (
            {"QUERY_PLAN_MAX_COUNT": "3"},
            "ASSOCIATIVE_QUERY_COUNT_AT_MAX_VARIABILITY must not be greater than "
            "QUERY_PLAN_MAX_COUNT",
        ),
        ({"QUERY_PLAN_TEXT_MAX_LENGTH": "0"}, "query_plan_text_max_length"),
        ({"QUERY_REWRITER_MODEL": "  "}, "query_rewriter_model"),
        ({"QUERY_REWRITER_TIMEOUT_SECONDS": "0"}, "query_rewriter_timeout_seconds"),
        (
            {"QUERY_REWRITER_TIMEOUT_SECONDS": "nan"},
            "query_rewriter_timeout_seconds",
        ),
        ({"QUERY_GUARD_ALLOW_THRESHOLD": "1.1"}, "query_guard_allow_threshold"),
        ({"QUERY_GUARD_ALLOW_THRESHOLD": "-0.1"}, "query_guard_allow_threshold"),
        ({"QUERY_GUARD_ALLOW_THRESHOLD": "nan"}, "query_guard_allow_threshold"),
        ({"MATCH_MIN_QUALIFICATION": "1.1"}, "match_min_qualification"),
        ({"MATCH_MIN_QUALIFICATION": "-0.1"}, "match_min_qualification"),
        ({"MATCH_MIN_QUALIFICATION": "nan"}, "match_min_qualification"),
        ({"MATCH_MIN_DIMENSION": "1.1"}, "match_min_dimension"),
        ({"MATCH_MIN_DIMENSION": "-0.1"}, "match_min_dimension"),
        ({"MATCH_MIN_DIMENSION": "nan"}, "match_min_dimension"),
        (
            {"MATCH_MIN_THEME_AT_MAX_VARIABILITY": "-0.1"},
            "match_min_theme_at_max_variability",
        ),
        (
            {"MATCH_MIN_THEME_AT_MAX_VARIABILITY": "nan"},
            "match_min_theme_at_max_variability",
        ),
        (
            {"MATCH_MIN_DIMENSION": "0.3", "MATCH_MIN_THEME_AT_MAX_VARIABILITY": "0.4"},
            "MATCH_MIN_THEME_AT_MAX_VARIABILITY must not be greater than "
            "MATCH_MIN_DIMENSION",
        ),
        (
            {"RANKING_WEIGHT_THEME_AT_MIN_VARIABILITY": "0"},
            "ranking_weight_theme_at_min_variability",
        ),
        (
            {"RANKING_WEIGHT_THEME_AT_MAX_VARIABILITY": "0"},
            "ranking_weight_theme_at_max_variability",
        ),
        (
            {"RANKING_WEIGHT_MOOD_AT_MIN_VARIABILITY": "-0.1"},
            "ranking_weight_mood_at_min_variability",
        ),
        (
            {"RANKING_WEIGHT_SCENARIO_AT_MAX_VARIABILITY": "-1"},
            "ranking_weight_scenario_at_max_variability",
        ),
        (
            {"RANKING_WEIGHT_MOOD_AT_MAX_VARIABILITY": "nan"},
            "ranking_weight_mood_at_max_variability",
        ),
        (
            {"RANKING_WEIGHT_THEME_AT_MIN_VARIABILITY": "inf"},
            "ranking_weight_theme_at_min_variability",
        ),
        ({"PLAYLIST_ARTIST_MAX_SHARE": "0"}, "playlist_artist_max_share"),
        ({"PLAYLIST_ARTIST_MAX_SHARE": "1.1"}, "playlist_artist_max_share"),
        ({"PLAYLIST_ARTIST_MAX_SHARE": "nan"}, "playlist_artist_max_share"),
        (
            {"PLAYLIST_ARTIST_REPEAT_PENALTY_AT_MIN_VARIABILITY": "-0.1"},
            "playlist_artist_repeat_penalty_at_min_variability",
        ),
        (
            {"PLAYLIST_ARTIST_REPEAT_PENALTY_AT_MAX_VARIABILITY": "-0.1"},
            "playlist_artist_repeat_penalty_at_max_variability",
        ),
        (
            {"PLAYLIST_ARTIST_REPEAT_PENALTY_AT_MAX_VARIABILITY": "nan"},
            "playlist_artist_repeat_penalty_at_max_variability",
        ),
        ({"ELASTICSEARCH_INDEX": "   "}, "elasticsearch_index"),
        ({"APP_ENV": "staging"}, "app_env"),
        ({"EVALUATOR_TIMEOUT_SECONDS": "0"}, "evaluator_timeout_seconds"),
        ({"EVALUATOR_TIMEOUT_SECONDS": "nan"}, "evaluator_timeout_seconds"),
        ({"EVALUATOR_MAX_ATTEMPTS": "0"}, "evaluator_max_attempts"),
        ({"EVALUATOR_BACKOFF_SECONDS": "-1"}, "evaluator_backoff_seconds"),
        ({"EVALUATOR_BACKOFF_SECONDS": "nan"}, "evaluator_backoff_seconds"),
        ({"EVALUATOR_CANDIDATES_PER_SONG": "0.9"}, "evaluator_candidates_per_song"),
        ({"EVALUATOR_CANDIDATES_PER_SONG": "0"}, "evaluator_candidates_per_song"),
        ({"EVALUATOR_CANDIDATES_PER_SONG": "nan"}, "evaluator_candidates_per_song"),
        ({"EVALUATOR_CANDIDATES_MIN": "0"}, "evaluator_candidates_min"),
        (
            {"EVALUATOR_MAX_CONSECUTIVE_FAILURES": "0"},
            "evaluator_max_consecutive_failures",
        ),
        ({"EVALUATOR_MAX_WORKERS": "0"}, "evaluator_max_workers"),
        ({"DECIDER_URL": "  "}, "decider_url"),
        ({"DECIDER_API": "openai"}, "decider_api"),
    ],
)
def test_invalid_values_are_rejected(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str], expected_message: str
) -> None:
    """Out-of-range, blank and unknown values fail with the offending name."""
    with pytest.raises(ValidationError, match=expected_message):
        load_settings(monkeypatch, dict(env))


@pytest.mark.parametrize("app_env", ["development", "test"])
def test_production_requirements_do_not_apply_elsewhere(
    monkeypatch: pytest.MonkeyPatch, app_env: str
) -> None:
    """Non-production environments start with nothing but defaults."""
    settings = load_settings(monkeypatch, {"APP_ENV": app_env})

    assert settings.app_env is AppEnvironment(app_env)
    assert settings.database_url is None


def test_production_loads_when_every_required_value_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fully specified production environment is accepted."""
    settings = load_settings(monkeypatch, dict(PRODUCTION_ENV))

    assert settings.app_env is AppEnvironment.PRODUCTION
    assert settings.elasticsearch_url == "http://es.internal:9200"


@pytest.mark.parametrize(
    ("change", "expected_message"),
    [
        ({"DATABASE_URL": None}, "DATABASE_URL is required"),
        ({"ELASTICSEARCH_URL": None}, "ELASTICSEARCH_URL must be set explicitly"),
        ({"GEMINI_API_KEY": None}, "GEMINI_API_KEY is required"),
        ({"EMBEDDING_MODEL": None}, "EMBEDDING_MODEL is required"),
        ({"DECIDER_URL": None}, "DECIDER_URL must be set explicitly"),
    ],
)
def test_production_rejects_each_missing_requirement(
    monkeypatch: pytest.MonkeyPatch,
    change: dict[str, str | None],
    expected_message: str,
) -> None:
    """Breaking any single production rule produces a message naming it."""
    env: dict[str, str | None] = {**PRODUCTION_ENV, **change}

    with pytest.raises(ValidationError, match=expected_message):
        load_settings(monkeypatch, env)


def test_production_does_not_need_a_rewriter_model_while_rewriting_is_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model is only required once query rewriting is turned on."""
    settings = load_settings(monkeypatch, dict(PRODUCTION_ENV))

    assert settings.query_rewriting_enabled is False
    assert settings.query_rewriter_model is None


def test_production_with_rewriting_on_needs_a_rewriter_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Turning rewriting on without a model is rejected by name."""
    env: dict[str, str | None] = {**PRODUCTION_ENV, "QUERY_REWRITING_ENABLED": "true"}

    with pytest.raises(
        ValidationError,
        match="QUERY_REWRITER_MODEL is required while QUERY_REWRITING_ENABLED is true",
    ):
        load_settings(monkeypatch, env)

    settings = load_settings(
        monkeypatch, {**env, "QUERY_REWRITER_MODEL": "rewriter-model"}
    )
    assert settings.query_rewriting_enabled is True
    assert settings.query_rewriter_model == "rewriter-model"


def test_production_error_reports_every_problem_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An operator sees all missing production values in a single error."""
    with pytest.raises(ValidationError) as error:
        load_settings(
            monkeypatch,
            {"APP_ENV": "production", "QUERY_REWRITING_ENABLED": "true"},
        )

    message = str(error.value)
    assert "Invalid production configuration" in message
    for name in (
        "DATABASE_URL",
        "ELASTICSEARCH_URL",
        "DECIDER_URL",
        "GEMINI_API_KEY",
        "QUERY_REWRITER_MODEL",
    ):
        assert name in message


def test_explicit_default_elasticsearch_url_counts_as_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Choosing localhost on purpose is allowed; only silently defaulting is not."""
    env: dict[str, str | None] = {
        **PRODUCTION_ENV,
        "ELASTICSEARCH_URL": "http://localhost:9200",
    }

    settings = load_settings(monkeypatch, env)

    assert settings.elasticsearch_url == "http://localhost:9200"


def test_production_requirements_can_be_satisfied_by_the_dotenv_file(
    tmp_path: Path,
) -> None:
    """Values supplied through .env count as set for the production checks."""
    env_file = tmp_path / ".env"
    env_file.write_text("".join(f"{k}={v}\n" for k, v in PRODUCTION_ENV.items()))

    settings = Settings(_env_file=env_file)

    assert settings.app_env is AppEnvironment.PRODUCTION


def test_secrets_are_masked_in_every_representation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Printing, logging or serialising settings never reveals a secret."""
    settings = load_settings(
        monkeypatch,
        {
            "DATABASE_URL": DATABASE_URL,
            "GEMINI_API_KEY": GEMINI_API_KEY,
            "DECIDER_API_KEY": DECIDER_API_KEY,
        },
    )

    for rendered in (
        repr(settings),
        str(settings),
        f"{settings}",
        str(settings.model_dump()),
        settings.model_dump_json(),
    ):
        assert DATABASE_PASSWORD not in rendered
        assert DATABASE_URL not in rendered
        assert GEMINI_API_KEY not in rendered
        assert DECIDER_API_KEY not in rendered


@pytest.mark.parametrize(
    "env",
    [
        {"CANDIDATE_POOL_MIN": "0"},
        {"APP_ENV": "production"},
    ],
    ids=["field-validation-error", "production-error"],
)
def test_validation_errors_do_not_echo_secrets(
    monkeypatch: pytest.MonkeyPatch, env: dict[str, str]
) -> None:
    """A failing configuration reports names and reasons, never secret values."""
    secrets = {
        "DATABASE_URL": DATABASE_URL,
        "GEMINI_API_KEY": GEMINI_API_KEY,
        "DECIDER_API_KEY": DECIDER_API_KEY,
    }

    with pytest.raises(ValidationError) as error:
        load_settings(monkeypatch, {**secrets, **env})

    message = str(error.value)
    assert DATABASE_PASSWORD not in message
    assert DATABASE_URL not in message
    assert GEMINI_API_KEY not in message
    assert DECIDER_API_KEY not in message


def parse_env_example() -> dict[str, str]:
    """Read ``.env.example`` into a mapping of variable names to values."""
    entries: dict[str, str] = {}
    for line in ENV_EXAMPLE.read_text().splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            name, _, value = stripped.partition("=")
            entries[name] = value
    return entries


def parse_config_toml() -> dict[str, object]:
    """Read the committed ``config.toml`` into a mapping of setting names to values."""
    return tomllib.loads(CONFIG_TOML.read_text(encoding="utf-8"))


def write_config_toml(directory: Path, **overrides: object) -> None:
    """Write a complete ``config.toml`` into ``directory``.

    Args:
        directory: Where the file is created.
        overrides: Keys that replace, or add to, the committed file's values.
    """
    values = parse_config_toml() | overrides
    lines = [f"{key} = {json.dumps(value)}" for key, value in values.items()]
    (directory / "config.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_every_setting_is_in_exactly_one_of_env_example_and_config_toml() -> None:
    """Adding a setting without placing it in one of the two files fails here."""
    in_env_example = {name.lower() for name in parse_env_example()}
    in_config_toml = set(parse_config_toml())

    assert in_env_example | in_config_toml == set(Settings.model_fields)
    assert in_env_example & in_config_toml == set()


def test_config_toml_contains_no_secret_settings() -> None:
    """Secrets belong in .env; the committed config file must not name them."""
    secret_fields = {
        name
        for name, field in Settings.model_fields.items()
        if "SecretStr" in str(field.annotation)
    }

    assert secret_fields
    assert secret_fields.isdisjoint(parse_config_toml())


def test_config_toml_values_are_loaded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Values in config.toml reach the settings."""
    write_config_toml(
        tmp_path, request_song_count_max=25, elasticsearch_index="songs_v2"
    )
    monkeypatch.chdir(tmp_path)

    settings = Settings(_env_file=None)

    assert settings.request_song_count_max == 25
    assert settings.elasticsearch_index == "songs_v2"
    assert settings.candidate_pool_max == 100


def test_dotenv_and_environment_override_config_toml(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Priority is the environment, then .env, then config.toml."""
    write_config_toml(tmp_path, request_song_count_max=25)
    env_file = tmp_path / ".env"
    env_file.write_text("REQUEST_SONG_COUNT_MAX=40\n")
    monkeypatch.chdir(tmp_path)

    assert Settings(_env_file=None).request_song_count_max == 25
    assert Settings(_env_file=env_file).request_song_count_max == 40

    monkeypatch.setenv("REQUEST_SONG_COUNT_MAX", "30")
    assert Settings(_env_file=env_file).request_song_count_max == 30


def test_missing_config_toml_names_every_setting_it_supplies(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Without the file, exactly the settings it owns are reported as missing."""
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValidationError) as excinfo:
        Settings(_env_file=None)

    missing = {
        error["loc"][0]
        for error in excinfo.value.errors()
        if error["type"] == "missing"
    }
    assert missing == set(parse_config_toml())


@pytest.mark.parametrize(
    ("overrides", "expected_message"),
    [
        (
            {"request_song_count_min": 60},
            "REQUEST_SONG_COUNT_MIN must not be greater than REQUEST_SONG_COUNT_MAX",
        ),
        ({"request_text_max_length": 0}, "request_text_max_length"),
        (
            {"associative_query_count_at_max_variability": 9},
            "ASSOCIATIVE_QUERY_COUNT_AT_MAX_VARIABILITY must not be greater than "
            "QUERY_PLAN_MAX_COUNT",
        ),
        ({"embedding_dimensions": 127}, "embedding_dimensions"),
        ({"embedding_dimensions": 3073}, "embedding_dimensions"),
        ({"embedding_batch_size": 0}, "embedding_batch_size"),
        ({"embedding_max_attempts": 0}, "embedding_max_attempts"),
        ({"embedding_retry_wait_seconds": 0}, "embedding_retry_wait_seconds"),
        ({"revision_limit": 2}, "revision_limit"),
        ({"elasticsearch_index": "  "}, "elasticsearch_index"),
        ({"form_variability_levels": []}, "form_variability_levels"),
        (
            {"form_variability_levels": [0.5, 0.3]},
            "FORM_VARIABILITY_LEVELS must be ascending",
        ),
        (
            {"form_variability_levels": [0.5, 0.5]},
            "FORM_VARIABILITY_LEVELS must be ascending",
        ),
        (
            {"form_variability_levels": [0.5, 1.5]},
            "FORM_VARIABILITY_LEVELS must be ascending and lie between",
        ),
    ],
)
def test_config_toml_values_are_validated(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    overrides: dict[str, object],
    expected_message: str,
) -> None:
    """A bad value in config.toml fails like the same value in the environment."""
    write_config_toml(tmp_path, **overrides)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ValidationError, match=expected_message):
        Settings(_env_file=None)


def test_env_example_contains_no_secret_values() -> None:
    """Secret fields are blank in the committed example file."""
    entries = parse_env_example()
    secret_names = {
        name.upper()
        for name, field in Settings.model_fields.items()
        if "SecretStr" in str(field.annotation)
    }

    assert secret_names == {
        "DATABASE_URL",
        "GEMINI_API_KEY",
        "DECIDER_API_KEY",
        "OPENAI_API_KEY",
    }
    for name in secret_names:
        assert entries[name] == ""


def test_env_example_loads_to_the_same_values_as_the_defaults() -> None:
    """Copying .env.example unchanged must not alter the application's behaviour."""
    from_example = Settings(_env_file=ENV_EXAMPLE)

    assert from_example.model_dump() == Settings(_env_file=None).model_dump()
