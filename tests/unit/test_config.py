"""Tests for the typed application settings.

The repository root holds a real, git-ignored ``.env``. Every test therefore
builds ``Settings`` with ``_env_file=None`` (or an explicit temporary file) so
that nothing here depends on, or reads, a developer's local secrets.
"""

from pathlib import Path

import pytest
from pydantic import ValidationError

from pop_can.config import AppEnvironment, ModelProvider, Settings

ENV_EXAMPLE = Path(__file__).resolve().parents[2] / ".env.example"

DATABASE_PASSWORD = "s3cret-pw"
DATABASE_URL = f"postgresql://user:{DATABASE_PASSWORD}@db.internal:5432/cantopop"
GEMINI_API_KEY = "sk-test-123"

PRODUCTION_ENV = {
    "APP_ENV": "production",
    "DATABASE_URL": DATABASE_URL,
    "ELASTICSEARCH_URL": "http://es.internal:9200",
    "EVALUATOR_PROVIDER": "gemini",
    "COMPOSER_PROVIDER": "gemini",
    "GEMINI_API_KEY": GEMINI_API_KEY,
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
    """With nothing configured, every setting takes its documented default."""
    settings = Settings(_env_file=None)

    assert settings.app_env is AppEnvironment.DEVELOPMENT
    assert settings.database_url is None
    assert settings.elasticsearch_url == "http://localhost:9200"
    assert settings.elasticsearch_index == "lyrics"
    assert settings.evaluator_provider is ModelProvider.FAKE
    assert settings.evaluator_model is None
    assert settings.composer_provider is ModelProvider.FAKE
    assert settings.composer_model is None
    assert settings.gemini_api_key is None
    assert settings.candidate_pool_min == 30
    assert settings.candidate_pool_max == 100
    assert settings.revision_limit == 1
    assert settings.phoenix_collector_endpoint == "http://localhost:6006"


@pytest.mark.parametrize(
    ("variable", "value", "attribute", "expected"),
    [
        ("APP_ENV", "test", "app_env", AppEnvironment.TEST),
        ("ELASTICSEARCH_URL", "http://es:9200", "elasticsearch_url", "http://es:9200"),
        ("ELASTICSEARCH_INDEX", "songs", "elasticsearch_index", "songs"),
        ("EVALUATOR_PROVIDER", "gemini", "evaluator_provider", ModelProvider.GEMINI),
        ("EVALUATOR_MODEL", "eval-model", "evaluator_model", "eval-model"),
        ("COMPOSER_PROVIDER", "gemini", "composer_provider", ModelProvider.GEMINI),
        ("COMPOSER_MODEL", "compose-model", "composer_model", "compose-model"),
        ("CANDIDATE_POOL_MIN", "10", "candidate_pool_min", 10),
        ("CANDIDATE_POOL_MAX", "60", "candidate_pool_max", 60),
        ("REVISION_LIMIT", "0", "revision_limit", 0),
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
        {"DATABASE_URL": DATABASE_URL, "GEMINI_API_KEY": GEMINI_API_KEY},
    )

    assert settings.database_url is not None
    assert settings.database_url.get_secret_value() == DATABASE_URL
    assert settings.gemini_api_key is not None
    assert settings.gemini_api_key.get_secret_value() == GEMINI_API_KEY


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
        ({"REVISION_LIMIT": "2"}, "revision_limit"),
        ({"REVISION_LIMIT": "-1"}, "revision_limit"),
        ({"ELASTICSEARCH_INDEX": "   "}, "elasticsearch_index"),
        ({"APP_ENV": "staging"}, "app_env"),
        ({"EVALUATOR_PROVIDER": "unknown"}, "evaluator_provider"),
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
        ({"EVALUATOR_PROVIDER": "fake"}, "EVALUATOR_PROVIDER must not be 'fake'"),
        ({"COMPOSER_PROVIDER": "fake"}, "COMPOSER_PROVIDER must not be 'fake'"),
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


def test_production_error_reports_every_problem_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An operator sees all missing production values in a single error."""
    with pytest.raises(ValidationError) as error:
        load_settings(monkeypatch, {"APP_ENV": "production"})

    message = str(error.value)
    assert "Invalid production configuration" in message
    for name in (
        "DATABASE_URL",
        "ELASTICSEARCH_URL",
        "EVALUATOR_PROVIDER",
        "COMPOSER_PROVIDER",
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
        {"DATABASE_URL": DATABASE_URL, "GEMINI_API_KEY": GEMINI_API_KEY},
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
    secrets = {"DATABASE_URL": DATABASE_URL, "GEMINI_API_KEY": GEMINI_API_KEY}

    with pytest.raises(ValidationError) as error:
        load_settings(monkeypatch, {**secrets, **env})

    message = str(error.value)
    assert DATABASE_PASSWORD not in message
    assert DATABASE_URL not in message
    assert GEMINI_API_KEY not in message


def parse_env_example() -> dict[str, str]:
    """Read ``.env.example`` into a mapping of variable names to values."""
    entries: dict[str, str] = {}
    for line in ENV_EXAMPLE.read_text().splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            name, _, value = stripped.partition("=")
            entries[name] = value
    return entries


def test_env_example_names_every_setting() -> None:
    """Adding a setting without documenting it in .env.example fails here."""
    expected = {name.upper() for name in Settings.model_fields}

    assert set(parse_env_example()) == expected


def test_env_example_contains_no_secret_values() -> None:
    """Secret fields are blank in the committed example file."""
    entries = parse_env_example()
    secret_names = {
        name.upper()
        for name, field in Settings.model_fields.items()
        if "SecretStr" in str(field.annotation)
    }

    assert secret_names == {"DATABASE_URL", "GEMINI_API_KEY"}
    for name in secret_names:
        assert entries[name] == ""


def test_env_example_loads_to_the_same_values_as_the_defaults() -> None:
    """Copying .env.example unchanged must not alter the application's behaviour."""
    from_example = Settings(_env_file=ENV_EXAMPLE)

    assert from_example.model_dump() == Settings(_env_file=None).model_dump()
