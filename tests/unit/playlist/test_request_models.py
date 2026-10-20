"""Tests for the playlist request model.

The request limits come from ``Settings``, so every test supplies one as the
validation context. Most use the documented defaults (1 to 50 songs, variability
0 to 1); the last group uses deliberately different limits to show that the
validators read them from the settings. Validation errors are asserted on their
``loc`` and ``msg`` so that the friendly wording a person sees is pinned down.
"""

import pytest
from pydantic import ValidationError
from pydantic_core import ErrorDetails

from pop_can.config import Settings
from pop_can.playlist import PlaylistRequest


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove every settings variable so tests see only the defaults they build."""
    for field_name in Settings.model_fields:
        monkeypatch.delenv(field_name.upper(), raising=False)


@pytest.fixture
def settings() -> Settings:
    """Settings with every limit at its default."""
    return Settings(_env_file=None)


@pytest.fixture
def tight_settings() -> Settings:
    """Settings whose request limits all differ from the defaults."""
    return Settings(
        _env_file=None,
        request_song_count_min=2,
        request_song_count_max=8,
        request_variability_min=0.2,
        request_variability_max=0.8,
        request_variability_default=0.4,
        form_variability_levels=[0.2, 0.5, 0.8],
        request_text_max_length=10,
        request_list_max_items=3,
    )


@pytest.fixture(
    params=[
        ("mood", "mood"),
        ("preferred_artists", "preferred artists"),
        ("avoid_artists", "avoid artists"),
        ("avoid_terms", "avoid terms"),
    ],
    ids=["mood", "preferred_artists", "avoid_artists", "avoid_terms"],
)
def list_field(request: pytest.FixtureRequest) -> tuple[str, str]:
    """Each list field of the request with the label its messages use."""
    return request.param


def request_with(settings: Settings, **overrides: object) -> PlaylistRequest:
    """Build a request from a minimal valid base plus ``overrides``.

    Args:
        settings: Settings that supply the request limits.
        overrides: Fields that replace or extend the base.

    Returns:
        The validated request.
    """
    fields = {"theme": "new start", "song_count": 5} | overrides
    return PlaylistRequest.model_validate(fields, context=settings)


def errors_for(settings: Settings, **overrides: object) -> list[ErrorDetails]:
    """Build a request that is expected to be rejected.

    Args:
        settings: Settings that supply the request limits.
        overrides: Fields that replace or extend the minimal valid base.

    Returns:
        The validation errors.
    """
    with pytest.raises(ValidationError) as excinfo:
        request_with(settings, **overrides)
    return excinfo.value.errors()


def only_error(settings: Settings, **overrides: object) -> ErrorDetails:
    """Build a request that is expected to fail with exactly one error.

    Args:
        settings: Settings that supply the request limits.
        overrides: Fields that replace or extend the minimal valid base.

    Returns:
        The single validation error.
    """
    errors = errors_for(settings, **overrides)
    assert len(errors) == 1
    return errors[0]


def test_scope_example_request_is_accepted(settings: Settings) -> None:
    """The normalized request from the project scope validates unchanged."""
    request = PlaylistRequest.model_validate(
        {
            "theme": "starting over",
            "mood": ["hopeful", "slightly melancholic"],
            "scenario": "late-night driving",
            "song_count": 12,
            "preferred_artists": ["Coldplay", "Radiohead"],
            "avoid_artists": [],
            "variability": 0.7,
        },
        context=settings,
    )

    assert request.theme == "starting over"
    assert request.mood == ["hopeful", "slightly melancholic"]
    assert request.scenario == "late-night driving"
    assert request.song_count == 12
    assert request.preferred_artists == ["Coldplay", "Radiohead"]
    assert request.avoid_artists == []
    assert request.avoid_terms == []
    assert request.variability == 0.7


def test_only_theme_and_song_count_are_required(settings: Settings) -> None:
    """Everything else falls back to an empty or configured default."""
    request = request_with(settings)

    assert request.mood == []
    assert request.scenario is None
    assert request.preferred_artists == []
    assert request.avoid_artists == []
    assert request.avoid_terms == []
    assert request.variability == settings.request_variability_default


@pytest.mark.parametrize("theme", ["", "   ", "\n\t"])
def test_blank_theme_is_rejected_with_a_friendly_message(
    settings: Settings, theme: str
) -> None:
    """A theme with no visible characters asks the person to enter one."""
    error = only_error(settings, theme=theme)

    assert error["loc"] == ("theme",)
    assert error["msg"] == "Please enter a theme for your playlist."


def test_missing_theme_is_rejected(settings: Settings) -> None:
    """A request without a theme field is rejected."""
    with pytest.raises(ValidationError) as excinfo:
        PlaylistRequest.model_validate({"song_count": 5}, context=settings)

    (error,) = excinfo.value.errors()
    assert error["loc"] == ("theme",)
    assert error["type"] == "missing"


def test_theme_is_stripped(settings: Settings) -> None:
    """Whitespace around a real theme is removed."""
    assert request_with(settings, theme="  starting over \n").theme == "starting over"


def test_theme_length_limit(settings: Settings) -> None:
    """A theme of exactly the limit is accepted and one more is not."""
    limit = settings.request_text_max_length
    assert request_with(settings, theme="x" * limit).theme == "x" * limit

    error = only_error(settings, theme="x" * (limit + 1))

    assert error["loc"] == ("theme",)
    assert error["msg"] == f"The theme must be at most {limit} characters."


@pytest.mark.parametrize("song_count", [0, -1, 51])
def test_song_count_outside_range_is_rejected(
    settings: Settings, song_count: int
) -> None:
    """Counts below 1 or above 50 are rejected."""
    error = only_error(settings, song_count=song_count)

    assert error["loc"] == ("song_count",)
    assert error["msg"] == "Song count must be between 1 and 50."


@pytest.mark.parametrize("song_count", [1, 50])
def test_song_count_limits_are_accepted(settings: Settings, song_count: int) -> None:
    """The smallest and largest allowed counts are valid."""
    assert request_with(settings, song_count=song_count).song_count == song_count


@pytest.mark.parametrize("song_count", [12.5, "abc", None])
def test_song_count_that_is_not_a_whole_number_is_rejected(
    settings: Settings, song_count: object
) -> None:
    """Fractions, text and null are not valid counts."""
    error = only_error(settings, song_count=song_count)

    assert error["loc"] == ("song_count",)


@pytest.mark.parametrize("variability", [-0.1, 1.1, float("nan"), float("inf")])
def test_variability_outside_range_is_rejected(
    settings: Settings, variability: float
) -> None:
    """Values outside 0 to 1, and non-finite values, are rejected."""
    error = only_error(settings, variability=variability)

    assert error["loc"] == ("variability",)
    assert error["msg"] == "Variability must be between 0 and 1."


@pytest.mark.parametrize("variability", [0, 0.0, 0.7, 1, 1.0])
def test_variability_within_range_is_accepted(
    settings: Settings, variability: float
) -> None:
    """Both ends of the range and values between them are valid."""
    assert request_with(settings, variability=variability).variability == variability


def test_variability_that_is_not_a_number_is_rejected(settings: Settings) -> None:
    """Text is not a valid variability."""
    error = only_error(settings, variability="abc")

    assert error["loc"] == ("variability",)


@pytest.mark.parametrize("scenario", ["", "  ", None])
def test_blank_scenario_becomes_none(settings: Settings, scenario: str | None) -> None:
    """An empty form field means no scenario."""
    assert request_with(settings, scenario=scenario).scenario is None


def test_scenario_is_stripped_and_length_limited(settings: Settings) -> None:
    """Scenario text is trimmed and capped at the text limit."""
    limit = settings.request_text_max_length
    assert request_with(settings, scenario=" studying ").scenario == "studying"

    error = only_error(settings, scenario="x" * (limit + 1))

    assert error["loc"] == ("scenario",)
    assert error["msg"] == f"The scenario must be at most {limit} characters."


def test_list_entries_are_stripped_deduplicated_and_unblanked(
    settings: Settings, list_field: tuple[str, str]
) -> None:
    """Blank entries go, repeats ignoring case collapse, first spelling wins."""
    field, _ = list_field
    request = request_with(
        settings, **{field: ["  Coldplay ", "", "   ", "coldplay", "Radiohead"]}
    )

    assert getattr(request, field) == ["Coldplay", "Radiohead"]


def test_list_size_limit(settings: Settings, list_field: tuple[str, str]) -> None:
    """A list of exactly the limit is accepted and one more is not."""
    field, label = list_field
    limit = settings.request_list_max_items
    at_limit = [f"item {number}" for number in range(limit)]
    assert getattr(request_with(settings, **{field: at_limit}), field) == at_limit

    error = only_error(settings, **{field: [*at_limit, "one too many"]})

    assert error["loc"] == (field,)
    assert error["msg"] == f"Please enter at most {limit} items for {label}."


def test_repeated_entries_do_not_count_towards_the_list_limit(
    settings: Settings,
) -> None:
    """Only distinct entries are counted against the limit."""
    repeats = ["calm"] * (settings.request_list_max_items * 2)

    assert request_with(settings, mood=repeats).mood == ["calm"]


def test_list_entry_length_limit(
    settings: Settings, list_field: tuple[str, str]
) -> None:
    """An over-long entry is rejected and names the field it belongs to."""
    field, label = list_field
    limit = settings.request_text_max_length

    error = only_error(settings, **{field: ["x" * (limit + 1)]})

    assert error["loc"] == (field,)
    assert error["msg"] == f"Each entry in {label} must be at most {limit} characters."


def test_artist_cannot_be_both_preferred_and_avoided(settings: Settings) -> None:
    """The same artist in both lists is rejected, ignoring case."""
    error = only_error(
        settings, preferred_artists=["Coldplay"], avoid_artists=["coldplay"]
    )

    assert error["loc"] == ("avoid_artists",)
    assert error["msg"] == (
        "coldplay cannot be both a preferred artist and an avoided artist."
    )


def test_different_preferred_and_avoided_artists_are_accepted(
    settings: Settings,
) -> None:
    """Preferred and avoided artists may coexist when they differ."""
    request = request_with(
        settings, preferred_artists=["Coldplay"], avoid_artists=["Oasis"]
    )

    assert request.preferred_artists == ["Coldplay"]
    assert request.avoid_artists == ["Oasis"]


def test_unknown_field_is_rejected(settings: Settings) -> None:
    """A misspelled field name is an error rather than silently ignored."""
    error = only_error(settings, songs=10)

    assert error["loc"] == ("songs",)
    assert error["type"] == "extra_forbidden"


def test_every_problem_is_reported_at_once(settings: Settings) -> None:
    """A form with several mistakes shows all of them, not just the first."""
    errors = errors_for(settings, theme="  ", song_count=0, variability=2)

    assert {error["loc"] for error in errors} == {
        ("theme",),
        ("song_count",),
        ("variability",),
    }


def test_json_round_trip_preserves_the_request(settings: Settings) -> None:
    """Serializing to JSON and validating it again gives an equal request."""
    request = request_with(
        settings,
        mood=["hopeful"],
        scenario="late-night driving",
        preferred_artists=["Coldplay"],
        avoid_artists=["Oasis"],
        avoid_terms=["lullaby"],
        variability=0.7,
    )

    restored = PlaylistRequest.model_validate_json(
        request.model_dump_json(), context=settings
    )

    assert restored == request


def test_json_without_variability_gets_the_default(settings: Settings) -> None:
    """The default is applied to JSON input as well as to Python dicts."""
    request = PlaylistRequest.model_validate_json(
        '{"theme": "starting over", "song_count": 5}', context=settings
    )

    assert request.variability == settings.request_variability_default


def test_null_variability_gets_the_default(settings: Settings) -> None:
    """An explicit null means the same as leaving variability out."""
    request = request_with(settings, variability=None)

    assert request.variability == settings.request_variability_default


def test_song_count_limits_come_from_settings(tight_settings: Settings) -> None:
    """The accepted song count range follows the configured limits."""
    assert request_with(tight_settings, song_count=2).song_count == 2
    assert request_with(tight_settings, song_count=8).song_count == 8

    for song_count in (1, 9):
        error = only_error(tight_settings, song_count=song_count)
        assert error["msg"] == "Song count must be between 2 and 8."


def test_variability_limits_and_default_come_from_settings(
    tight_settings: Settings,
) -> None:
    """The accepted variability range and its default follow the settings."""
    assert request_with(tight_settings).variability == 0.4
    assert request_with(tight_settings, variability=0.2).variability == 0.2
    assert request_with(tight_settings, variability=0.8).variability == 0.8

    for variability in (0.1, 0.9):
        error = only_error(tight_settings, variability=variability)
        assert error["msg"] == "Variability must be between 0.2 and 0.8."


def test_text_and_list_limits_come_from_settings(tight_settings: Settings) -> None:
    """Text length and list size limits follow the configured values."""
    assert request_with(tight_settings, theme="x" * 10).theme == "x" * 10
    theme_error = only_error(tight_settings, theme="x" * 11)
    assert theme_error["msg"] == "The theme must be at most 10 characters."

    assert request_with(tight_settings, mood=["a", "b", "c"]).mood == ["a", "b", "c"]
    list_error = only_error(tight_settings, mood=["a", "b", "c", "d"])
    assert list_error["msg"] == "Please enter at most 3 items for mood."


@pytest.mark.parametrize("context", [None, {"request_song_count_max": 50}])
def test_validation_without_settings_is_a_programming_error(
    context: object,
) -> None:
    """Missing or wrong validation context fails loudly, not as a user error."""
    with pytest.raises(TypeError, match="context=settings"):
        PlaylistRequest.model_validate(
            {"theme": "starting over", "song_count": 5}, context=context
        )
