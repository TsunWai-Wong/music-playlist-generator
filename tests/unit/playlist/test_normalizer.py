"""Tests for normalizing the playlist form into a ``PlaylistRequest``.

The normalizer needs ``Settings`` for the slider levels and the request limits,
so every test supplies one. The default settings give a five-position slider
(0.1, 0.3, 0.5, 0.7, 0.9); ``tight_settings`` has three levels to show that the
slider follows the configuration.
"""

import pytest
from pydantic import ValidationError

from pop_can.config import Settings
from pop_can.playlist import PlaylistFormInput, PlaylistRequest, normalize_form_input


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove every settings variable so tests see only the values they build."""
    for field_name in Settings.model_fields:
        monkeypatch.delenv(field_name.upper(), raising=False)


@pytest.fixture
def settings() -> Settings:
    """Settings as loaded from ``config.toml``."""
    return Settings(_env_file=None)


@pytest.fixture
def tight_settings() -> Settings:
    """Settings with a three-position slider over a narrower variability range."""
    return Settings(
        _env_file=None,
        request_variability_min=0.2,
        request_variability_max=0.8,
        request_variability_default=0.4,
        form_variability_levels=[0.2, 0.5, 0.8],
    )


def normalize(settings: Settings, **overrides: object) -> PlaylistRequest:
    """Normalize a minimal valid form plus ``overrides``.

    Args:
        settings: Settings that supply the slider levels and request limits.
        overrides: Form fields that replace or extend the base.

    Returns:
        The normalized request.
    """
    fields = {"theme": "new start", "song_count": 5} | overrides
    form = PlaylistFormInput.model_validate(fields)
    return normalize_form_input(form, settings)


def only_error(settings: Settings, **overrides: object) -> dict[str, object]:
    """Normalize a form that is expected to fail with exactly one error.

    Args:
        settings: Settings that supply the slider levels and request limits.
        overrides: Form fields that replace or extend the base.

    Returns:
        The single validation error.
    """
    with pytest.raises(ValidationError) as excinfo:
        normalize(settings, **overrides)
    (error,) = excinfo.value.errors()
    return dict(error)


def test_scope_example_normalizes_as_documented(settings: Settings) -> None:
    """The form version of the project-scope example gives the documented request."""
    request = normalize(
        settings,
        theme=" Starting  Over ",
        mood="Hopeful,  slightly Melancholic",
        scenario="Late-night driving",
        song_count=12,
        preferred_artists="Coldplay,  Radiohead, coldplay",
        variability=4,
    )

    assert request.model_dump(exclude={"avoid_terms"}) == {
        "theme": "starting over",
        "mood": ["hopeful", "slightly melancholic"],
        "scenario": "late-night driving",
        "song_count": 12,
        "preferred_artists": ["Coldplay", "Radiohead"],
        "avoid_artists": [],
        "variability": 0.7,
    }
    assert request.avoid_terms == []


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("calm,happy", ["calm", "happy"]),
        ("calm, happy", ["calm", "happy"]),
        ("  calm ,  , happy  ", ["calm", "happy"]),
        ("calm", ["calm"]),
        ("calm,Calm, CALM", ["calm"]),
        ("slightly   sad,slightly sad", ["slightly sad"]),
        (["Calm", " happy ", "", "calm"], ["calm", "happy"]),
        ("", []),
        ("   ", []),
        (",,,", []),
        ([], []),
        (None, []),
    ],
)
def test_descriptor_lists_are_split_lowercased_and_deduplicated(
    settings: Settings, value: object, expected: list[str]
) -> None:
    """Moods and avoid terms split on commas, lose blanks and repeats, and lowercase."""
    assert normalize(settings, mood=value).mood == expected
    assert normalize(settings, avoid_terms=value).avoid_terms == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("Coldplay,Radiohead", ["Coldplay", "Radiohead"]),
        ("  Coldplay ,  , Radiohead  ", ["Coldplay", "Radiohead"]),
        ("Coldplay, COLDPLAY, coldplay", ["Coldplay"]),
        ("Cold  play, cold play", ["Cold play"]),
        (["Tyler, The Creator", "tyler, the creator"], ["Tyler, The Creator"]),
        ("", []),
        (None, []),
    ],
)
def test_artist_lists_keep_their_case_and_the_first_spelling(
    settings: Settings, value: object, expected: list[str]
) -> None:
    """Artists split on commas and dedupe, but are not lowercased."""
    assert normalize(settings, preferred_artists=value).preferred_artists == expected
    assert normalize(settings, avoid_artists=value).avoid_artists == expected


@pytest.mark.parametrize("scenario", [None, "", "   "])
def test_blank_scenario_becomes_none(settings: Settings, scenario: str | None) -> None:
    """A missing or empty scenario is the same empty value."""
    assert normalize(settings, scenario=scenario).scenario is None


def test_theme_and_scenario_are_tidied_and_lowercased(settings: Settings) -> None:
    """Spacing is collapsed and case is dropped."""
    request = normalize(settings, theme=" Missing   Someone ", scenario=" Rainy  Night")

    assert request.theme == "missing someone"
    assert request.scenario == "rainy night"


def test_omitted_optional_fields_become_consistent_empty_values(
    settings: Settings,
) -> None:
    """Only the theme and song count are needed; the rest are empty or default."""
    request = normalize(settings)

    assert request.mood == []
    assert request.scenario is None
    assert request.preferred_artists == []
    assert request.avoid_artists == []
    assert request.avoid_terms == []
    assert request.variability == settings.request_variability_default


@pytest.mark.parametrize(
    ("position", "expected"),
    [(1, 0.1), (2, 0.3), (3, 0.5), (4, 0.7), (5, 0.9)],
)
def test_slider_position_maps_to_its_configured_level(
    settings: Settings, position: int, expected: float
) -> None:
    """Each slider position gives the variability listed in the settings."""
    assert normalize(settings, variability=position).variability == expected


def test_unmoved_slider_gets_the_default_variability(settings: Settings) -> None:
    """No slider position means the configured default."""
    assert normalize(settings, variability=None).variability == (
        settings.request_variability_default
    )


@pytest.mark.parametrize("position", [-1, 0, 6])
def test_slider_position_outside_the_levels_is_rejected(
    settings: Settings, position: int
) -> None:
    """Only whole numbers from 1 to 5 are valid with five levels."""
    error = only_error(settings, variability=position)

    assert error["loc"] == ("variability",)
    assert error["msg"] == "Variability must be a whole number from 1 to 5."


def test_slider_range_follows_the_settings(tight_settings: Settings) -> None:
    """With three levels the slider accepts 1 to 3 and maps them to those levels."""
    levels = [normalize(tight_settings, variability=p).variability for p in (1, 2, 3)]

    assert levels == [0.2, 0.5, 0.8]
    error = only_error(tight_settings, variability=4)
    assert error["msg"] == "Variability must be a whole number from 1 to 3."


@pytest.mark.parametrize("position", [3.5, "abc"])
def test_slider_position_that_is_not_a_whole_number_is_rejected(
    position: object,
) -> None:
    """The form model refuses fractions and text."""
    with pytest.raises(ValidationError) as excinfo:
        PlaylistFormInput.model_validate(
            {"theme": "new start", "song_count": 5, "variability": position}
        )

    (error,) = excinfo.value.errors()
    assert error["loc"] == ("variability",)


def test_request_rules_still_apply_after_normalizing(settings: Settings) -> None:
    """Mistakes that need the person's attention keep their friendly messages."""
    assert only_error(settings, theme="   ")["msg"] == (
        "Please enter a theme for your playlist."
    )
    assert only_error(settings, song_count=0)["msg"] == (
        "Song count must be between 1 and 50."
    )


def test_artist_preferred_and_avoided_is_caught_after_tidying(
    settings: Settings,
) -> None:
    """Spacing and case do not hide an artist who is in both lists."""
    error = only_error(
        settings, preferred_artists="Cold  play", avoid_artists=" cold play "
    )

    assert error["loc"] == ("avoid_artists",)


def test_normalizing_is_repeatable_and_leaves_the_form_unchanged(
    settings: Settings,
) -> None:
    """The same form gives equal requests, and a list in the form is not edited."""
    form = PlaylistFormInput(
        theme="Missing", song_count=5, mood=["Calm", "calm", "Happy"]
    )

    first = normalize_form_input(form, settings)
    second = normalize_form_input(form, settings)

    assert first == second
    assert first.mood == ["calm", "happy"]
    assert form.mood == ["Calm", "calm", "Happy"]


def test_form_input_parses_from_json_without_settings() -> None:
    """The form model needs no settings, so any layer can parse a posted body."""
    form = PlaylistFormInput.model_validate_json(
        '{"theme": "new start", "song_count": 5, "mood": "calm, happy",'
        ' "variability": 3}'
    )

    assert form.mood == "calm, happy"
    assert form.variability == 3


def test_unknown_form_field_is_rejected() -> None:
    """A misspelled field name fails instead of being ignored."""
    with pytest.raises(ValidationError) as excinfo:
        PlaylistFormInput.model_validate({"theme": "x", "song_count": 5, "songs": 1})

    (error,) = excinfo.value.errors()
    assert error["type"] == "extra_forbidden"
