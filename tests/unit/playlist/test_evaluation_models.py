"""Tests for the rule that decides whether an evaluated song is a match.

Settings are built from the committed ``config.toml`` with the match limits
pinned, so the boundary cases do not move when the real limits are tuned.
"""

import pytest
from pydantic import ValidationError

from pop_can.config import Settings
from pop_can.playlist.models import EvaluationScores


def make_settings(**overrides: object) -> Settings:
    """Build settings from ``config.toml`` with the match limits pinned.

    Args:
        overrides: Settings that replace the pinned ones.

    Returns:
        Settings whose match limits are 0.5 for the qualification and 0.4 per
        dimension.
    """
    fields = {"match_min_qualification": 0.5, "match_min_dimension": 0.4} | overrides
    return Settings(_env_file=None, **fields)  # type: ignore[arg-type]


def scores_with(**overrides: float | None) -> EvaluationScores:
    """Build scores in which every dimension is 0.8, with some replaced.

    Args:
        overrides: Dimensions that replace the 0.8.

    Returns:
        The scores.
    """
    fields: dict[str, float | None] = {
        "theme": 0.8,
        "mood": 0.8,
        "scenario": 0.8,
        "artist_preference": 0.8,
        "qualification": 0.8,
    }
    return EvaluationScores.model_validate(fields | overrides)


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        (
            scores_with(qualification=0.5, theme=0.4, mood=0.4, scenario=0.4),
            True,
        ),
        (scores_with(qualification=0.49), False),
        (scores_with(theme=0.39), False),
        (scores_with(mood=0.39), False),
        (scores_with(scenario=0.39), False),
        (scores_with(theme=0.1, qualification=0.9), False),
        (scores_with(theme=1.0, mood=1.0, scenario=1.0, qualification=0.0), False),
        (scores_with(artist_preference=0.0), True),
        (scores_with(mood=None, scenario=None, artist_preference=None), True),
        (
            scores_with(mood=None, scenario=None, artist_preference=None, theme=0.3),
            False,
        ),
    ],
    ids=[
        "every limit met exactly",
        "qualification just under",
        "theme just under",
        "mood just under",
        "scenario just under",
        "high qualification cannot save a poor theme",
        "perfect scores cannot save a disqualified song",
        "a song by another artist can still match",
        "unasked dimensions are skipped",
        "theme still checked when alone",
    ],
)
def test_is_match_compares_the_scores_with_the_limits(
    scores: EvaluationScores, expected: bool
) -> None:
    """A song matches when it qualifies and every scored dimension reaches its limit."""
    assert scores.is_match(make_settings(), variability_position=0.0) is expected


def test_the_same_scores_match_under_one_limit_and_not_another() -> None:
    """Changing a limit changes the match without a new evaluation."""
    scores = scores_with(qualification=0.7)

    assert scores.is_match(make_settings(match_min_qualification=0.5), 0.0)
    assert not scores.is_match(make_settings(match_min_qualification=0.9), 0.0)
    assert scores.is_match(
        make_settings(match_min_dimension=0.8, match_min_theme_at_max_variability=0.8),
        0.0,
    )
    assert not scores.is_match(
        make_settings(match_min_dimension=0.81, match_min_theme_at_max_variability=0.8),
        0.0,
    )


@pytest.mark.parametrize(
    ("variability_position", "theme", "expected"),
    [
        (0.0, 0.39, False),
        (0.0, 0.4, True),
        (0.5, 0.29, False),
        (0.5, 0.31, True),
        (1.0, 0.19, False),
        (1.0, 0.2, True),
    ],
)
def test_the_theme_limit_falls_as_variability_rises(
    variability_position: float, theme: float, expected: bool
) -> None:
    """The limit runs from 0.4 to 0.2, so halfway it is 0.3."""
    settings = make_settings(match_min_theme_at_max_variability=0.2)

    scores = scores_with(theme=theme)

    assert scores.is_match(settings, variability_position) is expected


@pytest.mark.parametrize("dimension", ["mood", "scenario"])
def test_mood_and_scenario_keep_their_limit_at_high_variability(
    dimension: str,
) -> None:
    settings = make_settings(match_min_theme_at_max_variability=0.2)

    assert not scores_with(**{dimension: 0.39}).is_match(settings, 1.0)
    assert scores_with(**{dimension: 0.4}).is_match(settings, 1.0)


def test_a_weak_theme_cannot_save_a_disqualified_song_at_high_variability() -> None:
    settings = make_settings(match_min_theme_at_max_variability=0.2)

    assert not scores_with(theme=0.3, qualification=0.3).is_match(settings, 1.0)


@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_a_score_outside_zero_to_one_is_rejected(value: float) -> None:
    """The scale is fixed, so a score outside it cannot be built."""
    with pytest.raises(ValidationError):
        EvaluationScores(theme=value, qualification=0.5)


def test_every_song_needs_a_qualification() -> None:
    """The yes/no question is always asked, so scores without it are incomplete."""
    with pytest.raises(ValidationError, match="qualification"):
        EvaluationScores.model_validate({"theme": 0.5})
