"""Rank matched songs by a weighted combination of their evaluation scores.

A song's ranking score is the weighted average of its theme, mood and scenario
scores, a number from 0 to 1. A mood or scenario the request did not ask about
has no score, so it is left out and the remaining weights share its place; it is
never counted as 0. The qualification and the artist preference do not enter the
average: the qualification already decided whether the song is a match, and a
preferred artist lifts a song in retrieval.

The weights come from ``Settings`` and depend on the request's variability.
There are two sets, one for the lowest variability a request may have and one for
the highest, and a request gets weights in proportion to where its variability
lies between them. Raising the variability can therefore shift the weight from
the theme to the mood. Only the ratio between the weights matters, so they need
not add up to 1.

Ranking expects matched songs only. Filtering out the songs that are not a match
(``EvaluatedCandidate.match``) is the caller's job.
"""

import math
from collections.abc import Sequence
from enum import StrEnum

from pop_can.config import Settings
from pop_can.playlist.models import (
    EvaluatedCandidate,
    EvaluationScores,
    PlaylistRequest,
    Score,
    StrictModel,
)


class RankingFeature(StrEnum):
    """The evaluation scores that make up a song's ranking score."""

    THEME = "theme"
    MOOD = "mood"
    SCENARIO = "scenario"


class RankedCandidate(StrictModel):
    """An evaluated song together with the score it is ranked by.

    Attributes:
        evaluated: The evaluated song.
        score: The weighted average of its theme, mood and scenario scores,
            from 0 to 1.
    """

    evaluated: EvaluatedCandidate
    score: Score


def variability_position(request: PlaylistRequest, settings: Settings) -> float:
    """Say where the request's variability lies in the range requests may have.

    Args:
        request: The playlist request, validated with ``settings``.
        settings: Settings that hold the variability range.

    Returns:
        0 for the lowest variability a request may have and 1 for the highest;
        0 if the range is a single value.
    """
    lowest = settings.request_variability_min
    span = settings.request_variability_max - lowest
    if span == 0:
        return 0.0
    return (request.variability - lowest) / span


def interpolated_count(
    request: PlaylistRequest, settings: Settings, at_min: int, at_max: int
) -> int:
    """Give a count in proportion to the request's variability.

    Args:
        request: The playlist request, validated with ``settings``.
        settings: Settings that hold the variability range.
        at_min: The count for the lowest variability a request may have.
        at_max: The count for the highest variability.

    Returns:
        The count between ``at_min`` and ``at_max`` that matches where the
        request's variability lies, rounded half up.
    """
    position = variability_position(request, settings)
    return math.floor(at_min + position * (at_max - at_min) + 0.5)


def ranking_weights(
    request: PlaylistRequest, settings: Settings
) -> dict[RankingFeature, float]:
    """Give the weight of each score for a request.

    Args:
        request: The playlist request, validated with ``settings``.
        settings: Settings that hold the two sets of weights and the variability
            range.

    Returns:
        For each score, a weight between its weight at the lowest and at the
        highest variability, in proportion to the request's variability. The
        theme weight is above 0.
    """
    position = variability_position(request, settings)
    at_min = {
        RankingFeature.THEME: settings.ranking_weight_theme_at_min_variability,
        RankingFeature.MOOD: settings.ranking_weight_mood_at_min_variability,
        RankingFeature.SCENARIO: settings.ranking_weight_scenario_at_min_variability,
    }
    at_max = {
        RankingFeature.THEME: settings.ranking_weight_theme_at_max_variability,
        RankingFeature.MOOD: settings.ranking_weight_mood_at_max_variability,
        RankingFeature.SCENARIO: settings.ranking_weight_scenario_at_max_variability,
    }
    return {
        feature: (1 - position) * at_min[feature] + position * at_max[feature]
        for feature in RankingFeature
    }


def ranking_score(
    scores: EvaluationScores, weights: dict[RankingFeature, float]
) -> float:
    """Combine a song's scores into the score it is ranked by.

    Args:
        scores: The song's evaluation scores.
        weights: The weight of each score, from ``ranking_weights``.

    Returns:
        The weighted average of the scores that exist, from 0 to 1.
    """
    found = {
        RankingFeature.THEME: scores.theme,
        RankingFeature.MOOD: scores.mood,
        RankingFeature.SCENARIO: scores.scenario,
    }
    used = [
        (weights[feature], value)
        for feature, value in found.items()
        if value is not None
    ]
    total = math.fsum(weight * value for weight, value in used)
    return total / math.fsum(weight for weight, _ in used)


def rank_candidates(
    request: PlaylistRequest,
    evaluated: Sequence[EvaluatedCandidate],
    settings: Settings,
) -> list[RankedCandidate]:
    """Rank matched songs, best first.

    Songs with equal scores are ordered by song id, so the order does not depend
    on the order the songs arrive in.

    Args:
        request: The playlist request the songs were evaluated for.
        evaluated: The matched songs. Songs that are not a match must be filtered
            out before this call.
        settings: Settings that hold the weights.

    Returns:
        The songs with their ranking scores, best first. ``evaluated`` is not
        changed.
    """
    weights = ranking_weights(request, settings)
    ranked = [
        RankedCandidate(evaluated=item, score=ranking_score(item.scores, weights))
        for item in evaluated
    ]
    return sorted(
        ranked,
        key=lambda ranked_item: (
            -ranked_item.score,
            ranked_item.evaluated.candidate.song.song_id,
        ),
    )
