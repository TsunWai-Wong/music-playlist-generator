"""Tests for ranking matched songs by a weighted combination of their scores.

Settings are built from the committed ``config.toml`` with the weights pinned,
so the hand-calculated values do not move when the real weights are tuned. The
pinned weights are theme 0.6, mood 0.2 and scenario 0.2 at the lowest variability
and theme 0.2, mood 0.6 and scenario 0.2 at the highest. The songs are fictional.
"""

from itertools import permutations

import pytest

from pop_can.config import Settings
from pop_can.playlist.models import (
    EvaluatedCandidate,
    EvaluationScores,
    PlaylistRequest,
    SongCandidate,
    SongSummary,
)
from pop_can.playlist.ranking import (
    RankingFeature,
    interpolated_count,
    rank_candidates,
    ranking_weights,
)

PINNED_WEIGHTS = {
    "ranking_weight_theme_at_min_variability": 0.6,
    "ranking_weight_mood_at_min_variability": 0.2,
    "ranking_weight_scenario_at_min_variability": 0.2,
    "ranking_weight_theme_at_max_variability": 0.2,
    "ranking_weight_mood_at_max_variability": 0.6,
    "ranking_weight_scenario_at_max_variability": 0.2,
}


def make_settings(**overrides: object) -> Settings:
    """Build settings from ``config.toml`` with the ranking weights pinned.

    Args:
        overrides: Settings that replace the pinned ones.

    Returns:
        Settings with a variability range of 0 to 1 and the pinned weights.
    """
    fields = PINNED_WEIGHTS | overrides
    return Settings(_env_file=None, **fields)  # type: ignore[arg-type]


def make_request(
    variability: float, settings: Settings | None = None
) -> PlaylistRequest:
    """Build a request that has the given variability.

    Args:
        variability: How far the request strays from familiar picks.
        settings: Settings to validate the request with; defaults to pinned ones.

    Returns:
        The validated request.
    """
    return PlaylistRequest.model_validate(
        {
            "theme": "coming home",
            "song_count": 10,
            "mood": ["calm"],
            "scenario": "late-night driving",
            "variability": variability,
        },
        context=settings or make_settings(),
    )


def make_evaluated(song_id: int = 1, **scores: float | None) -> EvaluatedCandidate:
    """Build a matched song with the given scores.

    Args:
        song_id: The id of the fictional song.
        scores: Fields of ``EvaluationScores``; the qualification defaults to 0.9.

    Returns:
        The evaluated candidate.
    """
    fields = {"qualification": 0.9} | scores
    return EvaluatedCandidate(
        candidate=SongCandidate(song=SongSummary(song_id=song_id, title="Night Bus")),
        scores=EvaluationScores.model_validate(fields),
        match=True,
    )


def score_of(
    evaluated: EvaluatedCandidate, variability: float, settings: Settings | None = None
) -> float:
    """Rank one song and return its ranking score.

    Args:
        evaluated: The song to rank.
        variability: The request's variability.
        settings: Settings that hold the weights; defaults to pinned ones.

    Returns:
        The song's ranking score.
    """
    settings = settings or make_settings()
    ranked = rank_candidates(make_request(variability, settings), [evaluated], settings)
    return ranked[0].score


@pytest.mark.parametrize(
    ("variability", "theme", "mood", "scenario"),
    [
        (0.0, 0.6, 0.2, 0.2),
        (0.25, 0.5, 0.3, 0.2),
        (0.5, 0.4, 0.4, 0.2),
        (1.0, 0.2, 0.6, 0.2),
    ],
    ids=["lowest", "a quarter of the way", "halfway", "highest"],
)
def test_the_weights_lie_between_the_two_sets_in_proportion_to_variability(
    variability: float, theme: float, mood: float, scenario: float
) -> None:
    """Each weight moves in a straight line from its low-variability value to its high one."""
    weights = ranking_weights(make_request(variability), make_settings())

    assert weights == {
        RankingFeature.THEME: pytest.approx(theme),
        RankingFeature.MOOD: pytest.approx(mood),
        RankingFeature.SCENARIO: pytest.approx(scenario),
    }


@pytest.mark.parametrize(
    ("variability", "expected"),
    [(0.0, 2), (0.1, 2), (0.125, 3), (0.5, 4), (0.9, 6), (1.0, 6)],
)
def test_a_count_is_interpolated_and_rounded_half_up(
    variability: float, expected: int
) -> None:
    """Counts of 2 and 6 meet at 4 halfway, and 2.5 rounds up to 3."""
    count = interpolated_count(
        make_request(variability), make_settings(), at_min=2, at_max=6
    )

    assert count == expected


def test_a_count_of_zero_at_the_lowest_variability_stays_zero_there() -> None:
    count = interpolated_count(make_request(0.0), make_settings(), at_min=0, at_max=3)

    assert count == 0


def test_the_position_is_relative_to_the_configured_variability_range() -> None:
    """With a range of 0 to 2, a variability of 1 is halfway between the sets."""
    settings = make_settings(request_variability_max=2.0)

    weights = ranking_weights(make_request(1.0, settings), settings)

    assert weights[RankingFeature.THEME] == pytest.approx(0.4)
    assert weights[RankingFeature.MOOD] == pytest.approx(0.4)


def test_a_range_of_one_value_uses_the_low_variability_weights() -> None:
    """A range with no width has no position, so the first set applies."""
    settings = make_settings(
        request_variability_min=0.5,
        request_variability_max=0.5,
        request_variability_default=0.5,
        form_variability_levels=[0.5],
    )

    weights = ranking_weights(make_request(0.5, settings), settings)

    assert weights[RankingFeature.THEME] == pytest.approx(0.6)
    assert weights[RankingFeature.MOOD] == pytest.approx(0.2)


@pytest.mark.parametrize(
    ("variability", "expected"),
    [(0.0, 0.66), (0.5, 0.58), (1.0, 0.50)],
    ids=["lowest", "halfway", "highest"],
)
def test_the_score_is_the_weighted_average_of_theme_mood_and_scenario(
    variability: float, expected: float
) -> None:
    """Theme 0.9, mood 0.5 and scenario 0.1, worked out by hand.

    Lowest: 0.6*0.9 + 0.2*0.5 + 0.2*0.1 = 0.54 + 0.10 + 0.02 = 0.66.
    Halfway: 0.4*0.9 + 0.4*0.5 + 0.2*0.1 = 0.36 + 0.20 + 0.02 = 0.58.
    Highest: 0.2*0.9 + 0.6*0.5 + 0.2*0.1 = 0.18 + 0.30 + 0.02 = 0.50.
    """
    song = make_evaluated(theme=0.9, mood=0.5, scenario=0.1)

    assert score_of(song, variability) == pytest.approx(expected)


def test_the_weights_need_not_add_up_to_one() -> None:
    """Doubling every weight changes nothing, because only their ratio counts."""
    song = make_evaluated(theme=0.9, mood=0.5, scenario=0.1)
    doubled = make_settings(
        **{name: weight * 2 for name, weight in PINNED_WEIGHTS.items()}
    )

    assert score_of(song, 0.0, doubled) == pytest.approx(score_of(song, 0.0))


def test_more_variability_lets_the_mood_outweigh_the_theme() -> None:
    """A mood-led song overtakes a theme-led one as the variability rises.

    Theme-led (0.9, 0.2, 0.5): 0.68 at the lowest variability, 0.40 at the highest.
    Mood-led (0.4, 0.9, 0.5): 0.52 at the lowest variability, 0.72 at the highest.
    """
    theme_led = make_evaluated(1, theme=0.9, mood=0.2, scenario=0.5)
    mood_led = make_evaluated(2, theme=0.4, mood=0.9, scenario=0.5)
    settings = make_settings()

    familiar = rank_candidates(make_request(0.0), [mood_led, theme_led], settings)
    surprising = rank_candidates(make_request(1.0), [theme_led, mood_led], settings)

    assert [item.evaluated.candidate.song.song_id for item in familiar] == [1, 2]
    assert [item.evaluated.candidate.song.song_id for item in surprising] == [2, 1]
    assert [item.score for item in familiar] == pytest.approx([0.68, 0.52])
    assert [item.score for item in surprising] == pytest.approx([0.72, 0.40])


def test_a_mood_or_scenario_that_was_not_asked_leaves_the_others_to_share_its_place() -> (
    None
):
    """A missing score drops out of the average; it does not count as zero."""
    theme_only = make_evaluated(theme=0.7)
    without_mood = make_evaluated(theme=0.9, scenario=0.4)

    assert score_of(theme_only, 0.0) == pytest.approx(0.7)
    assert score_of(theme_only, 1.0) == pytest.approx(0.7)
    assert score_of(without_mood, 0.0) == pytest.approx((0.6 * 0.9 + 0.2 * 0.4) / 0.8)


def test_changing_one_weight_changes_only_the_scores_it_takes_part_in() -> None:
    """The mood weight at the highest variability matters only there, and only for mood.

    Theme 0.8, mood 0.4, scenario 0.2. At the lowest variability the score is
    0.48 + 0.08 + 0.04 = 0.60. At the highest it is 0.16 + 0.24 + 0.04 = 0.44,
    and 0.20 / 0.4 = 0.5 once the mood weight at the highest variability is 0.
    """
    song = make_evaluated(theme=0.8, mood=0.4, scenario=0.2)
    no_mood_at_max = make_settings(ranking_weight_mood_at_max_variability=0.0)

    assert score_of(song, 0.0) == pytest.approx(0.60)
    assert score_of(song, 0.0, no_mood_at_max) == pytest.approx(0.60)
    assert score_of(song, 1.0) == pytest.approx(0.44)
    assert score_of(song, 1.0, no_mood_at_max) == pytest.approx(0.5)


def test_a_mood_weight_changes_nothing_for_a_song_with_no_mood_score() -> None:
    """Without a mood score, no mood weight can reach the score."""
    song = make_evaluated(theme=0.8, scenario=0.2)
    heavy_mood = make_settings(
        ranking_weight_mood_at_min_variability=9.0,
        ranking_weight_mood_at_max_variability=9.0,
    )

    for variability in (0.0, 0.5, 1.0):
        assert score_of(song, variability, heavy_mood) == pytest.approx(
            score_of(song, variability)
        )


def test_a_score_with_weight_zero_has_no_influence() -> None:
    """With both scenario weights at 0, the scenario score cannot move the ranking."""
    settings = make_settings(
        ranking_weight_scenario_at_min_variability=0.0,
        ranking_weight_scenario_at_max_variability=0.0,
    )
    low = make_evaluated(theme=0.8, mood=0.4, scenario=0.0)
    high = make_evaluated(theme=0.8, mood=0.4, scenario=1.0)

    assert score_of(low, 0.0, settings) == pytest.approx((0.6 * 0.8 + 0.2 * 0.4) / 0.8)
    assert score_of(high, 0.0, settings) == pytest.approx(score_of(low, 0.0, settings))


def test_the_qualification_and_the_artist_preference_do_not_enter_the_score() -> None:
    """They decide the match and the display, not the ranking."""
    plain = make_evaluated(theme=0.8, mood=0.4, scenario=0.2)
    other = make_evaluated(
        theme=0.8, mood=0.4, scenario=0.2, qualification=0.5, artist_preference=1.0
    )

    assert score_of(other, 0.3) == score_of(plain, 0.3)


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_the_score_stays_within_zero_and_one(value: float) -> None:
    """The extremes of every score give exactly the extremes of the scale."""
    song = make_evaluated(theme=value, mood=value, scenario=value)

    assert score_of(song, 0.37) == value


def test_songs_are_ranked_best_first_and_not_changed() -> None:
    """The input keeps its order and its songs; the output is a new, sorted list."""
    songs = [
        make_evaluated(1, theme=0.5),
        make_evaluated(2, theme=0.9),
        make_evaluated(3, theme=0.7),
    ]
    before = list(songs)

    ranked = rank_candidates(make_request(0.5), songs, make_settings())

    assert [item.evaluated.candidate.song.song_id for item in ranked] == [2, 3, 1]
    assert all(item.evaluated in before for item in ranked)
    assert songs == before


def test_songs_with_equal_scores_are_ordered_by_song_id_whatever_the_input_order() -> (
    None
):
    """Every ordering of the input gives the same ranking."""
    songs = [make_evaluated(song_id, theme=0.6) for song_id in (30, 10, 20)]

    orders = {
        tuple(
            item.evaluated.candidate.song.song_id
            for item in rank_candidates(make_request(0.5), list(order), make_settings())
        )
        for order in permutations(songs)
    }

    assert orders == {(10, 20, 30)}


def test_no_songs_give_no_ranking() -> None:
    """An empty input is not an error."""
    assert rank_candidates(make_request(0.5), [], make_settings()) == []
