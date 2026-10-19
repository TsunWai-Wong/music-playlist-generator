"""Tests for the deterministic playlist composer.

Settings are built from the committed ``config.toml`` with the composer's three
settings pinned (a share of 0.3 and repeat penalties of 0 and 0.15), so the
hand-calculated picks do not move when the real values are tuned. The songs and
artists are fictional.
"""

import ast
import sys
from itertools import permutations
from pathlib import Path

import pytest

from pop_can.config import Settings
from pop_can.playlist import composer
from pop_can.playlist.composer import (
    NotEnoughCandidatesError,
    PlaylistComposer,
    artist_cap,
    repeat_penalty,
)
from pop_can.playlist.models import (
    EvaluatedCandidate,
    EvaluationScores,
    PlaylistDraft,
    PlaylistRequest,
    SongCandidate,
    SongSummary,
)
from pop_can.playlist.ranking import RankedCandidate

PINNED_COMPOSER_SETTINGS = {
    "playlist_artist_max_share": 0.3,
    "playlist_artist_repeat_penalty_at_min_variability": 0.0,
    "playlist_artist_repeat_penalty_at_max_variability": 0.15,
}

ALLOWED_PROJECT_IMPORTS = {
    "pop_can.config",
    "pop_can.playlist.models",
    "pop_can.playlist.ranking",
}


def make_settings(**overrides: object) -> Settings:
    """Build settings from ``config.toml`` with the composer settings pinned.

    Args:
        overrides: Settings that replace the pinned ones.

    Returns:
        Settings with a variability range of 0 to 1.
    """
    fields = PINNED_COMPOSER_SETTINGS | overrides
    return Settings(_env_file=None, **fields)  # type: ignore[arg-type]


def make_request(
    song_count: int,
    settings: Settings,
    variability: float = 0.5,
    **fields: object,
) -> PlaylistRequest:
    """Build a request for a number of songs.

    Args:
        song_count: How many songs to ask for.
        settings: Settings to validate the request with.
        variability: How far the request strays from familiar picks.
        fields: Other request fields, such as ``preferred_artists``.

    Returns:
        The validated request.
    """
    data = {
        "theme": "starting over",
        "song_count": song_count,
        "variability": variability,
    } | fields
    return PlaylistRequest.model_validate(data, context=settings)


def make_ranked(
    song_id: int,
    score: float,
    singers: list[str],
    mood: float | None = None,
    scenario: float | None = None,
) -> RankedCandidate:
    """Build a matched, ranked song.

    Args:
        song_id: The id of the fictional song.
        score: Its ranking score, also used as its theme score.
        singers: Its singers.
        mood: Its mood score, if the request asked about the mood.
        scenario: Its scenario score, if the request asked about the scenario.

    Returns:
        The ranked song.
    """
    scores = EvaluationScores(
        theme=score, mood=mood, scenario=scenario, qualification=0.9
    )
    song = SongSummary(song_id=song_id, title=f"Song {song_id}", singers=singers)
    evaluated = EvaluatedCandidate(
        candidate=SongCandidate(song=song), scores=scores, match=True
    )
    return RankedCandidate(evaluated=evaluated, score=score)


def make_pool(artists: int, songs_each: int) -> list[RankedCandidate]:
    """Build songs for several artists, the first artist scoring highest.

    Args:
        artists: How many artists.
        songs_each: How many songs each artist has.

    Returns:
        The songs, best score first, each with a unique id.
    """
    pool = []
    for artist in range(artists):
        for number in range(songs_each):
            song_id = artist * songs_each + number + 1
            pool.append(make_ranked(song_id, 1 - song_id / 1000, [f"Artist {artist}"]))
    return pool


def chosen_ids(draft: PlaylistDraft) -> list[int]:
    """List the ids of a draft's songs in track order.

    Args:
        draft: The composed playlist.

    Returns:
        The song ids.
    """
    return [track.song.song_id for track in draft.tracks]


@pytest.mark.parametrize("song_count", [1, 5, 10, 12, 50])
def test_it_returns_exactly_the_requested_number_of_unique_songs(
    song_count: int,
) -> None:
    """With enough songs, the count is exact, ids are unique and no artist is over the cap."""
    settings = make_settings()
    request = make_request(song_count, settings)

    draft = PlaylistComposer(settings).compose(request, make_pool(20, 5))

    ids = chosen_ids(draft)
    assert len(ids) == song_count
    assert len(set(ids)) == song_count
    per_artist: dict[str, int] = {}
    for track in draft.tracks:
        for singer in track.song.singers:
            per_artist[singer] = per_artist.get(singer, 0) + 1
    assert max(per_artist.values()) <= artist_cap(song_count, settings)


@pytest.mark.parametrize(
    ("song_count", "expected"),
    [(1, 1), (3, 1), (5, 1), (10, 3), (12, 3), (50, 15)],
)
def test_the_cap_is_the_share_of_the_song_count_rounded_down_and_at_least_one(
    song_count: int, expected: int
) -> None:
    """With a share of 0.3, 12 songs allow 3 per artist and 3 songs allow 1."""
    assert artist_cap(song_count, make_settings()) == expected


@pytest.mark.parametrize(
    ("share", "expected"), [(0.29, 29), (0.57, 57)], ids=["0.29", "0.57"]
)
def test_the_share_is_read_as_the_decimal_it_was_written_as(
    share: float, expected: int
) -> None:
    """Floating point gives 28.999999999999996 for 0.29 * 100; the cap is still 29."""
    settings = make_settings(playlist_artist_max_share=share)

    assert artist_cap(100, settings) == expected


def test_preferred_artists_are_capped_like_any_other() -> None:
    """A preferred artist whose songs all score highest still gets only the cap."""
    settings = make_settings()
    request = make_request(
        10, settings, variability=0.0, preferred_artists=["artist 0"]
    )

    draft = PlaylistComposer(settings).compose(request, make_pool(11, 10))

    by_preferred = [
        track for track in draft.tracks if track.song.singers == ["Artist 0"]
    ]
    assert len(by_preferred) == artist_cap(10, settings) == 3


def test_an_avoided_artist_is_never_chosen_even_as_a_co_singer() -> None:
    """Avoided names match ignoring case, and a duet counts as a song by the artist."""
    settings = make_settings()
    request = make_request(2, settings, avoid_artists=["Bad Singer"])
    ranked = [
        make_ranked(1, 0.99, ["bad singer"]),
        make_ranked(2, 0.98, ["Ada", "BAD SINGER"]),
        make_ranked(3, 0.5, ["Cy"]),
        make_ranked(4, 0.4, ["Di"]),
    ]

    draft = PlaylistComposer(settings).compose(request, ranked)

    assert sorted(chosen_ids(draft)) == [3, 4]


def test_a_song_counts_toward_every_one_of_its_singers() -> None:
    """With a cap of 1, a duet by A and B blocks A's and B's other songs."""
    settings = make_settings()
    request = make_request(2, settings)
    ranked = [
        make_ranked(1, 0.9, ["A", "B"]),
        make_ranked(2, 0.85, ["A"]),
        make_ranked(3, 0.84, ["B"]),
        make_ranked(4, 0.5, ["C"]),
    ]

    draft = PlaylistComposer(settings).compose(request, ranked)

    assert chosen_ids(draft) == [1, 4]


def repeat_pool() -> list[RankedCandidate]:
    """Build songs where artist A has the three best scores.

    Returns:
        A1 (id 1, 0.90), A2 (id 2, 0.88), A3 (id 3, 0.87), B1 (id 4, 0.80) and
        C1 (id 5, 0.65).
    """
    return [
        make_ranked(1, 0.90, ["A"]),
        make_ranked(2, 0.88, ["A"]),
        make_ranked(3, 0.87, ["A"]),
        make_ranked(4, 0.80, ["B"]),
        make_ranked(5, 0.65, ["C"]),
    ]


@pytest.mark.parametrize(
    ("variability", "expected"),
    [(0.0, [1, 2]), (0.5, [1, 2]), (0.6, [1, 4]), (1.0, [1, 4])],
    ids=["lowest", "just below the switch", "just above the switch", "highest"],
)
def test_variability_trades_a_better_scored_repeat_for_a_new_artist(
    variability: float, expected: list[int]
) -> None:
    """After A1, A2 is worth 0.88 less 0.15 * variability; B1 is worth 0.80.

    The two cross where 0.88 - 0.15 * v = 0.80, at v = 0.533. At 0.5 the penalty is
    0.075 and A2 (0.805) still wins; at 0.6 it is 0.09 and B1 wins over A2 (0.79).
    """
    settings = make_settings(playlist_artist_max_share=1.0)
    request = make_request(2, settings, variability=variability)

    draft = PlaylistComposer(settings).compose(request, repeat_pool())

    assert chosen_ids(draft) == expected


def test_the_penalty_lies_between_the_two_settings_in_proportion_to_variability() -> (
    None
):
    """A request a third of the way up gets a third of the way from 0.0 to 0.15."""
    settings = make_settings()

    penalty = repeat_penalty(make_request(2, settings, variability=1 / 3), settings)

    assert penalty == pytest.approx(0.05)


def test_the_penalty_grows_with_each_song_the_artist_already_has() -> None:
    """At the highest variability the picks are A1, B1, A2, C1, never A3.

    After A1 and B1: A2 is 0.88 - 0.15 = 0.73 and beats C1 (0.65). After A2, A3 is
    0.87 - 2 * 0.15 = 0.57 and loses to C1; a flat penalty would give A3 0.72.
    """
    settings = make_settings(playlist_artist_max_share=1.0)
    request = make_request(4, settings, variability=1.0)

    draft = PlaylistComposer(settings).compose(request, repeat_pool())

    assert chosen_ids(draft) == [1, 4, 2, 5]


def test_equal_scores_go_to_the_lower_song_id() -> None:
    """Two songs that tie are not told apart by the order they arrive in."""
    settings = make_settings()
    request = make_request(1, settings)
    ranked = [make_ranked(9, 0.8, ["A"]), make_ranked(4, 0.8, ["B"])]

    first = PlaylistComposer(settings).compose(request, ranked)
    second = PlaylistComposer(settings).compose(request, ranked[::-1])

    assert chosen_ids(first) == chosen_ids(second) == [4]


def test_every_order_of_the_input_gives_the_same_playlist() -> None:
    """All 120 orders of five songs, with ties, choose the same songs in the same order."""
    settings = make_settings()
    request = make_request(3, settings, variability=1.0)
    ranked = [
        make_ranked(1, 0.9, ["A"]),
        make_ranked(2, 0.9, ["A"]),
        make_ranked(3, 0.8, ["B"]),
        make_ranked(4, 0.8, ["B"]),
        make_ranked(5, 0.7, ["C"]),
    ]

    results = {
        tuple(chosen_ids(PlaylistComposer(settings).compose(request, list(order))))
        for order in permutations(ranked)
    }

    assert len(results) == 1


def test_a_song_given_twice_is_chosen_once() -> None:
    """The same song id in the input twice cannot appear twice in the playlist."""
    settings = make_settings()
    request = make_request(2, settings)
    ranked = [make_ranked(1, 0.9, ["A"]), make_ranked(1, 0.9, ["A"])]

    with pytest.raises(NotEnoughCandidatesError) as raised:
        PlaylistComposer(settings).compose(request, ranked)

    assert raised.value.available == 1


def test_too_few_matched_songs_raise_with_both_counts() -> None:
    """Asking for 5 songs from 3 reports what was asked and what was available."""
    settings = make_settings()
    request = make_request(5, settings)
    ranked = [make_ranked(i, 0.9 - i / 10, [f"Artist {i}"]) for i in range(1, 4)]

    with pytest.raises(NotEnoughCandidatesError) as raised:
        PlaylistComposer(settings).compose(request, ranked)

    error = raised.value
    assert (error.requested, error.available, error.matched) == (5, 3, 3)
    assert "5 songs were asked for but only 3 could be chosen" in str(error)


def test_the_artist_cap_can_leave_too_few_songs_and_the_message_names_it() -> None:
    """Six songs by one artist cannot fill a playlist of six with a cap of 1."""
    settings = make_settings()
    request = make_request(6, settings)
    ranked = [make_ranked(i, 0.9 - i / 100, ["Solo Artist"]) for i in range(1, 7)]

    with pytest.raises(NotEnoughCandidatesError) as raised:
        PlaylistComposer(settings).compose(request, ranked)

    error = raised.value
    assert (error.requested, error.available, error.matched) == (6, 1, 6)
    assert error.artist_cap == 1
    assert "at most 1 per artist" in str(error)


def test_no_songs_at_all_raise_instead_of_returning_an_empty_playlist() -> None:
    """An empty input is a shortfall of every song."""
    settings = make_settings()

    with pytest.raises(NotEnoughCandidatesError) as raised:
        PlaylistComposer(settings).compose(make_request(3, settings), [])

    assert raised.value.available == 0


def test_the_title_is_the_theme_with_a_capital_first_letter() -> None:
    """The normalizer lower-cases themes, so the title restores the first letter."""
    settings = make_settings()

    draft = PlaylistComposer(settings).compose(
        make_request(1, settings), [make_ranked(1, 0.9, ["A"])]
    )

    assert draft.title == "Starting over"


def test_the_description_names_the_count_theme_mood_and_scenario() -> None:
    """Everything the request named is in the description."""
    settings = make_settings()
    request = make_request(
        2, settings, mood=["hopeful", "calm"], scenario="late-night driving"
    )
    ranked = [make_ranked(1, 0.9, ["A"]), make_ranked(2, 0.8, ["B"])]

    draft = PlaylistComposer(settings).compose(request, ranked)

    assert draft.description == (
        '2 songs on the theme "starting over"; mood: hopeful, calm; '
        "scenario: late-night driving."
    )


def test_the_description_leaves_out_a_mood_and_scenario_the_request_lacks() -> None:
    """With neither, the description is the count and the theme; one song is singular."""
    settings = make_settings()

    draft = PlaylistComposer(settings).compose(
        make_request(1, settings), [make_ranked(1, 0.9, ["A"])]
    )

    assert draft.description == '1 song on the theme "starting over".'


def test_each_explanation_gives_the_scores_asked_about_and_the_preferred_artist() -> (
    None
):
    """A preferred singer is named (ignoring case); an unscored dimension is left out."""
    settings = make_settings()
    request = make_request(
        2,
        settings,
        mood=["calm"],
        scenario="late-night driving",
        preferred_artists=["ada vale"],
    )
    ranked = [
        make_ranked(1, 0.82, ["Ada Vale"], mood=0.71, scenario=0.66),
        make_ranked(2, 0.5, ["Cy Moor"], mood=0.4),
    ]

    draft = PlaylistComposer(settings).compose(request, ranked)

    first, second = (track.explanation for track in draft.tracks)
    assert (
        first
        == "Theme fit 82%, mood fit 71%, scenario fit 66%. Preferred artist: Ada Vale."
    )
    assert second == "Theme fit 50%, mood fit 40%."


def test_the_tracks_keep_the_songs_and_scores_that_were_given() -> None:
    """A track holds the song summary and the evaluation scores of its candidate."""
    settings = make_settings()
    ranked = [make_ranked(7, 0.9, ["A"], mood=0.6)]

    draft = PlaylistComposer(settings).compose(make_request(1, settings), ranked)

    (track,) = draft.tracks
    assert track.song == ranked[0].evaluated.candidate.song
    assert track.scores == ranked[0].evaluated.scores


def test_the_composer_imports_no_model_or_network_code() -> None:
    """Only the standard library and three modules of this project are imported."""
    tree = ast.parse(Path(composer.__file__).read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)

    project = {name for name in imported if name.split(".")[0] == "pop_can"}
    others = {name.split(".")[0] for name in imported} - {"pop_can"}
    assert project == ALLOWED_PROJECT_IMPORTS
    assert others <= set(sys.stdlib_module_names)
