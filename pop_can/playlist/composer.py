"""Choose and describe the final playlist from the ranked songs, in plain code.

The composer calls no model: the same request and the same ranked songs always
give the same playlist. It picks the requested number of songs one at a time,
each time the song with the highest adjusted score. The adjusted score is the
song's ranking score minus a repeat penalty for every song already chosen by its
most-represented singer. The penalty grows with the request's variability, so a
familiar request gets the best-scoring songs and a surprising one prefers a new
artist to a better-scored repeat.

Two rules hold whatever a song scores. An artist, a preferred one included, may
have only ``artist_cap`` songs, and a song sung by an avoided artist is never
chosen. If the rules leave too few songs, ``NotEnoughCandidatesError`` is raised;
a short playlist is never returned.

The order of the tracks is the order the songs were chosen in. The composer is
given no album, style or similarity data, so it does not diversify on those.
"""

import math
from collections import Counter
from collections.abc import Sequence
from fractions import Fraction

from pop_can.config import Settings
from pop_can.playlist.models import (
    EvaluationScores,
    PlaylistDraft,
    PlaylistRequest,
    PlaylistTrack,
    SongSummary,
)
from pop_can.playlist.ranking import RankedCandidate, variability_position


class NotEnoughCandidatesError(Exception):
    """Fewer songs could be chosen than the request asked for.

    Attributes:
        requested: How many songs the request asked for.
        available: How many songs could be chosen under the rules.
        matched: How many ranked songs the composer was given.
        artist_cap: The most songs one artist may have.
    """

    def __init__(
        self, requested: int, available: int, matched: int, artist_cap: int
    ) -> None:
        """Build the error and its message.

        Args:
            requested: How many songs the request asked for.
            available: How many songs could be chosen under the rules.
            matched: How many ranked songs the composer was given.
            artist_cap: The most songs one artist may have.
        """
        self.requested = requested
        self.available = available
        self.matched = matched
        self.artist_cap = artist_cap
        super().__init__(
            f"{requested} songs were asked for but only {available} could be "
            f"chosen from {matched} matched songs, with at most {artist_cap} "
            "per artist."
        )


def artist_cap(song_count: int, settings: Settings) -> int:
    """Give the most songs one artist may have in a playlist.

    The cap is ``playlist_artist_max_share`` of the song count, rounded down and
    never below 1. The share is read as the decimal it was written as, so 0.29 of
    100 songs is 29 and not 28.

    Args:
        song_count: How many songs the playlist has.
        settings: Settings that hold the share.

    Returns:
        The cap, at least 1.
    """
    share = Fraction(str(settings.playlist_artist_max_share))
    return max(1, math.floor(share * song_count))


def repeat_penalty(request: PlaylistRequest, settings: Settings) -> float:
    """Give the penalty for each song already chosen by a song's singer.

    Args:
        request: The playlist request, validated with ``settings``.
        settings: Settings that hold the two penalties and the variability range.

    Returns:
        A penalty between the one for the lowest and the one for the highest
        variability, in proportion to the request's variability.
    """
    position = variability_position(request, settings)
    at_min = settings.playlist_artist_repeat_penalty_at_min_variability
    at_max = settings.playlist_artist_repeat_penalty_at_max_variability
    return (1 - position) * at_min + position * at_max


def singer_keys(song: SongSummary) -> set[str]:
    """Name a song's singers in a form that ignores case.

    Args:
        song: The song.

    Returns:
        The singers' names, case-folded.
    """
    return {singer.casefold() for singer in song.singers}


def adjusted_score(
    item: RankedCandidate, chosen_by: Counter[str], penalty: float
) -> tuple[float, int]:
    """Rate a song for the next pick: its ranking score less the repeat penalty.

    Args:
        item: A song that may be chosen.
        chosen_by: How many chosen songs each singer has, by case-folded name.
        penalty: The score taken off for each song its most-represented singer
            already has.

    Returns:
        The adjusted score, then the negated song id so that, taking the largest,
        equal scores go to the lower id.
    """
    song = item.evaluated.candidate.song
    repeats = max((chosen_by[key] for key in singer_keys(song)), default=0)
    return item.score - penalty * repeats, -song.song_id


def select_songs(
    request: PlaylistRequest,
    ranked: Sequence[RankedCandidate],
    settings: Settings,
) -> list[RankedCandidate]:
    """Choose the songs of the playlist, in the order they were chosen.

    Songs sung by an avoided artist are left out. Each pick is the song with the
    highest adjusted score among those whose singers are all under the artist cap;
    equal scores go to the lower song id. Fewer songs than asked for are returned
    when the rules leave too few.

    Args:
        request: The playlist request.
        ranked: The matched, ranked songs, in any order.
        settings: Settings that hold the artist cap and the repeat penalties.

    Returns:
        At most ``request.song_count`` songs, each of them once.
    """
    cap = artist_cap(request.song_count, settings)
    penalty = repeat_penalty(request, settings)
    avoided = {name.casefold() for name in request.avoid_artists}
    seen: set[int] = set()
    remaining: list[RankedCandidate] = []
    for item in sorted(
        ranked,
        key=lambda ranked_item: (
            -ranked_item.score,
            ranked_item.evaluated.candidate.song.song_id,
        ),
    ):
        song = item.evaluated.candidate.song
        if song.song_id not in seen and avoided.isdisjoint(singer_keys(song)):
            seen.add(song.song_id)
            remaining.append(item)

    chosen: list[RankedCandidate] = []
    chosen_by: Counter[str] = Counter()
    while len(chosen) < request.song_count:
        allowed = [
            item
            for item in remaining
            if all(
                chosen_by[key] < cap
                for key in singer_keys(item.evaluated.candidate.song)
            )
        ]
        if not allowed:
            break
        best = max(allowed, key=lambda item: adjusted_score(item, chosen_by, penalty))
        chosen.append(best)
        remaining.remove(best)
        chosen_by.update(singer_keys(best.evaluated.candidate.song))
    return chosen


def describe_scores(scores: EvaluationScores) -> str:
    """Say how well a song scored for each dimension the request asked about.

    Args:
        scores: The song's evaluation scores.

    Returns:
        For example ``"Theme fit 82%, mood fit 71%."``; a dimension the request
        did not ask about is left out.
    """
    parts = [f"Theme fit {scores.theme:.0%}"]
    if scores.mood is not None:
        parts.append(f"mood fit {scores.mood:.0%}")
    if scores.scenario is not None:
        parts.append(f"scenario fit {scores.scenario:.0%}")
    return ", ".join(parts) + "."


def explain_track(request: PlaylistRequest, item: RankedCandidate) -> str:
    """Write why a song is in the playlist.

    Args:
        request: The playlist request.
        item: The chosen song.

    Returns:
        The song's scores in words, and the preferred artists who sing it.
    """
    explanation = describe_scores(item.evaluated.scores)
    preferred = {name.casefold() for name in request.preferred_artists}
    names = [
        singer
        for singer in item.evaluated.candidate.song.singers
        if singer.casefold() in preferred
    ]
    if names:
        explanation += f" Preferred artist: {', '.join(names)}."
    return explanation


def describe_playlist(request: PlaylistRequest) -> str:
    """Write the playlist's description from the request.

    Args:
        request: The playlist request.

    Returns:
        The song count and the theme, moods and scenario the request named.
    """
    noun = "song" if request.song_count == 1 else "songs"
    parts = [f'{request.song_count} {noun} on the theme "{request.theme}"']
    if request.mood:
        parts.append(f"mood: {', '.join(request.mood)}")
    if request.scenario:
        parts.append(f"scenario: {request.scenario}")
    return "; ".join(parts) + "."


class PlaylistComposer:
    """Compose the playlist from the matched, ranked songs without a model.

    Attributes:
        settings: Settings that hold the artist cap and the repeat penalties.
    """

    def __init__(self, settings: Settings) -> None:
        """Keep the settings the composer chooses with.

        Args:
            settings: Settings that hold the artist cap and the repeat penalties.
        """
        self.settings = settings

    def compose(
        self, request: PlaylistRequest, ranked: Sequence[RankedCandidate]
    ) -> PlaylistDraft:
        """Choose, title and describe the playlist.

        Args:
            request: The playlist request.
            ranked: The matched, ranked songs, in any order. Non-matches must be
                filtered out before this call, as for ``rank_candidates``.

        Returns:
            A draft with exactly ``request.song_count`` songs, none of them by an
            avoided artist and none of an artist over the cap. The title is the
            theme with a capital first letter.

        Raises:
            NotEnoughCandidatesError: If fewer songs than asked for can be chosen.
        """
        chosen = select_songs(request, ranked, self.settings)
        if len(chosen) < request.song_count:
            raise NotEnoughCandidatesError(
                requested=request.song_count,
                available=len(chosen),
                matched=len(ranked),
                artist_cap=artist_cap(request.song_count, self.settings),
            )
        return PlaylistDraft(
            title=request.theme[:1].upper() + request.theme[1:],
            description=describe_playlist(request),
            tracks=[
                PlaylistTrack(
                    song=item.evaluated.candidate.song,
                    scores=item.evaluated.scores,
                    explanation=explain_track(request, item),
                )
                for item in chosen
            ],
        )
