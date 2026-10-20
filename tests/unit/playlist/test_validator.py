"""Tests for the playlist validator.

The validator only says ok or not ok about a composed playlist. The songs and
artists are fictional.
"""

import ast
import sys
from pathlib import Path

import pytest

from pop_can.config import Settings
from pop_can.playlist import validator
from pop_can.playlist.models import (
    EvaluationScores,
    IssueCode,
    PlaylistDraft,
    PlaylistRequest,
    PlaylistTrack,
    SongSummary,
)
from pop_can.playlist.validator import PlaylistValidator, count_songs

ALLOWED_PROJECT_IMPORTS = {"pop_can.playlist.models"}


def make_request(song_count: int) -> PlaylistRequest:
    """Build a request for a number of songs.

    Args:
        song_count: How many songs to ask for.

    Returns:
        The validated request.
    """
    return PlaylistRequest.model_validate(
        {"theme": "starting over", "song_count": song_count},
        context=Settings(_env_file=None),
    )


def make_draft(track_count: int) -> PlaylistDraft:
    """Build a playlist with a number of fictional songs.

    Args:
        track_count: How many tracks the playlist has; at least 1.

    Returns:
        The draft.
    """
    scores = EvaluationScores(theme=0.9, qualification=0.9)
    return PlaylistDraft(
        title="Starting over",
        description="Songs about starting over.",
        tracks=[
            PlaylistTrack(
                song=SongSummary(
                    song_id=number, title=f"Song {number}", singers=["Lena Harbor"]
                ),
                scores=scores,
                explanation="Theme fit 90%.",
            )
            for number in range(1, track_count + 1)
        ],
    )


@pytest.mark.parametrize("song_count", [1, 10, 50])
def test_a_playlist_with_the_requested_number_of_songs_passes(song_count: int) -> None:
    """A full playlist has no issues."""
    result = PlaylistValidator().validate(
        make_request(song_count), make_draft(song_count)
    )

    assert result.passed
    assert result.issues == []


def test_a_missing_playlist_fails_with_one_wrong_count_issue() -> None:
    """The composer could not fill the playlist, so nothing was composed."""
    result = PlaylistValidator().validate(make_request(10), None)

    assert not result.passed
    (issue,) = result.issues
    assert issue.code is IssueCode.WRONG_SONG_COUNT
    assert issue.message == "A playlist of 10 songs could not be composed."
    assert issue.song_ids == []


@pytest.mark.parametrize("track_count", [3, 12])
def test_a_playlist_with_the_wrong_number_of_songs_fails(track_count: int) -> None:
    """Too few and too many songs are both a wrong count."""
    result = PlaylistValidator().validate(make_request(10), make_draft(track_count))

    assert not result.passed
    (issue,) = result.issues
    assert issue.code is IssueCode.WRONG_SONG_COUNT
    assert str(track_count) in issue.message
    assert "10 songs" in issue.message


@pytest.mark.parametrize(("count", "expected"), [(1, "1 song"), (2, "2 songs")])
def test_the_message_says_song_in_the_singular_for_one(
    count: int, expected: str
) -> None:
    """One song is not written as '1 songs'."""
    assert count_songs(count) == expected


def test_the_validator_imports_no_model_or_network_code() -> None:
    """Only the standard library and one module of this project are imported."""
    tree = ast.parse(Path(validator.__file__).read_text(encoding="utf-8"))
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
