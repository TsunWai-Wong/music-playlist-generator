"""Tests for the retrieval smoke-set fixture.

The fixture lists a few queries and the songs a reader should expect to find for
each. These tests need no database: they keep the file well formed and make sure
no song text can be stored in it.
"""

from datetime import date
from pathlib import Path
from typing import Annotated, Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1] / "fixtures" / "retrieval_smoke_cases.json"
)
MIN_CASES = 8
MAX_CASES = 10
MIN_EXPECTED_SONGS = 3
MAX_EXPECTED_SONGS = 5
MAX_STRING_CHARS = 120

ShortText = Annotated[
    str,
    StringConstraints(max_length=MAX_STRING_CHARS, pattern=r"^\S([^\r\n]*\S)?$"),
]
CaseId = Annotated[
    str, StringConstraints(max_length=40, pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
]


class StrictModel(BaseModel):
    """Base model that rejects any field the fixture is not meant to carry."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class SmokeSong(StrictModel):
    """One expected song, identified the way the search results identify it.

    Attributes:
        song_id: The ``curated.songs.id`` value.
        title: The song title, kept to catch IDs that shifted after a rebuild.
        singers: The credited singers, kept for the same reason.
    """

    song_id: int = Field(ge=1)
    title: ShortText
    singers: list[ShortText] = Field(min_length=1)


class SmokeCase(StrictModel):
    """One query and the songs a reader should expect for it.

    Attributes:
        id: A short slug that names the case.
        query: The search text.
        kind: Whether the query is a theme, a mood or a scenario.
        expected_songs: Songs a person confirmed as good answers.
        notes: Why these songs were chosen.
    """

    id: CaseId
    query: ShortText
    kind: Literal["theme", "mood", "scenario"]
    expected_songs: list[SmokeSong] = Field(
        min_length=MIN_EXPECTED_SONGS, max_length=MAX_EXPECTED_SONGS
    )
    notes: ShortText


class CorpusInfo(StrictModel):
    """Which database the song IDs were checked against.

    Attributes:
        table: The table holding the songs.
        id_column: The column the IDs come from.
        songs: How many songs the table held when checked.
        checked_on: The day the IDs were checked.
    """

    table: ShortText
    id_column: ShortText
    songs: int = Field(ge=1)
    checked_on: date


class SmokeSet(StrictModel):
    """The whole fixture file.

    Attributes:
        schema_version: The file format version.
        purpose: A reminder of what the set is and is not.
        corpus: Where the song IDs come from.
        cases: The queries.
    """

    schema_version: Literal[1]
    purpose: ShortText
    corpus: CorpusInfo
    cases: list[SmokeCase] = Field(min_length=MIN_CASES, max_length=MAX_CASES)


def valid_song() -> dict[str, object]:
    """Return a new valid song entry.

    Returns:
        A song entry as it appears in the fixture.
    """
    return {"song_id": 1, "title": "Title", "singers": ["Singer"]}


@pytest.fixture(scope="module")
def smoke_set() -> SmokeSet:
    """Load and validate the fixture file.

    Returns:
        The validated smoke set.
    """
    return SmokeSet.model_validate_json(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_fixture_file_matches_the_schema(smoke_set: SmokeSet) -> None:
    """The file parses and has the expected shape and number of cases."""
    assert MIN_CASES <= len(smoke_set.cases) <= MAX_CASES


def test_case_ids_and_queries_are_unique(smoke_set: SmokeSet) -> None:
    """No two cases share an id or a query."""
    ids = [case.id for case in smoke_set.cases]
    queries = [case.query for case in smoke_set.cases]

    assert len(set(ids)) == len(ids)
    assert len(set(queries)) == len(queries)


def test_song_ids_are_unique_within_a_case(smoke_set: SmokeSet) -> None:
    """A case never lists the same song twice."""
    for case in smoke_set.cases:
        song_ids = [song.song_id for song in case.expected_songs]
        assert len(set(song_ids)) == len(song_ids), case.id


@pytest.mark.parametrize("field", ["lyric", "lyrics", "description_text", "snippet"])
def test_song_entry_rejects_text_fields(field: str) -> None:
    """A song entry cannot carry a field that would hold song text."""
    with pytest.raises(ValidationError):
        SmokeSong.model_validate({**valid_song(), field: "some text"})


@pytest.mark.parametrize(
    "text", ["x" * (MAX_STRING_CHARS + 1), "two\nlines", "  padded  ", ""]
)
def test_text_values_must_be_short_single_line_and_trimmed(text: str) -> None:
    """A value too long to be a title, or shaped like a lyric block, is rejected."""
    with pytest.raises(ValidationError):
        SmokeSong.model_validate({**valid_song(), "title": text})
