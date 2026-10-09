"""Tests for ``SongRepository.get_song``.

``Database`` is replaced by a fake that records the statement it is given and
answers with a canned row, so no PostgreSQL server is needed. What the SQL does
against real tables is checked by hand against the local database.
"""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import TracebackType
from typing import cast

import pytest
from pydantic import ValidationError

from pop_can.catalog import SongNotFoundError, SongRepository
from pop_can.catalog.song_repository import GET_SONG_SQL
from pop_can.db.database import Database

SONG_ID = 4242
PUBLISHED = datetime(2021, 3, 14, 9, 30, tzinfo=UTC)


def song_row(**overrides: object) -> dict[str, object]:
    """Build the row the query returns for a song with three credits.

    Args:
        overrides: Columns to replace.

    Returns:
        A row as the dictionary cursor would hand it back.
    """
    row: dict[str, object] = {
        "song_id": SONG_ID,
        "title": "Test Song",
        "publish_time": PUBLISHED,
        "description": "About a test.",
        "lyric": "la la la",
        "image_url": "https://example.test/cover.jpg",
        "youtube_id": "abc123",
        "credits": [
            {"role": "singer", "artist_id": 7, "name": "Ada"},
            {"role": "singer", "artist_id": 9, "name": "Ben"},
            {"role": "composer", "artist_id": 7, "name": "Ada"},
        ],
    }
    return {**row, **overrides}


@dataclass
class FakeSession:
    """What the fake database was asked, and the row it answers with.

    Attributes:
        row: The row returned to ``fetchone``; ``None`` means no such song.
        statements: Every statement executed, as text.
        params: The parameters passed with each statement.
        read_only_at_execute: ``read_only`` as seen by each statement.
    """

    row: dict[str, object] | None
    statements: list[str] = field(default_factory=list)
    params: list[object] = field(default_factory=list)
    read_only_at_execute: list[bool] = field(default_factory=list)


class FakeCursor:
    """Cursor that records statements and answers from the session."""

    def __init__(self, session: FakeSession, connection: FakeConnection) -> None:
        self.session = session
        self.connection = connection

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None

    def execute(self, query: str, params: object = None) -> None:
        """Record ``query``, its parameters and whether the session is read-only."""
        self.session.statements.append(query)
        self.session.params.append(params)
        self.session.read_only_at_execute.append(self.connection.read_only)

    def fetchone(self) -> dict[str, object] | None:
        """Return the canned row, if any."""
        return self.session.row


class FakeConnection:
    """Connection whose ``read_only`` flag is visible to the recorded statements."""

    def __init__(self, session: FakeSession) -> None:
        self.session = session
        self.read_only = False

    def cursor(self) -> FakeCursor:
        """Open a fake cursor."""
        return FakeCursor(self.session, self)


class FakeDatabase:
    """Stand-in for ``pop_can.db.database.Database``."""

    def __init__(self, session: FakeSession) -> None:
        self.session = session

    def __enter__(self) -> FakeConnection:
        return FakeConnection(self.session)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None


def repository_for(session: FakeSession) -> SongRepository:
    """Build a repository that reads from the fake database.

    Args:
        session: The session the fake database records into.

    Returns:
        A repository over the fake.
    """
    return SongRepository(cast(Database, FakeDatabase(session)))


def test_found_song_has_every_field_and_ordered_credits() -> None:
    """A row becomes a ``Song`` with its metadata and credits intact."""
    session = FakeSession(row=song_row())

    song = repository_for(session).get_song(SONG_ID)

    assert song.song_id == SONG_ID
    assert song.title == "Test Song"
    assert song.publish_time == PUBLISHED
    assert song.description == "About a test."
    assert song.lyric == "la la la"
    assert song.image_url == "https://example.test/cover.jpg"
    assert song.youtube_id == "abc123"
    assert [(c.role, c.artist_id, c.name) for c in song.credits] == [
        ("singer", 7, "Ada"),
        ("singer", 9, "Ben"),
        ("composer", 7, "Ada"),
    ]


def test_artist_with_two_roles_is_one_singer_and_two_credits() -> None:
    """Ada sings and composes: she is listed once as a singer, once per role."""
    session = FakeSession(row=song_row())

    song = repository_for(session).get_song(SONG_ID)

    assert song.singers == ["Ada", "Ben"]
    assert [c.name for c in song.credits].count("Ada") == 2


def test_missing_song_raises_not_found_with_the_id() -> None:
    """No row means the song is not in the catalog."""
    session = FakeSession(row=None)

    with pytest.raises(SongNotFoundError) as raised:
        repository_for(session).get_song(SONG_ID)

    assert raised.value.song_id == SONG_ID
    assert str(SONG_ID) in str(raised.value)


def test_song_with_no_credits_or_text_still_loads() -> None:
    """Songs without credits, lyric or description are valid, not errors."""
    session = FakeSession(
        row=song_row(
            credits=[],
            description=None,
            lyric=None,
            publish_time=None,
            image_url=None,
            youtube_id=None,
        )
    )

    song = repository_for(session).get_song(SONG_ID)

    assert song.credits == []
    assert song.singers == []
    assert song.lyric is None
    assert song.description is None
    assert song.publish_time is None


def test_blank_title_is_rejected() -> None:
    """A song without a usable title is bad data and fails loudly."""
    session = FakeSession(row=song_row(title="  "))

    with pytest.raises(ValidationError):
        repository_for(session).get_song(SONG_ID)


def test_song_is_immutable() -> None:
    """A returned song cannot be edited by accident."""
    song = repository_for(FakeSession(row=song_row())).get_song(SONG_ID)

    with pytest.raises(ValidationError):
        song.title = "Changed"  # type: ignore[misc]


def test_song_id_is_a_query_parameter_not_part_of_the_sql() -> None:
    """The id travels as a bound parameter, so it cannot alter the statement."""
    session = FakeSession(row=song_row())

    repository_for(session).get_song(SONG_ID)

    assert session.statements == [GET_SONG_SQL]
    assert "%(song_id)s" in session.statements[0]
    assert str(SONG_ID) not in session.statements[0]
    assert session.params == [{"song_id": SONG_ID}]


def test_one_read_only_select_is_run() -> None:
    """A lookup is a single SELECT inside a read-only session."""
    session = FakeSession(row=song_row())

    repository_for(session).get_song(SONG_ID)

    assert len(session.statements) == 1
    assert session.statements[0].lstrip().startswith("SELECT")
    assert "SELECT *" not in session.statements[0]
    assert session.read_only_at_execute == [True]
