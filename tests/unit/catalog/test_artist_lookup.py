"""Tests for ``SongRepository.find_artist_id``.

``Database`` is replaced by a fake that records the statement it is given and
answers with a canned row, so no PostgreSQL server is needed. Whether the
database compares names case-sensitively is checked by hand against the local
database.
"""

from dataclasses import dataclass, field
from types import TracebackType
from typing import cast

import pytest

from pop_can.catalog import SongRepository
from pop_can.catalog.song_repository import FIND_ARTIST_ID_SQL
from pop_can.db.database import Database

ARTIST_ID = 8
ARTIST_NAME = "KOLOR"


@dataclass
class FakeSession:
    """What the fake database was asked, and the row it answers with.

    Attributes:
        row: The row returned to ``fetchone``; ``None`` means no such artist.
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

    def cursor(self, row_factory: object = None) -> FakeCursor:
        """Open a fake cursor; rows are always dictionaries, so the factory is ignored."""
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


def test_known_name_gives_its_artist_id() -> None:
    """A name in the catalog resolves to its id."""
    session = FakeSession(row={"id": ARTIST_ID})

    assert repository_for(session).find_artist_id(ARTIST_NAME) == ARTIST_ID
    assert session.params == [{"name": ARTIST_NAME}]


@pytest.mark.parametrize(
    "typed",
    [
        f"  {ARTIST_NAME}  ",
        f"\t{ARTIST_NAME}\n",
        f" {ARTIST_NAME} ",
        f"　{ARTIST_NAME}　",
    ],
    ids=["spaces", "tab and newline", "non-breaking space", "ideographic space"],
)
def test_whitespace_around_the_name_is_removed(typed: str) -> None:
    """Only the surrounding whitespace is dropped before the lookup."""
    session = FakeSession(row={"id": ARTIST_ID})

    assert repository_for(session).find_artist_id(typed) == ARTIST_ID
    assert session.params == [{"name": ARTIST_NAME}]


@pytest.mark.parametrize("typed", ["kolor", "Kolor", "Beat  Friday", "Beat Friday"])
def test_case_and_inner_spacing_are_sent_unchanged(typed: str) -> None:
    """Case and the spacing inside the name must match the catalog exactly."""
    session = FakeSession(row=None)

    repository_for(session).find_artist_id(typed)

    assert session.params == [{"name": typed}]
    lowered = session.statements[0].lower()
    assert "lower(" not in lowered
    assert "ilike" not in lowered
    assert "upper(" not in lowered


def test_unknown_name_gives_none() -> None:
    """A name that is not in the catalog gives no id, not a guess."""
    session = FakeSession(row=None)

    assert repository_for(session).find_artist_id("Nobody At All") is None


@pytest.mark.parametrize("typed", ["", "   ", "\t\n", " 　"])
def test_blank_name_gives_none_without_a_query(typed: str) -> None:
    """A blank name cannot name an artist, so the database is not asked."""
    session = FakeSession(row={"id": ARTIST_ID})

    assert repository_for(session).find_artist_id(typed) is None
    assert session.statements == []


def test_typed_text_is_a_query_parameter_not_part_of_the_sql() -> None:
    """Text from a person travels as a bound parameter, so it cannot alter the SQL."""
    hostile = "'; DROP TABLE curated.artists; --"
    session = FakeSession(row=None)

    assert repository_for(session).find_artist_id(hostile) is None

    assert session.statements == [FIND_ARTIST_ID_SQL]
    assert "%(name)s" in session.statements[0]
    assert "DROP" not in session.statements[0]
    assert session.params == [{"name": hostile}]


def test_one_read_only_select_is_run() -> None:
    """A lookup is a single SELECT inside a read-only session."""
    session = FakeSession(row={"id": ARTIST_ID})

    repository_for(session).find_artist_id(ARTIST_NAME)

    assert len(session.statements) == 1
    assert session.statements[0].lstrip().startswith("SELECT")
    assert session.read_only_at_execute == [True]
