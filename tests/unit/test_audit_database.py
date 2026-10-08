"""Tests for the read-only database inventory command.

``Database`` is replaced by a fake that records every statement and answers it
from canned numbers, so no PostgreSQL server is needed.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from types import TracebackType

import psycopg
import pytest
from psycopg import sql

from scripts import audit_database

DATABASE_PASSWORD = "s3cret-pw"
ROW_COUNTS = {"raw.songs": 12, "curated.songs": 10, "curated.song_embeddings": 5}
SONG_TOTAL = 10
SONG_EMBEDDABLE = 8
NULL_LYRICS = 2
SINGERS = 4
EMBEDDED_SONGS = 5
MODEL_NAME = "test-model"
RUN_ROWS = [
    {"batch_id": 9, "stage": "embed", "status": "completed", "finished_at": None},
    {"batch_id": 8, "stage": "fetch", "status": "failed", "finished_at": None},
]


@dataclass
class FakeSession:
    """What the fake database was asked, and how it should answer.

    Attributes:
        existing: Tables that exist.
        connect_error: Raised when the connection is opened, if set.
        statements: Every statement executed, as text.
        read_only_at_execute: ``read_only`` as seen by each statement.
        conninfos: The connection string each ``Database`` was built with.
    """

    existing: set[str] = field(
        default_factory=lambda: set(audit_database.EXPECTED_TABLES)
    )
    connect_error: Exception | None = None
    statements: list[str] = field(default_factory=list)
    read_only_at_execute: list[bool] = field(default_factory=list)
    conninfos: list[str] = field(default_factory=list)

    def answer(
        self, statement: str, params: Sequence[object] | None
    ) -> list[dict[str, object]]:
        """Return the canned rows for a statement.

        Args:
            statement: The statement text.
            params: Its parameters.

        Returns:
            The rows it would produce.

        Raises:
            AssertionError: If the statement is not one the command should run.
        """
        if "to_regclass" in statement:
            assert params is not None
            return [{"present": params[0] in self.existing}]
        if statement.startswith("SELECT count(*) AS n FROM "):
            table = statement.removeprefix("SELECT count(*) AS n FROM ")
            return [{"n": ROW_COUNTS.get(table.replace('"', ""), 0)}]
        if "AS embeddable" in statement:
            row: dict[str, object] = {
                "total": SONG_TOTAL,
                "embeddable": SONG_EMBEDDABLE,
            }
            for name in audit_database.SONG_FIELDS:
                row[f"{name}_nulls"] = NULL_LYRICS if name == "lyric" else 0
                row[f"{name}_blanks"] = 1 if name == "song_name" else 0
            return [row]
        if "count(DISTINCT sar.artist_id)" in statement:
            return [{"n": SINGERS}]
        if "FROM curated.song_embeddings" in statement:
            return [{"model_name": MODEL_NAME, "songs": EMBEDDED_SONGS}]
        if "FROM etl_runs" in statement:
            return RUN_ROWS
        raise AssertionError(f"unexpected statement: {statement}")


class FakeCursor:
    """Cursor that records statements and answers them from the session."""

    def __init__(self, session: FakeSession, connection: FakeConnection) -> None:
        self.session = session
        self.connection = connection
        self.rows: list[dict[str, object]] = []

    def __enter__(self) -> FakeCursor:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None

    def execute(
        self, query: str | sql.Composable, params: Sequence[object] | None = None
    ) -> None:
        """Record ``query`` and prepare its canned rows."""
        statement = query.as_string() if isinstance(query, sql.Composable) else query
        self.session.statements.append(statement)
        self.session.read_only_at_execute.append(self.connection.read_only)
        self.rows = self.session.answer(statement, params)

    def fetchone(self) -> dict[str, object] | None:
        """Return the first prepared row, if any."""
        return self.rows[0] if self.rows else None

    def fetchall(self) -> list[dict[str, object]]:
        """Return all prepared rows."""
        return self.rows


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

    def __init__(self, conninfo: str, session: FakeSession) -> None:
        self.session = session
        session.conninfos.append(conninfo)

    def __enter__(self) -> FakeConnection:
        if self.session.connect_error is not None:
            raise self.session.connect_error
        return FakeConnection(self.session)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None


@pytest.fixture
def session(monkeypatch: pytest.MonkeyPatch) -> FakeSession:
    """Install the fake database and return its session."""
    fake_session = FakeSession()
    monkeypatch.setattr(
        audit_database,
        "Database",
        lambda conninfo: FakeDatabase(conninfo, fake_session),
    )
    monkeypatch.delenv("DATABASE_URL", raising=False)
    return fake_session


def strip_filters(statement: str) -> str:
    """Remove every ``FILTER (...)`` clause, balancing nested parentheses.

    Args:
        statement: SQL text.

    Returns:
        The statement without its ``FILTER`` clauses.
    """
    kept: list[str] = []
    index = 0
    while index < len(statement):
        if statement.startswith("FILTER (", index):
            depth = 1
            index += len("FILTER (")
            while depth:
                depth += {"(": 1, ")": -1}.get(statement[index], 0)
                index += 1
        else:
            kept.append(statement[index])
            index += 1
    return "".join(kept)


def test_ready_database_exits_zero_and_reports_counts(
    session: FakeSession, capsys: pytest.CaptureFixture[str]
) -> None:
    """A complete database gives exit 0 and a report of counts."""
    assert audit_database.main([]) == audit_database.EXIT_READY

    report = capsys.readouterr().out
    assert "MISSING" not in report
    assert re.search(r"raw\.songs\s+12\b", report)
    assert "10 songs, 8 with text to embed" in report
    assert re.search(r"lyric\s+2\s+0\b", report)
    assert f"{SINGERS} distinct artists with role 'singer'" in report
    assert (
        f"{MODEL_NAME}: 5 songs (50.0% of all songs, 62.5% of those with text)"
        in report
    )
    assert "#9 embed completed, not finished" in report
    assert "#8 fetch failed" in report


def test_missing_tables_exit_one_and_skip_dependent_sections(
    session: FakeSession, capsys: pytest.CaptureFixture[str]
) -> None:
    """A table that is not there is named, and what needs it is skipped."""
    session.existing -= {"curated.songs", "curated.song_embeddings"}

    assert audit_database.main([]) == audit_database.EXIT_NOT_READY

    report = capsys.readouterr().out
    assert re.search(r"curated\.songs\s+MISSING", report)
    assert "skipped: curated.songs is missing" in report
    assert "skipped: curated.song_embeddings is missing" in report
    assert "#9 embed completed" in report


def test_unreachable_database_exits_two_with_a_clear_message(
    session: FakeSession, capsys: pytest.CaptureFixture[str]
) -> None:
    """A failed connection explains itself and does not leak the password."""
    session.connect_error = psycopg.OperationalError(
        "connection failed: could not reach "
        f"postgresql://sunny:{DATABASE_PASSWORD}@db.internal:5432/cantopop"
    )

    assert audit_database.main([]) == audit_database.EXIT_UNAVAILABLE

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error: cannot connect to the database" in captured.err
    assert "docker compose up -d db" in captured.err
    assert DATABASE_PASSWORD not in captured.err


def test_session_is_read_only_and_every_statement_is_a_select(
    session: FakeSession,
) -> None:
    """Writes are impossible: read-only is on first, and only SELECTs run."""
    audit_database.main([])

    assert session.statements
    assert all(session.read_only_at_execute)
    assert all(s.lstrip().startswith("SELECT") for s in session.statements)


def test_no_statement_reads_song_text_directly(session: FakeSession) -> None:
    """Lyrics and descriptions appear only inside counting filters."""
    audit_database.main([])

    for statement in session.statements:
        readable = strip_filters(statement)
        assert "SELECT *" not in readable
        assert not re.search(r"\b(lyric|description_text)\b", readable), statement


def test_connect_timeout_is_added_to_the_connection_string(
    session: FakeSession,
) -> None:
    """A dead host fails after the timeout instead of hanging."""
    audit_database.main(["--connect-timeout", "3"])

    assert "connect_timeout=3" in session.conninfos[0]
