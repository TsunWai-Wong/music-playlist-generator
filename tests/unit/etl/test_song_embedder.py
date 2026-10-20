"""Tests for the hubness the embed stage keeps beside each song's vector.

The stage is run against a fake database that records what it is asked, and
the embedding model is replaced by a fake that fails if it is loaded, so no
PostgreSQL or model is needed.
"""

import re
from types import TracebackType
from typing import Any, cast

import pytest

from pop_can.db.database import Database
from pop_can.etl import song_embedder
from pop_can.etl.song_embedder import UPDATE_HUBNESS_SQL, SongEmbedder
from pop_can.search.embedder import MODEL_NAME

NEIGHBOURS = 7
UPDATED_SONGS = 3549


class FakeCursor:
    """Records every statement and reports how many rows the last one changed."""

    def __init__(self, statements: list[tuple[str, dict[str, Any]]]) -> None:
        """Share the list the statements are recorded in.

        Args:
            statements: Where each statement and its parameters are appended.
        """
        self.statements = statements
        self.rowcount = UPDATED_SONGS

    def __enter__(self) -> FakeCursor:
        """Return the cursor itself."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Do nothing, so an error is not swallowed."""

    def execute(self, statement: str, parameters: dict[str, Any]) -> None:
        """Record one statement.

        Args:
            statement: The SQL.
            parameters: The values it binds.
        """
        self.statements.append((statement, parameters))


class FakeDatabase:
    """Stand-in for ``Database`` that hands out a recording cursor."""

    def __init__(self) -> None:
        """Start with nothing recorded."""
        self.statements: list[tuple[str, dict[str, Any]]] = []

    def __enter__(self) -> FakeDatabase:
        """Return the database itself, which acts as its own connection."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Do nothing, so an error is not swallowed."""

    def cursor(self) -> FakeCursor:
        """Return a cursor that records into this database."""
        return FakeCursor(self.statements)


def make_stage(
    monkeypatch: pytest.MonkeyPatch, pending: list[dict[str, Any]]
) -> tuple[SongEmbedder, FakeDatabase]:
    """Build the stage over a fake database and a fixed list of pending songs.

    Args:
        monkeypatch: Replaces the model loader with one that fails.
        pending: The songs that still need a vector.

    Returns:
        The stage and the fake database it writes to.
    """

    def refuse_to_load(*args: object, **kwargs: object) -> None:
        raise AssertionError("the embedding model must not be loaded")

    monkeypatch.setattr(song_embedder, "Embedder", refuse_to_load)
    stage = SongEmbedder(NEIGHBOURS)
    database = FakeDatabase()
    stage.db_connection = cast(Database, database)
    monkeypatch.setattr(stage, "_get_unembedded_songs", lambda: pending)
    return stage, database


def test_hubness_is_refreshed_even_when_no_song_needs_embedding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing embeddings get their hubness without being embedded again."""
    stage, database = make_stage(monkeypatch, pending=[])

    embedded = stage._execute(batch_id=1)

    assert embedded == 0
    assert database.statements == [
        (UPDATE_HUBNESS_SQL, {"neighbours": NEIGHBOURS, "model_name": MODEL_NAME})
    ]


def test_the_hubness_statement_binds_exactly_its_parameters() -> None:
    """Every placeholder has a value and every value a placeholder."""
    assert set(re.findall(r"%\((\w+)\)s", UPDATE_HUBNESS_SQL)) == {
        "neighbours",
        "model_name",
    }


def test_hubness_is_the_mean_similarity_to_the_nearest_other_songs() -> None:
    """A song is never its own neighbour, and only the nearest few are averaged."""
    assert "o.song_id <> s.song_id" in UPDATE_HUBNESS_SQL
    assert "ORDER BY o.embedding <=> s.embedding" in UPDATE_HUBNESS_SQL
    assert "LIMIT %(neighbours)s" in UPDATE_HUBNESS_SQL
    assert "avg(n.similarity)" in UPDATE_HUBNESS_SQL
    assert UPDATE_HUBNESS_SQL.count("model_name") >= 3
