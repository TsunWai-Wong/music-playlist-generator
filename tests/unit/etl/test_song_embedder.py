"""Tests for the hubness the embed stage keeps beside each song's vector.

The stage is run against a fake database that records what it is asked, and
the embedding model is replaced by a fake that fails if it is loaded, so no
PostgreSQL or model is needed.
"""

import re
from types import TracebackType
from typing import Any, cast

import pytest
from pydantic import SecretStr

from pop_can.config import Settings
from pop_can.db.database import Database
from pop_can.etl import song_embedder
from pop_can.etl.song_embedder import (
    DEFAULT_TABLE,
    GEMINI_TABLE,
    UPDATE_HUBNESS_SQL,
    SongEmbedder,
    build_gemini_song_embedder,
    check_table_name,
    hubness_sql,
)
from pop_can.search.embedder import DOCUMENT_PROMPT, MODEL_NAME
from pop_can.search.gemini_embedder import GeminiEmbedder

NEIGHBOURS = 7
UPDATED_SONGS = 3549


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove every settings variable so tests see only the values they build."""
    for field_name in Settings.model_fields:
        monkeypatch.delenv(field_name.upper(), raising=False)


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


class RecordingEmbedder:
    """An embedder that records the size of every batch it is given."""

    def __init__(self) -> None:
        """Start with no batches seen."""
        self.batch_sizes: list[int] = []
        self.prompts: list[str] = []

    def encode_batch(self, texts: list[str], prompt: str) -> list[list[float]]:
        """Record the batch and return one short vector per text.

        Args:
            texts: The texts to embed.
            prompt: The prefix for the texts.

        Returns:
            One vector per text.
        """
        self.batch_sizes.append(len(texts))
        self.prompts.append(prompt)
        return [[0.5, 0.5] for _ in texts]


def make_custom_stage(**options: Any) -> tuple[SongEmbedder, FakeDatabase]:
    """Build a stage for another table over a fake database.

    Args:
        options: Arguments for ``SongEmbedder`` after the hubness neighbours.

    Returns:
        The stage and the fake database it writes to.
    """
    stage = SongEmbedder(NEIGHBOURS, **options)
    database = FakeDatabase()
    stage.db_connection = cast(Database, database)
    return stage, database


def test_the_hubness_statement_names_the_table_it_is_built_for() -> None:
    assert hubness_sql(DEFAULT_TABLE) == UPDATE_HUBNESS_SQL
    other = hubness_sql(GEMINI_TABLE)

    assert other.count(GEMINI_TABLE) == 3
    assert not re.search(r"curated\.song_embeddings\b(?!_)", other)
    assert set(re.findall(r"%\((\w+)\)s", other)) == {"neighbours", "model_name"}


@pytest.mark.parametrize(
    "table",
    ["songs", "curated.songs; DROP TABLE x", "Curated.Songs", "curated.", "a.b.c", ""],
)
def test_only_a_plain_schema_and_table_name_goes_into_sql(table: str) -> None:
    with pytest.raises(ValueError, match="not a plain schema.table name"):
        check_table_name(table)
    with pytest.raises(ValueError, match="not a plain schema.table name"):
        SongEmbedder(NEIGHBOURS, table=table)


def test_hubness_is_refreshed_in_the_table_and_under_the_model_it_was_given() -> None:
    stage, database = make_custom_stage(table=GEMINI_TABLE, model_name="gemini-test")

    stage._update_hubness(batch_id=1)

    assert database.statements == [
        (
            hubness_sql(GEMINI_TABLE),
            {"neighbours": NEIGHBOURS, "model_name": "gemini-test"},
        )
    ]


def test_songs_are_embedded_in_batches_of_the_size_it_was_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedder = RecordingEmbedder()
    stage, _ = make_custom_stage(embedder=embedder, batch_size=2)
    songs = [
        {"id": n, "source_text": f"text {n}", "source_sha": b"x"} for n in range(5)
    ]
    monkeypatch.setattr(stage, "_get_unembedded_songs", lambda: songs)
    stored: list[int] = []
    monkeypatch.setattr(
        stage,
        "_store_embeddings",
        lambda chunk, vectors, batch_id: stored.append(len(chunk)),
    )

    embedded = stage._embed_pending(batch_id=1)

    assert embedded == 5
    assert embedder.batch_sizes == [2, 2, 1]
    assert embedder.prompts == [DOCUMENT_PROMPT] * 3
    assert stored == [2, 2, 1]


def test_vectors_are_stored_in_the_table_under_the_model_name() -> None:
    stage, database = make_custom_stage(table=GEMINI_TABLE, model_name="gemini-test")
    song = {"id": 7, "source_text": "text", "source_sha": b"sha"}

    stage._store_embeddings([song], [[0.25, 0.75]], batch_id=3)

    [(statement, parameters)] = database.statements
    assert f"INSERT INTO {GEMINI_TABLE}" in statement
    assert parameters == (7, "gemini-test", "[0.25,0.75]", b"sha", 3)


def test_the_default_stage_still_uses_the_local_model_and_its_table() -> None:
    stage, database = make_custom_stage()

    stage._store_embeddings([{"id": 1, "source_sha": b"s"}], [[1.0]], batch_id=1)

    [(statement, parameters)] = database.statements
    assert "INSERT INTO curated.song_embeddings\n" in statement
    assert cast(tuple[Any, ...], parameters)[1] == MODEL_NAME


def test_the_gemini_stage_stores_in_its_own_table_with_the_settings_limits() -> None:
    settings = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("test-key"),
        embedding_model="gemini-test",
        embedding_batch_size=5,
        hubness_neighbours=4,
    )

    stage = build_gemini_song_embedder(settings)

    assert stage._table == "curated.song_embeddings_3072"
    assert stage._model_name == "gemini-test"
    assert stage._batch_size == 5
    assert stage._hubness_neighbours == 4
    assert isinstance(stage._embedder, GeminiEmbedder)


def test_the_gemini_stage_needs_a_key_and_a_model() -> None:
    with pytest.raises(ValueError, match="EMBEDDING_MODEL and GEMINI_API_KEY"):
        build_gemini_song_embedder(Settings(_env_file=None))
