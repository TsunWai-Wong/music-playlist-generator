"""Tests for ``VectorSearch.get_similar_songs`` and ``SongRepository.get_embedding``.

``Database`` is replaced by a fake that records every statement and parameter set
it is given and answers with canned rows: one row for the seed's embedding
lookup, and a list of rows for the nearest-songs query. The embedder is replaced
by one that fails if it is used, because a seed song is searched for with its
stored vector and nothing is encoded. What is checked is the shape of the SQL
(parameterized, scoped to one embedding model, the seed and avoided singers
excluded before the limit) and what happens for a seed that is missing or has no
embedding. That the statements return the right songs is checked by hand against
the local database. The songs are made up.
"""

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import TracebackType
from typing import Any, cast

import pytest

from pop_can.catalog import SongNotFoundError, SongRepository
from pop_can.catalog.song_repository import GET_EMBEDDING_SQL
from pop_can.db.database import Database
from pop_can.playlist.models import SimilarSongsStatus
from pop_can.search.embedder import MODEL_NAME, Embedder
from pop_can.search.vector_search import VectorSearch, build_nearest_songs_sql

SEED_ID = 117
NUM_RESULTS = 7
NO_HUBNESS_PENALTY = 0.0
HUBNESS_PENALTY = 0.25
SEED_VECTOR = [0.25, -0.5, 1.0]
SEED_VECTOR_LITERAL = "[0.25,-0.5,1.0]"
AVOIDED = ["Mira Stone"]
BASE_PARAMETERS = {"query_vector", "model_name", "num_results", "excluded_song_id"}
EXCLUDE_SEED = "AND e.song_id <> %(excluded_song_id)s"


@dataclass
class FakeSession:
    """What the fake database was asked, and what it answers with.

    Attributes:
        embedding_row: The row returned to ``fetchone``; ``None`` means the song
            does not exist.
        rows: The rows returned to ``fetchall``.
        statements: Every statement executed, as text.
        params: The parameters passed with each statement.
        read_only_at_execute: ``read_only`` as seen by each statement.
    """

    embedding_row: dict[str, Any] | None = field(
        default_factory=lambda: {"embedding": SEED_VECTOR}
    )
    rows: list[dict[str, Any]] = field(default_factory=list)
    statements: list[str] = field(default_factory=list)
    params: list[dict[str, Any]] = field(default_factory=list)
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

    def execute(self, query: str, params: dict[str, Any]) -> None:
        """Record ``query``, its parameters and whether the session is read-only."""
        self.session.statements.append(query)
        self.session.params.append(params)
        self.session.read_only_at_execute.append(self.connection.read_only)

    def fetchone(self) -> dict[str, Any] | None:
        """Return the canned embedding row, if any."""
        return self.session.embedding_row

    def fetchall(self) -> list[dict[str, Any]]:
        """Return the canned neighbour rows."""
        return list(self.session.rows)


class FakeConnection:
    """Connection whose ``read_only`` flag is visible to the recorded statements."""

    def __init__(self, session: FakeSession) -> None:
        self.session = session
        self.read_only = False

    def cursor(self, row_factory: object = None) -> FakeCursor:
        """Open a fake cursor; rows are always dicts, so ``row_factory`` is unused."""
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


class UnusedEmbedder:
    """Stand-in for ``Embedder`` that fails if anything is encoded."""

    def encode(self, text: str) -> list[float]:
        """Fail: a seed song is searched for with its stored vector."""
        raise AssertionError(f"Nothing should be encoded, got {text!r}.")


class FixedEmbedder:
    """Stand-in for ``Embedder`` that always returns ``SEED_VECTOR``."""

    def encode(self, text: str) -> list[float]:
        """Return the fixed vector."""
        return SEED_VECTOR


def make_row(
    song_id: int = 204,
    score: float = 0.8125,
    title: str = "Last Train Out",
) -> dict[str, Any]:
    """Build one row of the nearest-songs query for a fictional song.

    Args:
        song_id: The song's id.
        score: The row's cosine similarity to the seed.
        title: The song's title.

    Returns:
        The row, as the dict cursor would return it.
    """
    return {
        "id": song_id,
        "song_name": title,
        "description_text": "A song about the last train home.",
        "publish_time": datetime(2011, 6, 1, tzinfo=UTC),
        "image_url": "https://example.com/last-train-out.jpg",
        "youtube_id": "xyz987ABC_-",
        "score": score,
        "boost": 0,
        "singers": ["Omar Vale"],
    }


def make_search(session: FakeSession) -> VectorSearch:
    """Build a ``VectorSearch`` that talks to a fake database.

    Args:
        session: The session the fake database records into.

    Returns:
        The search object.
    """
    return VectorSearch(
        cast(Embedder, UnusedEmbedder()),
        NO_HUBNESS_PENALTY,
        cast(Database, FakeDatabase(session)),
    )


def make_repository(session: FakeSession) -> SongRepository:
    """Build a repository that reads from the fake database.

    Args:
        session: The session the fake database records into.

    Returns:
        The repository.
    """
    return SongRepository(cast(Database, FakeDatabase(session)))


def run_similar(
    avoided_singers: list[str] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Run ``get_similar_songs`` and return the nearest-songs query it sent.

    Args:
        avoided_singers: Singers whose songs must not be returned.

    Returns:
        The statement and the parameters of the neighbour query, which is the
        second thing sent after the embedding lookup.
    """
    session = FakeSession()
    make_search(session).get_similar_songs(
        SEED_ID, NUM_RESULTS, avoided_singers=avoided_singers
    )
    return session.statements[1], session.params[1]


def filter_clause(statement: str) -> str:
    """Return the part of the ``nearest`` query between ``WHERE`` and ``ORDER BY``.

    Args:
        statement: The nearest-songs statement.

    Returns:
        The predicates that decide which embeddings are considered.
    """
    start = statement.index("WHERE e.model_name")
    return statement[start : statement.index("ORDER BY", start)]


def test_neighbours_are_ranked_from_one_with_their_cosine_scores() -> None:
    rows = [
        make_row(song_id=30, score=0.9375),
        make_row(song_id=10, score=0.5),
        make_row(song_id=20, score=-0.0625),
    ]

    result = make_search(FakeSession(rows=rows)).get_similar_songs(SEED_ID, 3)

    assert result.seed_song_id == SEED_ID
    assert result.status is SimilarSongsStatus.FOUND
    candidates = result.candidates
    assert [c.song.song_id for c in candidates] == [30, 10, 20]
    assert [c.signals.semantic_rank for c in candidates] == [1, 2, 3]
    assert [c.signals.semantic_score for c in candidates] == [0.9375, 0.5, -0.0625]


def test_a_neighbour_keeps_its_display_metadata_and_has_no_other_signals() -> None:
    session = FakeSession(rows=[make_row()])

    [candidate] = make_search(session).get_similar_songs(SEED_ID, 1).candidates

    assert candidate.song.title == "Last Train Out"
    assert candidate.song.singers == ["Omar Vale"]
    assert candidate.song.release_year == 2011
    assert candidate.signals.semantic_boost is None
    assert candidate.signals.text_score is None
    assert candidate.signals.text_rank is None
    assert candidate.signals.fused_score is None
    assert candidate.passages == []


def test_a_seed_with_no_neighbours_is_found_with_no_candidates() -> None:
    result = make_search(FakeSession(rows=[])).get_similar_songs(SEED_ID, NUM_RESULTS)

    assert result.status is SimilarSongsStatus.FOUND
    assert result.candidates == []


def test_the_stored_vector_is_the_query_and_nothing_is_encoded() -> None:
    _, params = run_similar()

    assert params["query_vector"] == SEED_VECTOR_LITERAL
    assert params["num_results"] == NUM_RESULTS


def test_the_seed_is_excluded_before_the_limit() -> None:
    statement, params = run_similar()

    assert params["excluded_song_id"] == SEED_ID
    assert EXCLUDE_SEED in filter_clause(statement)
    assert statement.index("%(excluded_song_id)s") < statement.index("LIMIT")
    assert statement.count("ORDER BY") == 2


def test_the_statement_is_the_shared_one_with_only_the_seed_filter_added() -> None:
    statement, _ = run_similar()

    assert statement == build_nearest_songs_sql(
        boosted=False, avoids=False, excludes_song=True
    )


def test_avoided_singers_are_excluded_alongside_the_seed_before_the_limit() -> None:
    statement, params = run_similar(avoided_singers=AVOIDED)

    assert params["avoided_singers"] == AVOIDED
    assert params["excluded_song_id"] == SEED_ID
    assert EXCLUDE_SEED in filter_clause(statement)
    assert "AND NOT EXISTS" in filter_clause(statement)
    assert "a.name = ANY(%(avoided_singers)s)" in filter_clause(statement)
    assert statement.index("%(avoided_singers)s") < statement.index("LIMIT")


def test_there_is_no_preferred_singer_boost() -> None:
    statement, params = run_similar(avoided_singers=AVOIDED)

    assert "preferred" not in statement
    assert "preferred_singers" not in params
    assert "0 AS boost" in statement


@pytest.mark.parametrize("avoided", [None, AVOIDED], ids=["plain", "avoided"])
def test_every_placeholder_has_a_parameter_and_every_parameter_a_placeholder(
    avoided: list[str] | None,
) -> None:
    statement, params = run_similar(avoided_singers=avoided)

    assert set(re.findall(r"%\((\w+)\)s", statement)) == set(params)
    assert BASE_PARAMETERS <= set(params)


@pytest.mark.parametrize("avoided", [None, AVOIDED], ids=["plain", "avoided"])
def test_the_embedding_model_is_scoped_before_the_limit(
    avoided: list[str] | None,
) -> None:
    statement, params = run_similar(avoided_singers=avoided)

    assert params["model_name"] == MODEL_NAME
    assert "WHERE e.model_name = %(model_name)s" in statement
    assert statement.index("%(model_name)s") < statement.index("LIMIT")


def test_avoided_names_are_trimmed_and_blanks_dropped_but_case_is_kept() -> None:
    _, params = run_similar(avoided_singers=["  mira stone ", "  "])

    assert params["avoided_singers"] == ["mira stone"]


def test_typed_text_is_a_query_parameter_not_part_of_the_sql() -> None:
    hostile = "'; DROP TABLE curated.artists; --"

    statement, params = run_similar(avoided_singers=[hostile])

    assert "DROP" not in statement
    assert hostile not in statement
    assert params["avoided_singers"] == [hostile]


def test_the_embedding_lookup_is_parameterized_scoped_and_read_only() -> None:
    session = FakeSession()

    make_search(session).get_similar_songs(SEED_ID, NUM_RESULTS)

    assert session.statements[0] == GET_EMBEDDING_SQL
    assert session.params[0] == {"song_id": SEED_ID, "model_name": MODEL_NAME}
    assert session.read_only_at_execute[0] is True


def test_a_seed_that_is_not_in_the_catalog_gives_a_status_and_runs_no_search() -> None:
    session = FakeSession(embedding_row=None, rows=[make_row()])

    result = make_search(session).get_similar_songs(SEED_ID, NUM_RESULTS)

    assert result.seed_song_id == SEED_ID
    assert result.status is SimilarSongsStatus.SEED_NOT_FOUND
    assert result.candidates == []
    assert session.statements == [GET_EMBEDDING_SQL]


def test_a_seed_without_an_embedding_gives_a_status_and_runs_no_search() -> None:
    session = FakeSession(embedding_row={"embedding": None}, rows=[make_row()])

    result = make_search(session).get_similar_songs(SEED_ID, NUM_RESULTS)

    assert result.seed_song_id == SEED_ID
    assert result.status is SimilarSongsStatus.SEED_NOT_EMBEDDED
    assert result.candidates == []
    assert session.statements == [GET_EMBEDDING_SQL]


def test_search_by_text_does_not_exclude_any_song() -> None:
    session = FakeSession()
    search = VectorSearch(
        cast(Embedder, FixedEmbedder()),
        NO_HUBNESS_PENALTY,
        cast(Database, FakeDatabase(session)),
    )

    search.search("a quiet song about going home", num_results=NUM_RESULTS)

    [statement] = session.statements
    [params] = session.params
    assert statement == build_nearest_songs_sql(boosted=False, avoids=False)
    assert "excluded_song_id" not in statement
    assert "excluded_song_id" not in params


def test_similar_songs_are_not_penalized_for_hubness_even_when_search_is() -> None:
    session = FakeSession()
    search = VectorSearch(
        cast(Embedder, UnusedEmbedder()),
        HUBNESS_PENALTY,
        cast(Database, FakeDatabase(session)),
    )

    search.get_similar_songs(SEED_ID, num_results=NUM_RESULTS)

    [_, statement] = session.statements
    assert "hubness" not in statement


def test_get_embedding_returns_the_stored_vector() -> None:
    repository = make_repository(FakeSession())

    assert repository.get_embedding(SEED_ID, MODEL_NAME) == SEED_VECTOR


def test_get_embedding_is_none_for_a_song_without_one() -> None:
    session = FakeSession(embedding_row={"embedding": None})

    assert make_repository(session).get_embedding(SEED_ID, MODEL_NAME) is None


def test_get_embedding_of_a_missing_song_is_an_error() -> None:
    session = FakeSession(embedding_row=None)

    with pytest.raises(SongNotFoundError) as caught:
        make_repository(session).get_embedding(SEED_ID, MODEL_NAME)

    assert caught.value.song_id == SEED_ID
