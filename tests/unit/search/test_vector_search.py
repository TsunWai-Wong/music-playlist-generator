"""Tests for the typed results and artist options of ``VectorSearch.search``.

``Database`` is replaced by a fake that records the statement and parameters it
is given and answers with canned rows, and the embedder by one that returns a
fixed vector, so neither PostgreSQL nor the model is needed. What is checked is
the shape of the SQL: it stays parameterized, it stays scoped to one embedding
model, the artist options act before the result limit, and a search without
options is the plain nearest-songs query. That the statements return the right
songs is checked by hand against the local database. The songs are made up.
"""

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import TracebackType
from typing import Any, cast

import pytest
from pydantic import ValidationError

from pop_can.db.database import Database
from pop_can.search.embedder import MODEL_NAME, Embedder
from pop_can.search.vector_search import (
    VectorSearch,
    build_nearest_songs_sql,
)

QUERY = "a quiet song about going home"
QUERY_VECTOR = [0.25, -0.5, 1.0]
QUERY_VECTOR_LITERAL = "[0.25,-0.5,1.0]"
NUM_RESULTS = 7
NO_HUBNESS_PENALTY = 0.0
HUBNESS_PENALTY = 0.25
BOOST = 0.05
PREFERRED = ["Lena Harbor", "Omar Vale"]
AVOIDED = ["Mira Stone"]
BASE_PARAMETERS = {"query_vector", "model_name", "num_results"}
PLAIN_ORDER = "ORDER BY e.embedding <=> %(query_vector)s::vector"
OUTER_ORDER = "ORDER BY n.score + n.boost DESC"
OPTION_COMBINATIONS = [
    pytest.param(False, False, id="plain"),
    pytest.param(True, False, id="preferred"),
    pytest.param(False, True, id="avoided"),
    pytest.param(True, True, id="both"),
]


@dataclass
class FakeSession:
    """What the fake database was asked, and the rows it answers with.

    Attributes:
        rows: The rows returned for every statement.
        statements: Every statement executed, as text.
        params: The parameters passed with each statement.
    """

    rows: list[dict[str, Any]]
    statements: list[str] = field(default_factory=list)
    params: list[dict[str, Any]] = field(default_factory=list)


class FakeCursor:
    """Cursor that records statements and answers from the session."""

    def __init__(self, session: FakeSession) -> None:
        self.session = session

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
        """Record ``query`` and its parameters."""
        self.session.statements.append(query)
        self.session.params.append(params)

    def fetchall(self) -> list[dict[str, Any]]:
        """Return the canned rows."""
        return list(self.session.rows)


class FakeConnection:
    """Connection that hands out fake cursors."""

    def __init__(self, session: FakeSession) -> None:
        self.session = session

    def cursor(self) -> FakeCursor:
        """Open a fake cursor."""
        return FakeCursor(self.session)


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


@dataclass
class FakeEmbedder:
    """Stand-in for ``Embedder`` that always returns ``QUERY_VECTOR``.

    Attributes:
        queries: Every text that was encoded.
    """

    queries: list[str] = field(default_factory=list)

    def encode(self, text: str) -> list[float]:
        """Record ``text`` and return the fixed vector."""
        self.queries.append(text)
        return QUERY_VECTOR


def make_row(
    song_id: int = 117,
    score: float = 0.8125,
    boost: float = 0,
    publish_time: datetime | None = datetime(2009, 3, 14, tzinfo=UTC),
    title: str = "Night Bus Home",
) -> dict[str, Any]:
    """Build one row of the nearest-songs query for a fictional song.

    Args:
        song_id: The song's id.
        score: The row's cosine similarity.
        boost: The ranking boost the row got.
        publish_time: When the song was published, if known.
        title: The song's title.

    Returns:
        The row, as the dict cursor would return it.
    """
    return {
        "id": song_id,
        "song_name": title,
        "description_text": "A song about travelling home after a long night.",
        "publish_time": publish_time,
        "image_url": "https://example.com/night-bus-home.jpg",
        "youtube_id": "abc123XYZ_-",
        "score": score,
        "boost": boost,
        "singers": ["Lena Harbor"],
    }


def make_search(
    rows: list[dict[str, Any]], hubness_penalty: float = NO_HUBNESS_PENALTY
) -> tuple[VectorSearch, FakeSession, FakeEmbedder]:
    """Build a ``VectorSearch`` that talks to a fake database and embedder.

    Args:
        rows: The rows the fake database returns for every statement.
        hubness_penalty: How hard the search pushes down hub songs.

    Returns:
        The search object, the database session and the embedder it uses.
    """
    session = FakeSession(rows)
    embedder = FakeEmbedder()
    vector_search = VectorSearch(
        cast(Embedder, embedder), hubness_penalty, cast(Database, FakeDatabase(session))
    )
    return vector_search, session, embedder


def run_search(
    hubness_penalty: float = NO_HUBNESS_PENALTY, **artist_options: Any
) -> tuple[str, dict[str, Any]]:
    """Run ``search`` with the given artist options and return what was sent.

    Args:
        hubness_penalty: How hard the search pushes down hub songs.
        **artist_options: Any of ``preferred_singers``, ``preferred_boost`` and
            ``avoided_singers``.

    Returns:
        The statement and the parameters sent to the database.
    """
    vector_search, session, _ = make_search([], hubness_penalty)
    vector_search.search(QUERY, num_results=NUM_RESULTS, **artist_options)
    [statement] = session.statements
    [params] = session.params
    return statement, params


def options_for(boosted: bool, avoids: bool) -> dict[str, Any]:
    """Build the artist options that switch on the given parts of the query.

    Args:
        boosted: Whether to include preferred singers and their boost.
        avoids: Whether to include avoided singers.

    Returns:
        Keyword arguments for ``search``.
    """
    options: dict[str, Any] = {}
    if boosted:
        options |= {"preferred_singers": PREFERRED, "preferred_boost": BOOST}
    if avoids:
        options |= {"avoided_singers": AVOIDED}
    return options


def filter_clause(statement: str) -> str:
    """Return the part of the ``nearest`` query between ``WHERE`` and ``ORDER BY``.

    Args:
        statement: The nearest-songs statement.

    Returns:
        The predicates that decide which embeddings are considered.
    """
    start = statement.index("WHERE e.model_name")
    return statement[start : statement.index("ORDER BY", start)]


def test_row_keeps_song_score_rank_and_display_metadata() -> None:
    vector_search, _, _ = make_search([make_row()])

    [candidate] = vector_search.search(QUERY, num_results=NUM_RESULTS)

    assert candidate.song.song_id == 117
    assert candidate.song.title == "Night Bus Home"
    assert candidate.song.singers == ["Lena Harbor"]
    assert candidate.song.release_year == 2009
    assert candidate.song.image_url == "https://example.com/night-bus-home.jpg"
    assert candidate.song.youtube_id == "abc123XYZ_-"
    assert candidate.signals.semantic_score == 0.8125
    assert candidate.signals.semantic_rank == 1


def test_row_has_no_text_signals_and_no_passages() -> None:
    vector_search, _, _ = make_search([make_row()])

    [candidate] = vector_search.search(QUERY, num_results=NUM_RESULTS)

    assert candidate.signals.text_score is None
    assert candidate.signals.text_rank is None
    assert candidate.signals.fused_score is None
    assert candidate.passages == []


def test_rows_are_ranked_from_one_in_row_order_with_their_cosine_scores() -> None:
    rows = [
        make_row(song_id=30, score=0.9375),
        make_row(song_id=10, score=0.5),
        make_row(song_id=20, score=-0.0625),
    ]
    vector_search, _, _ = make_search(rows)

    candidates = vector_search.search(QUERY, num_results=3)

    assert [c.song.song_id for c in candidates] == [30, 10, 20]
    assert [c.signals.semantic_rank for c in candidates] == [1, 2, 3]
    assert [c.signals.semantic_score for c in candidates] == [0.9375, 0.5, -0.0625]


def test_score_is_kept_as_the_database_computed_it() -> None:
    vector_search, _, _ = make_search([make_row(score=1.0000001)])

    [candidate] = vector_search.search(QUERY, num_results=NUM_RESULTS)

    assert candidate.signals.semantic_score == 1.0000001


def test_boost_is_reported_only_for_songs_that_got_one() -> None:
    rows = [make_row(song_id=1, boost=BOOST), make_row(song_id=2, boost=0)]
    vector_search, _, _ = make_search(rows)

    boosted, plain = vector_search.search(QUERY, num_results=2)

    assert boosted.signals.semantic_boost == BOOST
    assert plain.signals.semantic_boost is None


def test_a_boosted_song_keeps_its_cosine_score_and_its_rank_in_row_order() -> None:
    rows = [
        make_row(song_id=1, score=0.5, boost=BOOST),
        make_row(song_id=2, score=0.52),
    ]
    vector_search, _, _ = make_search(rows)

    lifted, other = vector_search.search(QUERY, num_results=2)

    assert (lifted.signals.semantic_score, lifted.signals.semantic_rank) == (0.5, 1)
    assert (other.signals.semantic_score, other.signals.semantic_rank) == (0.52, 2)


def test_no_rows_gives_no_candidates() -> None:
    vector_search, _, _ = make_search([])

    assert vector_search.search(QUERY, num_results=NUM_RESULTS) == []


def test_song_without_a_publish_time_has_no_release_year() -> None:
    vector_search, _, _ = make_search([make_row(publish_time=None)])

    [candidate] = vector_search.search(QUERY, num_results=NUM_RESULTS)

    assert candidate.song.release_year is None


def test_row_without_a_usable_title_is_an_error() -> None:
    vector_search, _, _ = make_search([make_row(title="  ")])

    with pytest.raises(ValidationError):
        vector_search.search(QUERY, num_results=NUM_RESULTS)


def test_query_is_encoded_once_and_sent_as_a_pgvector_literal() -> None:
    vector_search, session, embedder = make_search([])

    vector_search.search(QUERY, num_results=NUM_RESULTS)

    assert embedder.queries == [QUERY]
    [params] = session.params
    assert params["query_vector"] == QUERY_VECTOR_LITERAL
    assert params["num_results"] == NUM_RESULTS


def test_search_without_options_is_the_plain_nearest_songs_query() -> None:
    statement, params = run_search()

    assert statement == build_nearest_songs_sql(boosted=False, avoids=False)
    assert set(params) == BASE_PARAMETERS
    assert "EXISTS" not in statement
    assert "ANY(" not in statement
    assert "0 AS boost" in statement
    assert filter_clause(statement).strip() == "WHERE e.model_name = %(model_name)s"
    assert statement.count(PLAIN_ORDER) == 1
    assert "ORDER BY (" not in statement
    assert statement.rstrip().endswith(OUTER_ORDER)


@pytest.mark.parametrize(("boosted", "avoids"), OPTION_COMBINATIONS)
def test_every_placeholder_has_a_parameter_and_every_parameter_a_placeholder(
    boosted: bool, avoids: bool
) -> None:
    statement, params = run_search(**options_for(boosted, avoids))

    assert set(re.findall(r"%\((\w+)\)s", statement)) == set(params)


@pytest.mark.parametrize(("boosted", "avoids"), OPTION_COMBINATIONS)
def test_the_embedding_model_is_scoped_before_the_limit(
    boosted: bool, avoids: bool
) -> None:
    statement, params = run_search(**options_for(boosted, avoids))

    assert params["model_name"] == MODEL_NAME
    assert "WHERE e.model_name = %(model_name)s" in statement
    assert statement.index("%(model_name)s") < statement.index("LIMIT")


@pytest.mark.parametrize(("boosted", "avoids"), OPTION_COMBINATIONS)
def test_every_statement_ends_with_the_same_outer_ordering(
    boosted: bool, avoids: bool
) -> None:
    statement, _ = run_search(**options_for(boosted, avoids))

    assert statement.rstrip().endswith(OUTER_ORDER)
    assert statement.count("ORDER BY") == 2


def test_avoided_singers_are_excluded_before_the_limit() -> None:
    statement, params = run_search(avoided_singers=AVOIDED)

    assert params["avoided_singers"] == AVOIDED
    assert "preferred_singers" not in params
    assert "AND NOT EXISTS" in filter_clause(statement)
    assert "r.role_name = 'singer'" in filter_clause(statement)
    assert "a.name = ANY(%(avoided_singers)s)" in filter_clause(statement)
    assert statement.index("%(avoided_singers)s") < statement.index("LIMIT")
    assert statement.count(PLAIN_ORDER) == 1


def test_preferred_singers_boost_without_restricting_the_results() -> None:
    statement, params = run_search(preferred_singers=PREFERRED, preferred_boost=BOOST)

    assert params["preferred_singers"] == PREFERRED
    assert params["preferred_boost"] == BOOST
    assert "avoided_singers" not in params
    assert filter_clause(statement).strip() == "WHERE e.model_name = %(model_name)s"
    assert "CASE WHEN EXISTS" in statement
    assert "THEN %(preferred_boost)s ELSE 0 END AS boost" in statement
    assert statement.index("%(preferred_singers)s") < statement.index("LIMIT")


def test_preferred_singers_order_by_distance_minus_the_boost_before_the_limit() -> None:
    statement, _ = run_search(preferred_singers=PREFERRED, preferred_boost=BOOST)

    order_by = statement[statement.index("ORDER BY") : statement.index("LIMIT")]
    assert order_by.startswith(
        "ORDER BY (e.embedding <=> %(query_vector)s::vector) - CASE"
    )
    assert "%(preferred_singers)s" in order_by
    assert "%(preferred_boost)s" in order_by


def test_preferred_and_avoided_singers_can_be_combined() -> None:
    statement, params = run_search(
        preferred_singers=PREFERRED, preferred_boost=BOOST, avoided_singers=AVOIDED
    )

    assert set(params) == BASE_PARAMETERS | {
        "preferred_singers",
        "preferred_boost",
        "avoided_singers",
    }
    assert "AND NOT EXISTS" in filter_clause(statement)
    assert "CASE WHEN EXISTS" in statement


def test_singer_names_are_trimmed_and_blanks_dropped_but_case_is_kept() -> None:
    _, params = run_search(
        preferred_singers=["  KOLOR ", "", "Lena Harbor"],
        preferred_boost=BOOST,
        avoided_singers=["  mira stone ", "  "],
    )

    assert params["preferred_singers"] == ["KOLOR", "Lena Harbor"]
    assert params["avoided_singers"] == ["mira stone"]


@pytest.mark.parametrize(
    ("preferred", "avoided"),
    [
        pytest.param(None, None, id="none"),
        pytest.param([], [], id="empty"),
        pytest.param(["", "   "], ["  "], id="blank"),
    ],
)
def test_no_usable_singers_is_the_plain_query(
    preferred: list[str] | None, avoided: list[str] | None
) -> None:
    statement, params = run_search(
        preferred_singers=preferred, preferred_boost=BOOST, avoided_singers=avoided
    )

    assert statement == build_nearest_songs_sql(False, False)
    assert set(params) == BASE_PARAMETERS


def test_a_boost_without_preferred_singers_is_ignored() -> None:
    statement, params = run_search(preferred_boost=BOOST, avoided_singers=AVOIDED)

    assert statement == build_nearest_songs_sql(boosted=False, avoids=True)
    assert "preferred_boost" not in params


def test_preferred_singers_without_a_boost_are_an_error_and_nothing_is_run() -> None:
    vector_search, session, _ = make_search([make_row()])

    with pytest.raises(ValueError, match="preferred_boost"):
        vector_search.search(
            QUERY, num_results=NUM_RESULTS, preferred_singers=PREFERRED
        )

    assert session.statements == []


def test_typed_text_is_a_query_parameter_not_part_of_the_sql() -> None:
    hostile = "'; DROP TABLE curated.artists; --"

    statement, params = run_search(
        preferred_singers=[hostile], preferred_boost=BOOST, avoided_singers=[hostile]
    )

    assert "DROP" not in statement
    assert hostile not in statement
    assert params["preferred_singers"] == [hostile]
    assert params["avoided_singers"] == [hostile]


def test_without_a_hubness_penalty_the_statement_never_mentions_hubness() -> None:
    statement, params = run_search(NO_HUBNESS_PENALTY)

    assert "hubness" not in statement
    assert "hubness_penalty" not in params


def test_a_hubness_penalty_ranks_by_distance_plus_the_penalty_times_hubness() -> None:
    statement, params = run_search(HUBNESS_PENALTY)

    order_by = statement[statement.index("ORDER BY") : statement.index("LIMIT")]
    assert params["hubness_penalty"] == HUBNESS_PENALTY
    assert order_by.startswith(
        "ORDER BY (e.embedding <=> %(query_vector)s::vector)"
        " - (-%(hubness_penalty)s * COALESCE(e.hubness, 0))"
    )
    assert "(-%(hubness_penalty)s * COALESCE(e.hubness, 0)) AS boost" in statement
    assert statement.rstrip().endswith(OUTER_ORDER)


def test_a_song_without_stored_hubness_is_not_penalized() -> None:
    statement, _ = run_search(HUBNESS_PENALTY)

    assert "COALESCE(e.hubness, 0)" in statement


def test_a_hubness_penalty_and_preferred_singers_add_up_in_one_boost() -> None:
    statement, params = run_search(
        HUBNESS_PENALTY, preferred_singers=PREFERRED, preferred_boost=BOOST
    )

    assert params["hubness_penalty"] == HUBNESS_PENALTY
    assert params["preferred_boost"] == BOOST
    assert set(re.findall(r"%\((\w+)\)s", statement)) == set(params)
    assert (
        "ELSE 0 END + (-%(hubness_penalty)s * COALESCE(e.hubness, 0))) AS boost"
        in statement
    )
    assert statement.count("ORDER BY") == 2


def test_the_penalty_is_reported_as_a_boost_and_leaves_the_cosine_score_alone() -> None:
    vector_search, _, _ = make_search(
        [make_row(score=0.6, boost=-0.05)], HUBNESS_PENALTY
    )

    [candidate] = vector_search.search(QUERY, num_results=NUM_RESULTS)

    assert candidate.signals.semantic_score == 0.6
    assert candidate.signals.semantic_boost == -0.05


def test_another_table_and_model_are_searched_when_asked_for() -> None:
    session = FakeSession([])
    vector_search = VectorSearch(
        cast(Embedder, FakeEmbedder()),
        NO_HUBNESS_PENALTY,
        cast(Database, FakeDatabase(session)),
        table="curated.song_embeddings_3072",
        model_name="gemini-test",
    )

    vector_search.search(QUERY, num_results=NUM_RESULTS)

    [statement] = session.statements
    [params] = session.params
    assert "FROM curated.song_embeddings_3072 e" in statement
    assert not re.search(r"curated\.song_embeddings\b(?!_)", statement)
    assert params["model_name"] == "gemini-test"


def test_the_default_search_is_the_local_models_table() -> None:
    statement, params = run_search()

    assert "FROM curated.song_embeddings e" in statement
    assert params["model_name"] == MODEL_NAME


@pytest.mark.parametrize("table", ["songs", "curated.songs; DROP TABLE x", "A.b", ""])
def test_a_table_that_is_not_a_plain_name_is_refused(table: str) -> None:
    with pytest.raises(ValueError, match="not a plain schema.table name"):
        VectorSearch(cast(Embedder, FakeEmbedder()), NO_HUBNESS_PENALTY, table=table)
    with pytest.raises(ValueError, match="not a plain schema.table name"):
        build_nearest_songs_sql(False, False, table=table)
