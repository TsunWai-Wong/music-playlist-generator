"""Tests for the artist options of ``TextSearch.search``.

Elasticsearch is replaced by a fake that records the request it is given, so no
server is needed. What is checked is the shape of the query: preferred singers
must only add a ``should`` boost, never narrow the results, and avoided singers
must become a ``must_not``. The singers are made up.
"""

from dataclasses import dataclass, field
from typing import Any, cast

import pytest
from elasticsearch import Elasticsearch

from pop_can.search.text_search import TextSearch, build_artist_clauses

INDEX_NAME = "test-lyrics"
QUERY = "a quiet song about going home"
MAX_PASSAGES = 3
MAX_PASSAGE_LENGTH = 200
BOOST = 2.5
PREFERRED = ["Lena Harbor", "Omar Vale"]
AVOIDED = ["Mira Stone"]
UNFILTERED_QUERY = {
    "bool": {
        "must": {
            "multi_match": {
                "query": QUERY,
                "fields": ["lyric^4", "song_name"],
                "type": "best_fields",
            }
        }
    }
}


@dataclass
class FakeElasticsearch:
    """Stand-in for ``elasticsearch.Elasticsearch``.

    Attributes:
        requests: The ``(index, body)`` of every search made.
    """

    requests: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def search(self, index: str, body: dict[str, Any]) -> dict[str, Any]:
        """Record the request and answer with no hits."""
        self.requests.append((index, body))
        return {"hits": {"hits": []}}


def make_search() -> tuple[TextSearch, FakeElasticsearch]:
    """Build a ``TextSearch`` that talks to a fake Elasticsearch.

    Returns:
        The search object and the fake it uses.
    """
    fake = FakeElasticsearch()
    text_search = TextSearch(index_name=INDEX_NAME)
    text_search.es_client = cast(Elasticsearch, fake)
    return text_search, fake


def search_body(**artist_options: Any) -> dict[str, Any]:
    """Run ``search`` with the given artist options and return the request body.

    Args:
        **artist_options: Any of ``preferred_singers``, ``preferred_boost`` and
            ``avoided_singers``.

    Returns:
        The body sent to Elasticsearch.
    """
    text_search, fake = make_search()
    text_search.search(
        QUERY,
        num_results=5,
        max_passages=MAX_PASSAGES,
        max_passage_length=MAX_PASSAGE_LENGTH,
        **artist_options,
    )
    [(_, body)] = fake.requests
    return body


@pytest.mark.parametrize(
    ("preferred", "avoided"),
    [
        pytest.param(None, None, id="none"),
        pytest.param([], [], id="empty"),
        pytest.param(["", "   "], ["  "], id="blank"),
    ],
)
def test_no_singers_gives_no_clauses(
    preferred: list[str] | None, avoided: list[str] | None
) -> None:
    assert build_artist_clauses(preferred, BOOST, avoided) == {}


def test_preferred_singers_become_a_boosted_should_clause() -> None:
    clauses = build_artist_clauses(PREFERRED, BOOST, None)

    assert clauses == {"should": {"terms": {"singers": PREFERRED, "boost": BOOST}}}


def test_avoided_singers_become_a_must_not_clause() -> None:
    clauses = build_artist_clauses(None, None, AVOIDED)

    assert clauses == {"must_not": {"terms": {"singers": AVOIDED}}}


def test_preferred_and_avoided_singers_each_get_their_own_clause() -> None:
    clauses = build_artist_clauses(PREFERRED, BOOST, AVOIDED)

    assert clauses == {
        "should": {"terms": {"singers": PREFERRED, "boost": BOOST}},
        "must_not": {"terms": {"singers": AVOIDED}},
    }


def test_names_are_trimmed_and_blanks_dropped_but_case_is_kept() -> None:
    clauses = build_artist_clauses(["  KOLOR ", "", "Lena Harbor"], BOOST, ["  "])

    assert clauses == {
        "should": {"terms": {"singers": ["KOLOR", "Lena Harbor"], "boost": BOOST}}
    }


def test_boost_is_ignored_when_there_are_no_preferred_singers() -> None:
    assert build_artist_clauses(None, BOOST, AVOIDED) == {
        "must_not": {"terms": {"singers": AVOIDED}}
    }


def test_preferred_singers_without_a_boost_are_an_error() -> None:
    with pytest.raises(ValueError, match="preferred_boost"):
        build_artist_clauses(PREFERRED, None, None)


def test_search_without_artist_options_sends_the_plain_query() -> None:
    assert search_body()["query"] == UNFILTERED_QUERY


def test_preferred_singers_boost_without_restricting_the_results() -> None:
    bool_query = search_body(preferred_singers=PREFERRED, preferred_boost=BOOST)[
        "query"
    ]["bool"]

    assert bool_query["must"] == UNFILTERED_QUERY["bool"]["must"]
    assert bool_query["should"] == {"terms": {"singers": PREFERRED, "boost": BOOST}}
    assert set(bool_query) == {"must", "should"}


def test_avoided_singers_are_excluded_from_the_results() -> None:
    bool_query = search_body(avoided_singers=AVOIDED)["query"]["bool"]

    assert bool_query["must"] == UNFILTERED_QUERY["bool"]["must"]
    assert bool_query["must_not"] == {"terms": {"singers": AVOIDED}}
    assert set(bool_query) == {"must", "must_not"}


def test_preferred_and_avoided_singers_can_be_combined() -> None:
    bool_query = search_body(
        preferred_singers=PREFERRED,
        preferred_boost=BOOST,
        avoided_singers=AVOIDED,
    )["query"]["bool"]

    assert bool_query["must"] == UNFILTERED_QUERY["bool"]["must"]
    assert bool_query["should"] == {"terms": {"singers": PREFERRED, "boost": BOOST}}
    assert bool_query["must_not"] == {"terms": {"singers": AVOIDED}}


def test_artist_options_do_not_change_the_rest_of_the_request() -> None:
    plain = search_body()

    filtered = search_body(
        preferred_singers=PREFERRED,
        preferred_boost=BOOST,
        avoided_singers=AVOIDED,
    )

    assert {k: v for k, v in filtered.items() if k != "query"} == {
        k: v for k, v in plain.items() if k != "query"
    }


def test_search_with_preferred_singers_but_no_boost_is_an_error() -> None:
    with pytest.raises(ValueError, match="preferred_boost"):
        search_body(preferred_singers=PREFERRED)


def test_legacy_text_search_sends_no_artist_clauses() -> None:
    text_search, fake = make_search()

    text_search.text_search(QUERY, num_results=5)

    [(_, body)] = fake.requests
    assert body["query"] == UNFILTERED_QUERY
