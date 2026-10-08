"""Tests for the typed results of ``TextSearch.search``.

Elasticsearch is replaced by a fake that records the request it is given and
answers with canned hits, so no server is needed. The songs are made up.
"""

from dataclasses import dataclass, field
from typing import Any, cast

import pytest
from elasticsearch import Elasticsearch
from pydantic import ValidationError

from pop_can.playlist.models import SongCandidate
from pop_can.search.text_search import TextSearch

INDEX_NAME = "test-lyrics"
QUERY = "a quiet song about going home"
LYRIC = "The last bus hums beneath the rain"
MAX_PASSAGES = 3
MAX_PASSAGE_LENGTH = 200


@dataclass
class FakeElasticsearch:
    """Stand-in for ``elasticsearch.Elasticsearch``.

    Attributes:
        hits: The hits returned for every search.
        requests: The ``(index, body)`` of every search made.
    """

    hits: list[dict[str, Any]]
    requests: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def search(self, index: str, body: dict[str, Any]) -> dict[str, Any]:
        """Record the request and answer with the canned hits."""
        self.requests.append((index, body))
        return {"hits": {"hits": self.hits}}


def make_hit(
    song_id: int = 117,
    score: float = 12.5,
    source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one hit for a fictional song, as Elasticsearch would return it.

    Args:
        song_id: The song's id.
        score: The hit's ``_score``.
        source: The ``_source``; a full document, lyric included, if omitted.

    Returns:
        The hit.
    """
    if source is None:
        source = {
            "id": song_id,
            "song_name": "Night Bus Home",
            "lyric": LYRIC,
            "description_text": "A song about travelling home after a long night.",
            "singers": ["Lena Harbor"],
            "composers": ["Omar Vale"],
            "publish_time": "2009-03-14T00:00:00",
            "youtube_id": "abc123XYZ_-",
            "image_url": "https://example.com/night-bus-home.jpg",
        }
    return {"_index": INDEX_NAME, "_id": str(song_id), "_score": score, "_source": source}


def make_search(hits: list[dict[str, Any]]) -> tuple[TextSearch, FakeElasticsearch]:
    """Build a ``TextSearch`` that talks to a fake Elasticsearch.

    Args:
        hits: The hits the fake returns for every search.

    Returns:
        The search object and the fake it uses.
    """
    fake = FakeElasticsearch(hits)
    text_search = TextSearch(index_name=INDEX_NAME)
    text_search.es_client = cast(Elasticsearch, fake)
    return text_search, fake


def run_search(text_search: TextSearch, num_results: int) -> list[SongCandidate]:
    """Search for ``QUERY`` with the passage limits these tests do not care about.

    Args:
        text_search: The search to run.
        num_results: Most songs to return.

    Returns:
        The candidates found.
    """
    return text_search.search(
        QUERY,
        num_results=num_results,
        max_passages=MAX_PASSAGES,
        max_passage_length=MAX_PASSAGE_LENGTH,
    )


def test_hit_keeps_song_score_and_display_metadata() -> None:
    text_search, _ = make_search([make_hit()])

    [candidate] = run_search(text_search, num_results=5)

    assert candidate.song.song_id == 117
    assert candidate.song.title == "Night Bus Home"
    assert candidate.song.singers == ["Lena Harbor"]
    assert candidate.song.release_year == 2009
    assert candidate.song.image_url == "https://example.com/night-bus-home.jpg"
    assert candidate.song.youtube_id == "abc123XYZ_-"
    assert candidate.signals.text_score == 12.5
    assert candidate.signals.text_rank == 1


def test_hit_has_no_semantic_signal() -> None:
    text_search, _ = make_search([make_hit()])

    [candidate] = run_search(text_search, num_results=5)

    assert candidate.signals.semantic_score is None
    assert candidate.signals.semantic_rank is None
    assert candidate.signals.fused_score is None


def test_hits_are_ranked_from_one_in_response_order_with_their_scores() -> None:
    hits = [
        make_hit(song_id=30, score=9.75),
        make_hit(song_id=10, score=4.5),
        make_hit(song_id=20, score=0.125),
    ]
    text_search, _ = make_search(hits)

    candidates = run_search(text_search, num_results=3)

    assert [c.song.song_id for c in candidates] == [30, 10, 20]
    assert [c.signals.text_rank for c in candidates] == [1, 2, 3]
    assert [c.signals.text_score for c in candidates] == [9.75, 4.5, 0.125]


def test_no_hits_gives_no_candidates() -> None:
    text_search, _ = make_search([])

    assert run_search(text_search, num_results=5) == []


def test_lyrics_are_not_requested() -> None:
    text_search, fake = make_search([make_hit()])

    run_search(text_search, num_results=5)

    [(index, body)] = fake.requests
    assert index == INDEX_NAME
    assert body["_source"] == {"excludes": ["lyric"]}


def test_lyrics_are_not_returned_even_if_elasticsearch_sends_them() -> None:
    text_search, _ = make_search([make_hit()])

    [candidate] = run_search(text_search, num_results=5)

    assert LYRIC not in candidate.model_dump_json()


def test_missing_optional_fields_become_none_or_empty() -> None:
    source = {"id": 5, "song_name": "Bare Song"}
    text_search, _ = make_search([make_hit(source=source)])

    [candidate] = run_search(text_search, num_results=5)

    assert candidate.song.singers == []
    assert candidate.song.release_year is None
    assert candidate.song.image_url is None
    assert candidate.song.youtube_id is None


@pytest.mark.parametrize(
    "source",
    [
        pytest.param({"id": 5, "song_name": "  "}, id="blank-title"),
        pytest.param({"id": 5}, id="missing-title"),
        pytest.param({"song_name": "No Id"}, id="missing-id"),
    ],
)
def test_hit_without_an_id_or_title_is_an_error(source: dict[str, Any]) -> None:
    text_search, _ = make_search([make_hit(source=source)])

    with pytest.raises(ValidationError):
        run_search(text_search, num_results=5)


def test_query_asks_for_the_requested_number_of_results() -> None:
    text_search, fake = make_search([])

    run_search(text_search, num_results=7)

    [(_, body)] = fake.requests
    assert body["size"] == 7
    assert body["query"]["bool"]["must"]["multi_match"] == {
        "query": QUERY,
        "fields": ["lyric^4", "song_name"],
        "type": "best_fields",
    }


def test_text_search_still_returns_whole_documents_with_lyrics() -> None:
    hit = make_hit()
    text_search, fake = make_search([hit])

    documents = text_search.text_search(QUERY, num_results=5)

    assert documents == [hit["_source"]]
    assert documents[0]["lyric"] == LYRIC
    [(_, body)] = fake.requests
    assert body["_source"] == {"excludes": []}
    assert "highlight" not in body
