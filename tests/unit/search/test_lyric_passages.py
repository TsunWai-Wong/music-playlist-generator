"""Tests for the evidence passages ``TextSearch.search`` attaches to candidates.

Elasticsearch is replaced by a fake that records the request it is given and
answers with canned hits, some of them carrying a ``highlight`` block as the
real server would. No server is needed. The songs are made up.
"""

from dataclasses import dataclass, field
from typing import Any, cast

import pytest
from elasticsearch import Elasticsearch

from pop_can.playlist.models import LyricPassage, PassageSource
from pop_can.search.text_search import (
    HIGHLIGHT_END,
    HIGHLIGHT_START,
    TextSearch,
    clean_passage,
)

INDEX_NAME = "test-lyrics"
QUERY = "a quiet song about going home"
LYRIC = "The last bus hums beneath the rain. " * 30
DESCRIPTION = "A quiet song about travelling home after a long night."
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


def mark(text: str) -> str:
    """Wrap ``text`` in the markers Elasticsearch puts around a match."""
    return f"{HIGHLIGHT_START}{text}{HIGHLIGHT_END}"


def make_hit(
    highlight: dict[str, list[str]] | None = None,
    description: str | None = DESCRIPTION,
) -> dict[str, Any]:
    """Build a hit for a fictional song whose ``_source`` holds a long lyric.

    Args:
        highlight: The ``highlight`` block; the hit has none if omitted, as
            when only the title matched.
        description: The song's description; the key is absent if ``None``.

    Returns:
        The hit.
    """
    source: dict[str, Any] = {"id": 117, "song_name": "Night Bus Home", "lyric": LYRIC}
    if description is not None:
        source["description_text"] = description
    hit: dict[str, Any] = {
        "_index": INDEX_NAME,
        "_id": "117",
        "_score": 12.5,
        "_source": source,
    }
    if highlight is not None:
        hit["highlight"] = highlight
    return hit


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


def passages_for(
    hit: dict[str, Any],
    max_passages: int = MAX_PASSAGES,
    max_length: int = MAX_PASSAGE_LENGTH,
) -> list[LyricPassage]:
    """Search, with ``hit`` as the only result, and return its passages.

    Args:
        hit: The hit the fake Elasticsearch returns.
        max_passages: Most passages to keep.
        max_length: Most characters in each passage.

    Returns:
        The passages of the one candidate found.
    """
    text_search, _ = make_search([hit])
    [candidate] = text_search.search(
        QUERY,
        num_results=1,
        max_passages=max_passages,
        max_passage_length=max_length,
    )
    return candidate.passages


def test_request_asks_for_highlighted_lyric_and_description() -> None:
    text_search, fake = make_search([])

    text_search.search(QUERY, num_results=7, max_passages=4, max_passage_length=120)

    [(_, body)] = fake.requests
    fragments = {"fragment_size": 120, "number_of_fragments": 4}
    assert body["highlight"] == {
        "pre_tags": [HIGHLIGHT_START],
        "post_tags": [HIGHLIGHT_END],
        "require_field_match": False,
        "fields": {"lyric": fragments, "description_text": fragments},
    }


def test_highlighting_does_not_change_the_query_or_return_lyrics() -> None:
    text_search, fake = make_search([])

    text_search.search(QUERY, num_results=7, max_passages=4, max_passage_length=120)

    [(_, body)] = fake.requests
    assert body["size"] == 7
    assert body["_source"] == {"excludes": ["lyric"]}
    assert body["query"]["bool"]["must"]["multi_match"] == {
        "query": QUERY,
        "fields": ["lyric^4", "song_name"],
        "type": "best_fields",
    }


def test_lyric_fragments_become_numbered_plain_text_passages() -> None:
    hit = make_hit(
        highlight={
            "lyric": [
                f"The last {mark('bus')} hums\nbeneath the rain",
                f"A {mark('quiet')}   street\n\nafter midnight",
            ]
        }
    )

    passages = passages_for(hit)

    assert passages == [
        LyricPassage(
            passage_id="p1",
            source=PassageSource.LYRIC,
            text="The last bus hums beneath the rain",
        ),
        LyricPassage(
            passage_id="p2",
            source=PassageSource.LYRIC,
            text="A quiet street after midnight",
        ),
    ]


def test_description_fragments_follow_the_lyric_fragments() -> None:
    hit = make_hit(
        highlight={
            "description_text": [f"A {mark('quiet')} song"],
            "lyric": [f"The last {mark('bus')} hums"],
        }
    )

    passages = passages_for(hit)

    assert [(p.passage_id, p.source, p.text) for p in passages] == [
        ("p1", PassageSource.LYRIC, "The last bus hums"),
        ("p2", PassageSource.DESCRIPTION, "A quiet song"),
    ]


def test_passage_count_is_capped_and_lyric_comes_first() -> None:
    hit = make_hit(
        highlight={
            "lyric": [mark("one"), mark("two"), mark("three")],
            "description_text": [mark("four"), mark("five")],
        }
    )

    passages = passages_for(hit, max_passages=4)

    assert [p.text for p in passages] == ["one", "two", "three", "four"]
    assert [p.passage_id for p in passages] == ["p1", "p2", "p3", "p4"]


@pytest.mark.parametrize("max_length", [1, 10, 50])
def test_passages_never_exceed_the_length_limit(max_length: int) -> None:
    long_fragment = f"{mark('rain')} and the bus keeps going " * 20
    hit = make_hit(
        highlight={"lyric": [long_fragment], "description_text": [long_fragment + "!"]}
    )

    passages = passages_for(hit, max_length=max_length)

    assert passages
    assert all(len(p.text) <= max_length for p in passages)
    assert all(p.text.endswith("…") for p in passages)


def test_repeated_fragments_are_kept_once() -> None:
    hit = make_hit(
        highlight={"lyric": [mark("chorus"), "A verse", mark("chorus"), "chorus"]}
    )

    passages = passages_for(hit)

    assert [p.text for p in passages] == ["chorus", "A verse"]


@pytest.mark.parametrize(
    "highlight",
    [
        pytest.param(None, id="no-highlight-key"),
        pytest.param({}, id="empty-highlight"),
        pytest.param({"lyric": []}, id="no-fragments"),
        pytest.param({"lyric": [mark(""), " \n "]}, id="blank-fragments"),
    ],
)
def test_without_a_usable_highlight_the_description_is_the_passage(
    highlight: dict[str, list[str]] | None,
) -> None:
    passages = passages_for(make_hit(highlight=highlight))

    assert passages == [
        LyricPassage(
            passage_id="p1", source=PassageSource.DESCRIPTION, text=DESCRIPTION
        )
    ]


def test_description_fallback_is_cut_to_the_length_limit() -> None:
    passages = passages_for(make_hit(description="word " * 100), max_length=50)

    [passage] = passages
    assert passage.source is PassageSource.DESCRIPTION
    assert len(passage.text) == 50
    assert passage.text.endswith("…")


@pytest.mark.parametrize("description", [None, "", "  \n "])
def test_without_a_highlight_or_description_there_are_no_passages(
    description: str | None,
) -> None:
    assert passages_for(make_hit(description=description)) == []


def test_a_highlight_replaces_the_description_fallback() -> None:
    passages = passages_for(make_hit(highlight={"lyric": [mark("bus")]}))

    assert [p.text for p in passages] == ["bus"]


def test_full_lyrics_never_appear_in_passages() -> None:
    hit = make_hit(highlight={"lyric": [f"The last {mark('bus')} hums"]})

    passages = passages_for(hit)

    assert all(len(p.text) < len(LYRIC) for p in passages)
    assert LYRIC.strip() not in "".join(p.text for p in passages)


@pytest.mark.parametrize(
    ("text", "max_length", "expected"),
    [
        pytest.param(mark("rain"), 10, "rain", id="markers-removed"),
        pytest.param("a\n b\t\tc  d", 20, "a b c d", id="whitespace-collapsed"),
        pytest.param("  padded  ", 20, "padded", id="trimmed"),
        pytest.param("exactly ten", 11, "exactly ten", id="at-the-limit"),
        pytest.param("exactly ten!", 11, "exactly te…", id="one-over-the-limit"),
        pytest.param("ends with space  and more", 16, "ends with space…", id="no-gap"),
        pytest.param(mark("") + " \n ", 10, "", id="nothing-left"),
        pytest.param(mark("rain") + " and so on", 10, "rain and…", id="match-first"),
        pytest.param(
            "a long way down to the " + mark("rain") + " and beyond",
            12,
            "to the rain…",
            id="match-last-is-kept",
        ),
        pytest.param(
            "one " + mark("two") + " then " + mark("three") + " and four",
            9,
            "one two…",
            id="first-match-wins",
        ),
    ],
)
def test_clean_passage(text: str, max_length: int, expected: str) -> None:
    assert clean_passage(text, max_length) == expected


def test_a_match_at_the_end_of_a_long_fragment_survives_the_cut() -> None:
    fragment = "and the bus keeps going " * 10 + mark("rain")
    hit = make_hit(highlight={"lyric": [fragment]})

    [passage] = passages_for(hit, max_length=60)

    assert len(passage.text) <= 60
    assert "rain" in passage.text
