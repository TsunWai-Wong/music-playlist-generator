"""Integration tests for ``CandidateRetriever`` against the local services.

These run the real Elasticsearch search and the real vector search, which embeds
each query with the Gemini API, so they need PostgreSQL, Elasticsearch, the
model files (see ``scripts.check_services``), GEMINI_API_KEY and EMBEDDING_MODEL.
When a required service is not ready every test is skipped, naming the service
and the fix, so ``pytest`` still passes offline. The assertions are about the
shape of the pool, not about which songs a query finds, because the corpus may
change.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from pop_can.config import Settings
from pop_can.playlist import PlaylistRequest
from pop_can.playlist.models import PassageSource, SongCandidate
from pop_can.playlist.planning import build_fallback_plan
from pop_can.playlist.retrieval import CandidateRetriever
from pop_can.search.embedder import DEFAULT_MODEL_PATH
from scripts.check_services import DEFAULT_TIMEOUT, Status, run_checks

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SMOKE_CASES = json.loads(
    (REPOSITORY_ROOT / "tests/fixtures/retrieval_smoke_cases.json").read_text(
        encoding="utf-8"
    )
)["cases"]
FULL_REQUEST = {
    "theme": "放下過去重新開始",
    "song_count": 10,
    "mood": ["希望", "平靜"],
    "scenario": "深夜",
}


@pytest.fixture(scope="module")
def retriever() -> Iterator[CandidateRetriever]:
    """Build one retriever for the module, or skip if a service is not ready."""
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(REPOSITORY_ROOT)
        settings = Settings()
        failed = [
            f"{result.name} (fix: {result.fix})"
            for result in run_checks(settings, DEFAULT_MODEL_PATH, DEFAULT_TIMEOUT)
            if result.status is Status.FAIL
        ]
        if failed:
            pytest.skip("services not ready: " + "; ".join(failed))
        if settings.gemini_api_key is None or settings.embedding_model is None:
            pytest.skip(
                "GEMINI_API_KEY and EMBEDDING_MODEL must be set (see .env.example)"
            )
        yield CandidateRetriever.from_settings(settings)


def retrieve(retriever: CandidateRetriever, **fields: Any) -> list[SongCandidate]:
    """Retrieve the pool for a request.

    Args:
        retriever: The retriever to use.
        fields: Request fields; ``theme`` and ``song_count`` are required.

    Returns:
        The candidate pool.
    """
    request = PlaylistRequest.model_validate(fields, context=retriever.settings)
    plan = build_fallback_plan(request, retriever.settings.query_plan_max_count)
    return retriever.retrieve(request, plan)


def is_semantic_only(candidate: SongCandidate) -> bool:
    """Tell whether no query found the candidate by full-text search."""
    return all(hit.signals.text_rank is None for hit in candidate.hits)


def check_pool_shape(pool: list[SongCandidate], settings: Settings) -> None:
    """Assert what every pool must satisfy, whatever the query.

    Args:
        pool: The retrieved candidates.
        settings: The settings that bound the pool and its passages.
    """
    song_ids = [candidate.song.song_id for candidate in pool]
    assert len(set(song_ids)) == len(song_ids)
    assert 0 < len(pool) <= settings.candidate_pool_max

    for candidate in pool:
        assert candidate.hits
        assert candidate.pool_score == pytest.approx(
            sum(hit.signals.fused_score or 0.0 for hit in candidate.hits)
        )
        if is_semantic_only(candidate):
            assert len(candidate.passages) <= 1
            assert all(p.source is PassageSource.LYRIC for p in candidate.passages)
        else:
            assert len(candidate.passages) <= settings.passage_max_count
            assert all(
                len(p.text) <= settings.passage_max_length for p in candidate.passages
            )


def test_full_request_gives_a_bounded_pool_with_component_scores(
    retriever: CandidateRetriever,
) -> None:
    pool = retrieve(retriever, **FULL_REQUEST)

    check_pool_shape(pool, retriever.settings)
    assert len(pool) >= retriever.settings.candidate_pool_min
    assert any(c.signals.text_score is not None for c in pool)
    assert any(c.signals.semantic_score is not None for c in pool)
    assert any(
        c.signals.text_score is not None and c.signals.semantic_score is not None
        for c in pool
    )


def test_every_query_has_songs_in_the_pool(retriever: CandidateRetriever) -> None:
    pool = retrieve(retriever, **FULL_REQUEST)

    found_by = {hit.query_id for candidate in pool for hit in candidate.hits}

    assert found_by == {"q1", "q2", "q3", "q4"}


def test_semantic_only_songs_carry_their_lyrics(retriever: CandidateRetriever) -> None:
    pool = retrieve(retriever, **FULL_REQUEST)

    semantic_only = [candidate for candidate in pool if is_semantic_only(candidate)]

    assert semantic_only
    assert any(candidate.passages for candidate in semantic_only)


@pytest.mark.parametrize("case", SMOKE_CASES, ids=[case["id"] for case in SMOKE_CASES])
def test_smoke_case_pool_holds_an_expected_song(
    retriever: CandidateRetriever, case: dict[str, Any]
) -> None:
    pool = retrieve(retriever, theme=case["query"], song_count=10)

    check_pool_shape(pool, retriever.settings)
    expected = {song["song_id"] for song in case["expected_songs"]}
    assert expected & {candidate.song.song_id for candidate in pool}


def test_avoided_artist_is_left_out(retriever: CandidateRetriever) -> None:
    pool = retrieve(retriever, **FULL_REQUEST)
    avoided = next(c.song.singers[0] for c in pool if c.song.singers)

    filtered = retrieve(retriever, **FULL_REQUEST, avoid_artists=[avoided])

    check_pool_shape(filtered, retriever.settings)
    assert all(avoided not in candidate.song.singers for candidate in filtered)


def test_preferred_artist_keeps_at_least_as_many_songs(
    retriever: CandidateRetriever,
) -> None:
    pool = retrieve(retriever, **FULL_REQUEST)
    singer = next(c.song.singers[0] for c in pool[len(pool) // 2 :] if c.song.singers)

    preferred = retrieve(retriever, **FULL_REQUEST, preferred_artists=[singer])

    def songs_by_singer(candidates: list[SongCandidate]) -> int:
        return sum(singer in candidate.song.singers for candidate in candidates)

    check_pool_shape(preferred, retriever.settings)
    assert songs_by_singer(preferred) >= songs_by_singer(pool)


def test_repeating_a_request_gives_the_same_pool(
    retriever: CandidateRetriever,
) -> None:
    first = retrieve(retriever, **FULL_REQUEST)
    second = retrieve(retriever, **FULL_REQUEST)

    assert [c.song.song_id for c in first] == [c.song.song_id for c in second]
    assert [c.pool_score for c in first] == pytest.approx(
        [c.pool_score for c in second]
    )
