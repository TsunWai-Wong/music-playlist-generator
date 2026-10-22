"""Integration tests for ``PlaylistWorkflow`` on the real candidate pool.

The retrieval is real: Elasticsearch, the vector search and the embedding model,
so these tests need PostgreSQL, Elasticsearch and the model files (see
``scripts.check_services``). When a required service is not ready every test is
skipped, naming the service and the fix, so ``pytest`` still passes offline. The
decider is a fake that rates every song the same way, because these tests are
about how the workflow handles a real pool, not about which songs a query finds.
"""

import math
from collections.abc import Iterator
from pathlib import Path

import pytest

from pop_can.agent.decider import DeciderRequest, DeciderResponse
from pop_can.config import Settings
from pop_can.playlist import PlaylistRequest
from pop_can.playlist.composer import PlaylistComposer, artist_cap
from pop_can.playlist.evaluation import load_questions
from pop_can.playlist.evaluator import SongEvaluator
from pop_can.playlist.models import PlanningAction, PlanningResult
from pop_can.playlist.planning import build_fallback_plan
from pop_can.playlist.retrieval import CandidateRetriever
from pop_can.playlist.stages import (
    ComposeStage,
    EvaluateStage,
    PlanStage,
    RetrieveStage,
    Stage,
    WorkflowFailed,
    WorkflowFailureCode,
)
from pop_can.playlist.validator import PlaylistValidator
from pop_can.playlist.workflow import PlaylistWorkflow
from pop_can.search.embedder import DEFAULT_MODEL_PATH
from scripts.check_services import DEFAULT_TIMEOUT, Status, run_checks

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SONG_COUNT = 10
REQUEST = {
    "theme": "放下過去重新開始",
    "song_count": SONG_COUNT,
    "mood": ["希望", "平靜"],
    "scenario": "深夜",
}
LEGEND = {"0": "lowest", "1": "low", "2": "middle", "3": "high", "4": "highest"}
LEVELS = len(LEGEND) - 1


class UniformDecider:
    """A decider that gives every song the same ratings and counts the calls."""

    def __init__(self, fraction: float) -> None:
        """Set how every song is rated.

        Args:
            fraction: Where every rated dimension and the qualification fall,
                from 0 to 1.
        """
        self.fraction = fraction
        self.calls = 0

    def ask(self, request: DeciderRequest) -> DeciderResponse:
        """Rate the song the same way as every other.

        Args:
            request: The state and questions.

        Returns:
            An answer to each question.
        """
        self.calls += 1
        return DeciderResponse.model_validate(
            {
                "model": "uniform-decider",
                "answers": {
                    name: (
                        {"type": "noul", "noul": self.fraction}
                        if name == "qualification"
                        else {
                            "type": "score",
                            "score": self.fraction * LEVELS,
                            "legend": LEGEND,
                        }
                    )
                    for name in request.questions
                },
            }
        )


class FallbackPlanner:
    """A planner that allows every request and plans the deterministic queries.

    The guardrail and the rewriter are models, so these tests leave them out.
    """

    def __init__(self, settings: Settings) -> None:
        """Keep the settings that cap the plan.

        Args:
            settings: Settings that hold the largest plan.
        """
        self.settings = settings

    def plan(self, request: PlaylistRequest) -> PlanningResult:
        """Allow the request and plan its fallback queries.

        Args:
            request: The playlist request.

        Returns:
            An allowed result with the fallback plan.
        """
        return PlanningResult(
            action=PlanningAction.ALLOW,
            query_plan=build_fallback_plan(request, self.settings.query_plan_max_count),
        )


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


def make_workflow(
    retriever: CandidateRetriever, decider: UniformDecider
) -> PlaylistWorkflow:
    """Assemble the workflow over the real retriever, a fake decider and a fake planner.

    Args:
        retriever: The real retriever.
        decider: The fake decider.

    Returns:
        The workflow.
    """
    questions = load_questions()

    def build_stages(settings: Settings) -> list[Stage]:
        """Build the four stages for one attempt.

        Args:
            settings: The settings of this attempt.

        Returns:
            The plan, retrieve, evaluate and compose stages.
        """
        return [
            PlanStage(FallbackPlanner(settings)),
            RetrieveStage(retriever),
            EvaluateStage(SongEvaluator(decider, questions, settings), settings),
            ComposeStage(PlaylistComposer(settings), settings),
        ]

    return PlaylistWorkflow(build_stages, PlaylistValidator(), retriever.settings)


def test_a_real_pool_gives_a_full_playlist_of_unique_songs_within_the_artist_cap(
    retriever: CandidateRetriever,
) -> None:
    """Every song is rated well, so the first attempt composes the playlist."""
    settings = retriever.settings
    decider = UniformDecider(fraction=0.9)
    request = PlaylistRequest.model_validate(REQUEST, context=settings)

    playlist = make_workflow(retriever, decider).run(request)

    ids = [track.song.song_id for track in playlist.tracks]
    assert len(ids) == SONG_COUNT
    assert len(set(ids)) == SONG_COUNT
    assert playlist.validation.passed
    assert playlist.standards_lowered is False
    assert all(track.explanation for track in playlist.tracks)
    singers = [singer for track in playlist.tracks for singer in track.song.singers]
    cap = artist_cap(SONG_COUNT, settings)
    assert max(singers.count(singer) for singer in set(singers)) <= cap
    assert decider.calls <= max(
        settings.evaluator_candidates_min,
        math.ceil(SONG_COUNT * settings.evaluator_candidates_per_song),
    )


def test_when_no_song_matches_the_workflow_fails_within_the_evaluation_bound(
    retriever: CandidateRetriever,
) -> None:
    """Every song is rated poorly, so both attempts fall short and the run stops."""
    settings = retriever.settings
    decider = UniformDecider(fraction=0.05)
    request = PlaylistRequest.model_validate(REQUEST, context=settings)

    with pytest.raises(WorkflowFailed) as caught:
        make_workflow(retriever, decider).run(request)

    assert caught.value.code is WorkflowFailureCode.NOT_ENOUGH_SONGS
    wider = max(
        settings.evaluator_candidates_min,
        math.ceil(SONG_COUNT * settings.revision_candidates_per_song),
    )
    assert decider.calls <= wider
