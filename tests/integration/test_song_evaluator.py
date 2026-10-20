"""Integration test for ``SongEvaluator`` against a running decider.

It needs a decider at ``DECIDER_URL``, for example::

    strands-decider serve StrandsAgents/strands-decider-2B-qwen3.5-v1-2610 --device mlx

When nothing answers at that address the test is skipped, naming the fix, so
``pytest`` still passes without one. It checks the shape of the result, not the
scores, because those belong to the model.
"""

from pathlib import Path

import pytest
import requests

from pop_can.config import Settings
from pop_can.playlist.evaluator import SongEvaluator
from pop_can.playlist.models import (
    LyricPassage,
    PassageSource,
    PlaylistRequest,
    SongCandidate,
    SongSummary,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
HEALTH_TIMEOUT_SECONDS = 3


@pytest.fixture(scope="module")
def settings() -> Settings:
    """Settings for the decider, or skip if none is running."""
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(REPOSITORY_ROOT)
        loaded = Settings()
    try:
        requests.get(
            f"{loaded.decider_url.rstrip('/')}/health", timeout=HEALTH_TIMEOUT_SECONDS
        ).raise_for_status()
    except requests.RequestException:
        pytest.skip(
            "no decider at DECIDER_URL (fix: strands-decider serve "
            "StrandsAgents/strands-decider-2B-qwen3.5-v1-2610 --device mlx)"
        )
    return loaded


def test_one_candidate_is_scored_by_the_real_decider(settings: Settings) -> None:
    """A candidate with passages comes back with scores between 0 and 1."""
    request = PlaylistRequest.model_validate(
        {
            "theme": "coming home",
            "song_count": 10,
            "mood": ["calm"],
            "scenario": "late-night driving",
            "preferred_artists": ["Lena Harbor"],
        },
        context=settings,
    )
    candidate = SongCandidate(
        song=SongSummary(song_id=117, title="Night Bus Home", singers=["Lena Harbor"]),
        passages=[
            LyricPassage(
                passage_id="p1",
                source=PassageSource.LYRIC,
                text="The last bus hums beneath the rain",
            ),
            LyricPassage(
                passage_id="p2",
                source=PassageSource.DESCRIPTION,
                text="A quiet song about travelling home after a long night.",
            ),
        ],
    )

    result = SongEvaluator.from_settings(settings).evaluate(request, candidate)

    scores = result.evaluated.scores
    assert result.evaluated.candidate == candidate
    for score in (
        scores.theme,
        scores.mood,
        scores.scenario,
        scores.qualification,
    ):
        assert score is not None
        assert 0 <= score <= 1
    assert scores.artist_preference == 1.0
    assert isinstance(result.evaluated.match, bool)
    assert result.model
    assert result.usage is not None
    assert result.usage.input_tokens > 0
