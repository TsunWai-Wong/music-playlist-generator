"""Tests for ``SongEvaluator``.

The decider is replaced by a fake that returns queued answers and records what
it was asked. What the request contains and how the answers are read are tested
in ``test_evaluation.py``; here the question is how the evaluator joins those
steps and what it does when one fails.
"""

import threading

import pytest
from pydantic import SecretStr

from pop_can.agent.decider import (
    DeciderError,
    DeciderErrorKind,
    DeciderQuestion,
    DeciderRequest,
    DeciderResponse,
    HttpDecider,
    NoulQuestion,
    RetryingDecider,
    ScoreQuestion,
)
from pop_can.config import DeciderApi, Settings
from pop_can.monitoring import bind_request_id, get_request_id
from pop_can.playlist.evaluation import build_decider_request
from pop_can.playlist.evaluator import (
    BatchEvaluation,
    EvaluatorError,
    SongEvaluator,
)
from pop_can.playlist.models import (
    LyricPassage,
    PassageSource,
    PlaylistRequest,
    SongCandidate,
    SongSummary,
)

LEGEND = {"0": "lowest", "1": "low", "2": "middle", "3": "high", "4": "highest"}
QUESTIONS: dict[str, DeciderQuestion] = {
    name: ScoreQuestion(instructions=f"{name}?", criteria=["low", "middle", "high"])
    for name in ("theme", "mood", "scenario")
} | {"qualification": NoulQuestion(instructions="qualification?")}


class FakeDecider:
    """A decider that returns queued outcomes and records every request."""

    def __init__(self, *outcomes: DeciderResponse | DeciderError) -> None:
        """Queue what the next calls should return or raise.

        Args:
            outcomes: One response or error per expected call, in order.
        """
        self.outcomes = list(outcomes)
        self.requests: list[DeciderRequest] = []

    def ask(self, request: DeciderRequest) -> DeciderResponse:
        """Record the request, then return or raise the next queued outcome.

        Args:
            request: The request that was sent.

        Returns:
            The next queued response.
        """
        self.requests.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, DeciderError):
            raise outcome
        return outcome


def make_settings(**overrides: object) -> Settings:
    """Build settings from ``config.toml`` with the match limits pinned.

    Args:
        overrides: Settings that replace the pinned ones.

    Returns:
        Settings whose match limits are 0.5 for the qualification and 0.4 per
        dimension, and whose minimum number of evaluated candidates is 1, so
        only the per-song factor sets the limit unless a test says otherwise.
    """
    fields = {
        "match_min_qualification": 0.5,
        "match_min_dimension": 0.4,
        "evaluator_max_workers": 1,
        "evaluator_candidates_min": 1,
    } | overrides
    return Settings(_env_file=None, **fields)  # type: ignore[arg-type]


def make_request(song_count: int = 10) -> PlaylistRequest:
    """Build a request that asks about theme, mood, scenario and an artist.

    Args:
        song_count: How many songs the request asks for.

    Returns:
        The request.
    """
    return PlaylistRequest.model_validate(
        {
            "theme": "coming home",
            "song_count": song_count,
            "mood": ["calm"],
            "scenario": "late-night driving",
            "preferred_artists": ["Lena Harbor"],
        },
        context=make_settings(),
    )


def make_candidate(song_id: int = 117) -> SongCandidate:
    """Build a fictional candidate with one lyric passage.

    Args:
        song_id: The id of the fictional song.

    Returns:
        The candidate.
    """
    return SongCandidate(
        song=SongSummary(
            song_id=song_id, title="Night Bus Home", singers=["Lena Harbor"]
        ),
        passages=[
            LyricPassage(
                passage_id="p1",
                source=PassageSource.LYRIC,
                text="The last bus hums beneath the rain",
            )
        ],
    )


def make_response(**answers: float) -> DeciderResponse:
    """Build a response that answers each named question.

    Args:
        answers: Question names mapped to the answer. The qualification, a
            yes/no question, is answered with the probability of yes; every
            other question with the expected level, from 0 to 4.

    Returns:
        The response.
    """
    return DeciderResponse.model_validate(
        {
            "model": "strands-decider-2B-qwen3.5-v1-2610",
            "answers": {
                name: (
                    {"type": "noul", "noul": value}
                    if name == "qualification"
                    else {"type": "score", "score": value, "legend": LEGEND}
                )
                for name, value in answers.items()
            },
            "usage": {"input_tokens": 630, "output_tokens": 4},
            "latency_ms": 1234.5,
        }
    )


FULL_ANSWERS = {"theme": 3.6, "mood": 3.2, "scenario": 2.8, "qualification": 0.9}


def make_evaluator(
    *outcomes: DeciderResponse | DeciderError, **settings: object
) -> tuple[SongEvaluator, FakeDecider]:
    """Build an evaluator over a fake decider.

    Args:
        outcomes: What the fake decider returns or raises, in order.
        settings: Settings that replace the ones from ``config.toml``.

    Returns:
        The evaluator and the fake it asks.
    """
    fake = FakeDecider(*outcomes)
    return SongEvaluator(fake, QUESTIONS, make_settings(**settings)), fake


def make_decider_error(*, retryable: bool = True) -> DeciderError:
    """Build the error of a call that timed out.

    Args:
        retryable: Whether trying again later may succeed.

    Returns:
        The error.
    """
    return DeciderError(
        DeciderErrorKind.TIMEOUT,
        "The decider did not answer in time.",
        retryable=retryable,
    )


def test_evaluate_returns_the_evaluated_candidate_and_what_the_call_cost() -> None:
    """The scores come from the answers; the usage and model come from the reply."""
    evaluator, _ = make_evaluator(make_response(**FULL_ANSWERS))
    candidate = make_candidate()

    result = evaluator.evaluate(make_request(), candidate)

    assert result.evaluated.candidate == candidate
    assert result.evaluated.scores.theme == pytest.approx(0.9)
    assert result.evaluated.scores.artist_preference == 1.0
    assert result.evaluated.match is True
    assert result.model == "strands-decider-2B-qwen3.5-v1-2610"
    assert result.usage is not None
    assert result.usage.input_tokens == 630
    assert result.latency_ms == 1234.5


def test_evaluate_asks_the_decider_exactly_what_the_evaluation_module_builds() -> None:
    """The evaluator adds no wording of its own to the request."""
    evaluator, fake = make_evaluator(make_response(**FULL_ANSWERS))
    request = make_request()
    candidate = make_candidate()

    evaluator.evaluate(request, candidate)

    assert fake.requests == [build_decider_request(request, candidate, QUESTIONS)]


@pytest.mark.parametrize("retryable", [True, False])
def test_a_decider_error_becomes_an_evaluator_error_that_keeps_the_flag(
    retryable: bool,
) -> None:
    """The song, the safe message and the retry advice all carry over."""
    failure = DeciderError(
        DeciderErrorKind.TIMEOUT,
        "The decider did not answer in time.",
        retryable=retryable,
    )
    evaluator, _ = make_evaluator(failure)

    with pytest.raises(EvaluatorError) as caught:
        evaluator.evaluate(make_request(), make_candidate(song_id=42))

    assert caught.value.song_id == 42
    assert caught.value.retryable is retryable
    assert str(caught.value) == "The decider did not answer in time."


def test_answers_that_do_not_match_the_questions_are_not_retryable() -> None:
    """A reply to the wrong questions will not improve when repeated."""
    evaluator, _ = make_evaluator(make_response(theme=3.0, qualification=0.9))

    with pytest.raises(EvaluatorError) as caught:
        evaluator.evaluate(make_request(), make_candidate(song_id=7))

    assert caught.value.song_id == 7
    assert caught.value.retryable is False
    assert "did not match the questions" in str(caught.value)


def test_a_missing_guiding_question_is_a_setup_mistake_not_an_evaluator_error() -> None:
    """Setup mistakes surface as they are instead of failing one song."""
    fake = FakeDecider(make_response(**FULL_ANSWERS))
    evaluator = SongEvaluator(fake, {"theme": QUESTIONS["theme"]}, make_settings())

    with pytest.raises(ValueError, match="No guiding question") as caught:
        evaluator.evaluate(make_request(), make_candidate())

    assert not isinstance(caught.value, EvaluatorError)
    assert fake.requests == []


def test_from_settings_builds_a_decider_client_from_the_settings() -> None:
    """URL, timeout, model, key and retry limits come from the settings only."""
    settings = make_settings(
        decider_api=DeciderApi.SYSTEMONE,
        decider_url="http://decider.test:9000",
        decider_api_key=SecretStr("dk-test"),
        decider_gateway_id="gateway-test",
        evaluator_model="strands-decider-latest",
        evaluator_timeout_seconds=42,
        evaluator_max_attempts=4,
        evaluator_backoff_seconds=1.5,
    )

    evaluator = SongEvaluator.from_settings(settings)

    assert isinstance(evaluator.decider, RetryingDecider)
    assert evaluator.decider.max_attempts == 4
    assert evaluator.decider.backoff_seconds == 1.5
    http_decider = evaluator.decider.decider
    assert isinstance(http_decider, HttpDecider)
    assert http_decider.url == "http://decider.test:9000/v1/systemone"
    assert http_decider.gateway_id == "gateway-test"
    assert http_decider.timeout == 42
    assert http_decider.model == "strands-decider-latest"
    assert http_decider.api_key is not None
    assert http_decider.api_key.get_secret_value() == "dk-test"
    assert evaluator.settings is settings
    assert set(evaluator.questions) == {
        "theme",
        "mood",
        "scenario",
        "qualification",
    }


def pool(count: int) -> list[SongCandidate]:
    """Build a pool of fictional candidates whose ids run from 0.

    Args:
        count: How many candidates.

    Returns:
        The candidates, in id order.
    """
    return [make_candidate(song_id=song_id) for song_id in range(count)]


def result_ids(batch: BatchEvaluation) -> list[int]:
    """List the ids of the songs a batch evaluated, in order.

    Args:
        batch: The batch.

    Returns:
        The song ids.
    """
    return [result.evaluated.candidate.song.song_id for result in batch.results]


@pytest.mark.parametrize(
    ("song_count", "factor", "expected"),
    [
        (10, 1.5, 15),
        (3, 1.5, 5),
        (1, 1.5, 2),
        (50, 1.5, 75),
        (4, 1.0, 4),
        (10, 1.1, 11),
    ],
)
def test_the_limit_is_the_song_count_times_the_factor_rounded_up(
    song_count: int, factor: float, expected: int
) -> None:
    """Half a song rounds up, and a factor like 1.1 does not add a stray song."""
    evaluator, _ = make_evaluator(evaluator_candidates_per_song=factor)

    assert evaluator.candidate_limit(make_request(song_count)) == expected


@pytest.mark.parametrize(
    ("song_count", "minimum", "expected"),
    [
        (1, 20, 20),
        (10, 20, 20),
        (13, 20, 20),
        (14, 20, 21),
        (20, 20, 30),
        (10, 15, 15),
        (10, 10, 15),
        (50, 20, 75),
    ],
)
def test_the_limit_is_the_larger_of_the_minimum_and_the_per_song_total(
    song_count: int, minimum: int, expected: int
) -> None:
    """A small request still evaluates the minimum; a large one scales."""
    evaluator, _ = make_evaluator(
        evaluator_candidates_per_song=1.5, evaluator_candidates_min=minimum
    )

    assert evaluator.candidate_limit(make_request(song_count)) == expected


def test_a_small_request_evaluates_at_least_the_minimum() -> None:
    """Two songs at 1.5 per song would be 3 candidates; the minimum makes it 8."""
    evaluator, fake = make_evaluator(
        *[make_response(**FULL_ANSWERS)] * 8, evaluator_candidates_min=8
    )

    batch = evaluator.evaluate_many(make_request(song_count=2), pool(40))

    assert len(fake.requests) == 8
    assert result_ids(batch) == list(range(8))
    assert batch.skipped == 32


def test_a_pool_smaller_than_the_minimum_is_evaluated_whole() -> None:
    """The minimum never asks about songs the pool does not have."""
    evaluator, fake = make_evaluator(
        *[make_response(**FULL_ANSWERS)] * 5, evaluator_candidates_min=20
    )

    batch = evaluator.evaluate_many(make_request(song_count=2), pool(5))

    assert len(fake.requests) == 5
    assert batch.skipped == 0


def test_only_the_front_of_the_pool_is_evaluated_up_to_the_limit() -> None:
    """Ten songs at 1.5 per song means 15 requests; the rest are skipped."""
    evaluator, fake = make_evaluator(*[make_response(**FULL_ANSWERS)] * 15)

    batch = evaluator.evaluate_many(make_request(song_count=10), pool(40))

    assert len(fake.requests) == 15
    assert result_ids(batch) == list(range(15))
    assert batch.failures == []
    assert batch.skipped == 25


def test_the_limit_follows_the_number_of_songs_asked_for() -> None:
    """A request for two songs evaluates three candidates, not fifteen."""
    evaluator, fake = make_evaluator(*[make_response(**FULL_ANSWERS)] * 3)

    batch = evaluator.evaluate_many(make_request(song_count=2), pool(40))

    assert len(fake.requests) == 3
    assert batch.skipped == 37


def test_a_pool_smaller_than_the_limit_is_evaluated_whole() -> None:
    """Eight candidates for ten songs: all eight are asked about."""
    evaluator, fake = make_evaluator(*[make_response(**FULL_ANSWERS)] * 8)

    batch = evaluator.evaluate_many(make_request(song_count=10), pool(8))

    assert len(fake.requests) == 8
    assert batch.skipped == 0


def test_an_empty_pool_gives_an_empty_batch() -> None:
    """Nothing to evaluate is not an error."""
    evaluator, fake = make_evaluator()

    batch = evaluator.evaluate_many(make_request(), [])

    assert batch.results == []
    assert batch.failures == []
    assert batch.skipped == 0
    assert fake.requests == []


def test_a_failed_song_is_listed_and_the_others_are_still_evaluated() -> None:
    """The failure keeps its song id and retry flag; order is the pool's."""
    evaluator, _ = make_evaluator(
        make_response(**FULL_ANSWERS),
        make_decider_error(retryable=True),
        make_response(**FULL_ANSWERS),
        make_decider_error(retryable=False),
        make_response(**FULL_ANSWERS),
    )

    batch = evaluator.evaluate_many(make_request(song_count=4), pool(5))

    assert result_ids(batch) == [0, 2, 4]
    assert [(f.song_id, f.retryable) for f in batch.failures] == [(1, True), (3, False)]
    assert all(
        f.message == "The decider did not answer in time." for f in batch.failures
    )
    assert batch.skipped == 0


def test_evaluation_stops_after_failures_in_a_row() -> None:
    """Three failures in a row end the batch; the other twelve are skipped."""
    evaluator, fake = make_evaluator(*[make_decider_error()] * 3)

    batch = evaluator.evaluate_many(make_request(song_count=10), pool(15))

    assert batch.results == []
    assert [failure.song_id for failure in batch.failures] == [0, 1, 2]
    assert batch.skipped == 12
    assert len(fake.requests) == 3


def test_a_success_starts_the_count_of_failures_in_a_row_again() -> None:
    """Failures that are not in a row never stop the batch."""
    failure = make_decider_error()
    success = make_response(**FULL_ANSWERS)
    evaluator, fake = make_evaluator(
        failure, failure, success, failure, failure, success
    )

    batch = evaluator.evaluate_many(make_request(song_count=4), pool(6))

    assert len(fake.requests) == 6
    assert len(batch.failures) == 4
    assert result_ids(batch) == [2, 5]
    assert batch.skipped == 0


def test_the_failures_in_a_row_that_stop_a_batch_are_a_setting() -> None:
    """With a limit of one, the first failure ends the batch."""
    evaluator, fake = make_evaluator(
        make_decider_error(), evaluator_max_consecutive_failures=1
    )

    batch = evaluator.evaluate_many(make_request(song_count=10), pool(15))

    assert len(fake.requests) == 1
    assert batch.skipped == 14


def test_a_missing_guiding_question_stops_the_batch_with_the_setup_error() -> None:
    """A setup mistake is raised, not listed as a failure of the first song."""
    fake = FakeDecider(make_response(**FULL_ANSWERS))
    evaluator = SongEvaluator(fake, {"theme": QUESTIONS["theme"]}, make_settings())

    with pytest.raises(ValueError, match="No guiding question"):
        evaluator.evaluate_many(make_request(), pool(3))

    assert fake.requests == []


class WaitingDecider:
    """A decider whose calls all wait until a set number are being asked at once."""

    def __init__(self, parties: int) -> None:
        """Set how many calls must be in flight together.

        Args:
            parties: The number of calls that release each other.
        """
        self.barrier = threading.Barrier(parties, timeout=5)
        self.request_ids: list[str | None] = []

    def ask(self, request: DeciderRequest) -> DeciderResponse:
        """Record the request id in force, wait for the other calls, then answer.

        Args:
            request: The request that was sent.

        Returns:
            A full set of answers.
        """
        self.request_ids.append(get_request_id())
        self.barrier.wait()
        return make_response(**FULL_ANSWERS)


class SlowFirstDecider:
    """A decider that answers song 0 only after the other songs have been answered."""

    def __init__(self, others: int) -> None:
        """Set how many other songs song 0 waits for.

        Args:
            others: The number of other songs in the pool.
        """
        self.others = others
        self.answered = threading.Semaphore(0)

    def ask(self, request: DeciderRequest) -> DeciderResponse:
        """Answer the song named in the state, the first one last.

        Args:
            request: The request that was sent.

        Returns:
            A full set of answers.
        """
        if "Song: Song 0," in request.state:
            for _ in range(self.others):
                assert self.answered.acquire(timeout=5)
        else:
            self.answered.release()
        return make_response(**FULL_ANSWERS)


def titled_pool(count: int) -> list[SongCandidate]:
    """Build a pool whose songs are titled "Song 0", "Song 1" and so on.

    Args:
        count: How many candidates.

    Returns:
        The candidates, in id order.
    """
    return [
        candidate.model_copy(
            update={
                "song": SongSummary(
                    song_id=candidate.song.song_id,
                    title=f"Song {candidate.song.song_id}",
                    singers=["Lena Harbor"],
                )
            }
        )
        for candidate in pool(count)
    ]


def test_candidates_are_asked_about_at_the_same_time() -> None:
    """Three calls release each other, which a one-at-a-time loop never could."""
    decider = WaitingDecider(parties=3)
    evaluator = SongEvaluator(
        decider, QUESTIONS, make_settings(evaluator_max_workers=3)
    )

    batch = evaluator.evaluate_many(make_request(song_count=2), pool(5))

    assert result_ids(batch) == [0, 1, 2]
    assert batch.failures == []
    assert batch.skipped == 2


def test_the_calls_keep_the_request_id_of_the_caller() -> None:
    """Worker threads do not inherit context unless it is copied to them."""
    decider = WaitingDecider(parties=3)
    evaluator = SongEvaluator(
        decider, QUESTIONS, make_settings(evaluator_max_workers=3)
    )

    with bind_request_id("job-1"):
        evaluator.evaluate_many(make_request(song_count=2), pool(5))

    assert decider.request_ids == ["job-1"] * 3


def test_results_keep_the_order_of_the_pool_whichever_call_ends_first() -> None:
    """Song 0 is answered last and is still the first result."""
    evaluator = SongEvaluator(
        SlowFirstDecider(others=3), QUESTIONS, make_settings(evaluator_max_workers=4)
    )

    batch = evaluator.evaluate_many(make_request(song_count=3), titled_pool(4))

    assert result_ids(batch) == [0, 1, 2, 3]


def test_a_call_already_under_way_is_kept_when_the_batch_stops() -> None:
    """With two workers, the call started before the limit was hit is listed."""
    evaluator, fake = make_evaluator(
        *[make_decider_error()] * 4, evaluator_max_workers=2
    )

    batch = evaluator.evaluate_many(make_request(song_count=10), pool(15))

    assert len(fake.requests) == 4
    assert [failure.song_id for failure in batch.failures] == [0, 1, 2, 3]
    assert batch.skipped == 11
