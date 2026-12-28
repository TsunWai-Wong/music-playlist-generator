"""Tests for the request guardrail: its prompt file and the guard that asks it.

The decider is replaced by the fake the song evaluator tests use, so no service is
needed. The prompt file is loaded as it is committed, so a broken edit fails here
and not on the first request.
"""

import json

import pytest
from pydantic import SecretStr

from pop_can.agent.decider import (
    DeciderError,
    DeciderErrorKind,
    DeciderResponse,
    HttpDecider,
    NoulQuestion,
    RetryingDecider,
    build_decider,
)
from pop_can.config import DeciderApi, Settings
from pop_can.playlist import PlaylistRequest
from pop_can.playlist.models import PlanningAction
from pop_can.playlist.planning import (
    GuardrailError,
    GuardrailFailure,
    RequestGuard,
    load_guardrail_prompt,
    parse_guardrail_prompt,
)
from tests.unit.playlist.test_evaluator import FakeDecider, make_decider_error

PROMPT = load_guardrail_prompt()
QUESTION = '[may_proceed]\ntype = "noul"\ninstructions = "May the request proceed?"\n'


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove every settings variable so tests see only the values they build."""
    for field_name in Settings.model_fields:
        monkeypatch.delenv(field_name.upper(), raising=False)


@pytest.fixture
def settings() -> Settings:
    """Settings as loaded from ``config.toml``, with the threshold at 0.6."""
    return Settings(_env_file=None, query_guard_allow_threshold=0.6)


def request_with(settings: Settings, **overrides: object) -> PlaylistRequest:
    """Build a request from a minimal valid base plus ``overrides``.

    Args:
        settings: Settings that supply the request limits.
        overrides: Fields that replace or extend the base.

    Returns:
        The validated request.
    """
    fields = {"theme": "starting over", "song_count": 10} | overrides
    return PlaylistRequest.model_validate(fields, context=settings)


def answer(probability: float, name: str = PROMPT.name) -> DeciderResponse:
    """Build a decider response that answers the guardrail question.

    Args:
        probability: The probability of yes.
        name: The question the answer is filed under.

    Returns:
        The response.
    """
    return DeciderResponse.model_validate(
        {
            "model": "strands-decider-2B-qwen3.5-v1-2610",
            "answers": {name: {"type": "noul", "noul": probability}},
            "usage": {"input_tokens": 410, "output_tokens": 3},
        }
    )


def make_guard(
    settings: Settings, *outcomes: DeciderResponse | DeciderError
) -> tuple[RequestGuard, FakeDecider]:
    """Build a guard on a fake decider.

    Args:
        settings: The settings the guard reads.
        outcomes: What the fake returns or raises, one per expected call.

    Returns:
        The guard and its decider.
    """
    decider = FakeDecider(*outcomes)
    return RequestGuard(decider, PROMPT, settings), decider


def test_the_prompt_file_holds_one_yes_no_question() -> None:
    assert PROMPT.version >= 1
    assert PROMPT.name
    assert isinstance(PROMPT.question, NoulQuestion)
    assert PROMPT.question.instructions.strip()


def test_the_question_is_named_after_its_table() -> None:
    prompt = parse_guardrail_prompt("version = 3\n" + QUESTION)

    assert (prompt.version, prompt.name) == (3, "may_proceed")
    assert prompt.question.instructions == "May the request proceed?"


@pytest.mark.parametrize(
    "text",
    [
        QUESTION,
        "version = 1\n",
        "version = 1\n" + QUESTION + QUESTION.replace("may_proceed", "other"),
    ],
    ids=["no_version", "no_question", "two_questions"],
)
def test_the_prompt_needs_a_version_and_exactly_one_question(text: str) -> None:
    with pytest.raises(ValueError, match="version and exactly one question"):
        parse_guardrail_prompt(text)


def test_the_question_must_be_a_yes_no_question() -> None:
    with pytest.raises(ValueError):
        parse_guardrail_prompt(
            'version = 1\n[may_proceed]\ntype = "score"\ninstructions = "?"\n'
            'criteria = ["a", "b"]\n'
        )


@pytest.mark.parametrize(
    ("probability", "action"),
    [
        (0.0, PlanningAction.REJECT),
        (0.59, PlanningAction.REJECT),
        (0.6, PlanningAction.ALLOW),
        (0.61, PlanningAction.ALLOW),
        (1.0, PlanningAction.ALLOW),
    ],
)
def test_the_probability_is_compared_with_the_threshold(
    settings: Settings, probability: float, action: PlanningAction
) -> None:
    guard, _ = make_guard(settings, answer(probability))

    verdict = guard.check(request_with(settings))

    assert verdict.action is action
    assert verdict.allow_probability == probability


@pytest.mark.parametrize(
    ("threshold", "probability", "action"),
    [
        (0.0, 0.0, PlanningAction.ALLOW),
        (1.0, 0.99, PlanningAction.REJECT),
        (1.0, 1.0, PlanningAction.ALLOW),
    ],
)
def test_the_threshold_comes_from_the_settings(
    threshold: float, probability: float, action: PlanningAction
) -> None:
    settings = Settings(_env_file=None, query_guard_allow_threshold=threshold)
    guard, _ = make_guard(settings, answer(probability))

    assert guard.check(request_with(settings)).action is action


def test_the_verdict_carries_the_usage_of_the_call(settings: Settings) -> None:
    guard, _ = make_guard(settings, answer(0.9))

    verdict = guard.check(request_with(settings))

    assert verdict.usage is not None
    assert (verdict.usage.input_tokens, verdict.usage.output_tokens) == (410, 3)


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {
            "mood": ["calm", "tired"],
            "scenario": "studying",
            "preferred_artists": ["Coldplay"],
            "avoid_artists": ["Oasis"],
            "avoid_terms": ["rock", "metal"],
        },
    ],
    ids=["theme_only", "every_field"],
)
def test_one_check_makes_one_call_whatever_the_request_holds(
    settings: Settings, overrides: dict[str, object]
) -> None:
    guard, decider = make_guard(settings, answer(0.9))

    guard.check(request_with(settings, **overrides))

    assert len(decider.requests) == 1
    [sent] = decider.requests
    assert list(sent.questions) == [PROMPT.name]
    assert sent.questions[PROMPT.name] == PROMPT.question


def test_every_text_field_goes_into_one_state_as_data(settings: Settings) -> None:
    guard, decider = make_guard(settings, answer(0.9))
    request = request_with(
        settings,
        theme="放下過去重新開始",
        mood=["希望", "平靜"],
        scenario="深夜",
        preferred_artists=["陳奕迅"],
        avoid_artists=["Oasis"],
        avoid_terms=["搖滾"],
    )

    guard.check(request)

    state = decider.requests[0].state
    assert json.loads(state) == {
        "theme": "放下過去重新開始",
        "mood": ["希望", "平靜"],
        "scenario": "深夜",
        "preferred_artists": ["陳奕迅"],
        "avoid_artists": ["Oasis"],
        "avoid_terms": ["搖滾"],
    }
    assert "放下過去重新開始" in state
    assert "\\u" not in state


def test_fields_the_request_leaves_empty_are_not_sent(settings: Settings) -> None:
    guard, decider = make_guard(settings, answer(0.9))

    guard.check(request_with(settings))

    assert json.loads(decider.requests[0].state) == {"theme": "starting over"}


def test_the_variability_and_song_count_change_nothing(settings: Settings) -> None:
    calm = request_with(settings, variability=0.0, song_count=3)
    wild = request_with(settings, variability=1.0, song_count=40)
    guard, decider = make_guard(settings, answer(0.7), answer(0.7))

    verdicts = [guard.check(calm), guard.check(wild)]

    assert decider.requests[0] == decider.requests[1]
    assert verdicts[0] == verdicts[1]
    assert "variability" not in decider.requests[0].state
    assert "song_count" not in decider.requests[0].state


@pytest.mark.parametrize(
    ("error", "failure", "retryable"),
    [
        (make_decider_error(retryable=True), GuardrailFailure.UNAVAILABLE, True),
        (make_decider_error(retryable=False), GuardrailFailure.UNAVAILABLE, False),
        (
            DeciderError(
                DeciderErrorKind.UNREACHABLE,
                "The decider could not be reached.",
                retryable=True,
            ),
            GuardrailFailure.UNAVAILABLE,
            True,
        ),
        (
            DeciderError(
                DeciderErrorKind.HTTP_STATUS,
                "The decider refused the request with status 401.",
                retryable=False,
                status_code=401,
            ),
            GuardrailFailure.UNAVAILABLE,
            False,
        ),
        (
            DeciderError(
                DeciderErrorKind.INVALID_RESPONSE,
                "The decider returned a response that could not be read.",
                retryable=False,
            ),
            GuardrailFailure.INVALID_RESPONSE,
            False,
        ),
    ],
    ids=["timeout", "timeout_not_retryable", "unreachable", "refused", "unreadable"],
)
def test_a_decider_failure_is_an_error_and_never_an_allow(
    settings: Settings,
    error: DeciderError,
    failure: GuardrailFailure,
    retryable: bool,
) -> None:
    guard, decider = make_guard(settings, error)

    with pytest.raises(GuardrailError) as caught:
        guard.check(request_with(settings))

    assert caught.value.failure is failure
    assert caught.value.retryable is retryable
    assert len(decider.requests) == 1


def test_an_answer_to_another_question_is_an_invalid_response(
    settings: Settings,
) -> None:
    guard, _ = make_guard(settings, answer(0.9, name="something_else"))

    with pytest.raises(GuardrailError) as caught:
        guard.check(request_with(settings))

    assert caught.value.failure is GuardrailFailure.INVALID_RESPONSE
    assert caught.value.retryable is False


def test_a_rating_instead_of_a_yes_no_answer_is_an_invalid_response(
    settings: Settings,
) -> None:
    rating = DeciderResponse.model_validate(
        {
            "model": "strands-decider-2B-qwen3.5-v1-2610",
            "answers": {
                PROMPT.name: {
                    "type": "score",
                    "score": 1.0,
                    "legend": {"0": "low", "1": "high"},
                }
            },
        }
    )
    guard, _ = make_guard(settings, rating)

    with pytest.raises(GuardrailError) as caught:
        guard.check(request_with(settings))

    assert caught.value.failure is GuardrailFailure.INVALID_RESPONSE


def test_a_rejection_is_a_verdict_and_a_failure_is_not(settings: Settings) -> None:
    guard, _ = make_guard(settings, answer(0.01), make_decider_error())

    rejected = guard.check(request_with(settings))

    assert rejected.action is PlanningAction.REJECT
    with pytest.raises(GuardrailError):
        guard.check(request_with(settings))


def test_the_error_message_never_holds_the_request_or_the_decider_text(
    settings: Settings,
) -> None:
    secret = "a secret theme"
    guard, _ = make_guard(
        settings,
        DeciderError(
            DeciderErrorKind.HTTP_STATUS,
            "The decider refused the request with status 500 for a secret theme.",
            retryable=True,
            status_code=500,
        ),
    )

    with pytest.raises(GuardrailError) as caught:
        guard.check(request_with(settings, theme=secret))

    assert secret not in str(caught.value)
    assert "500" not in str(caught.value)
    assert str(caught.value) == "The request check is unavailable."


def test_build_decider_uses_only_the_settings() -> None:
    settings = Settings(
        _env_file=None,
        decider_api=DeciderApi.SYSTEMONE,
        decider_url="http://decider.test:9000",
        decider_api_key=SecretStr("dk-test"),
        evaluator_model="strands-decider-latest",
        evaluator_timeout_seconds=42,
        evaluator_max_attempts=4,
        evaluator_backoff_seconds=1.5,
    )

    decider = build_decider(settings)

    assert isinstance(decider, RetryingDecider)
    assert (decider.max_attempts, decider.backoff_seconds) == (4, 1.5)
    assert isinstance(decider.decider, HttpDecider)
    assert decider.decider.url == "http://decider.test:9000/v1/systemone"
    assert decider.decider.timeout == 42
    assert decider.decider.model == "strands-decider-latest"


def test_the_guard_is_built_on_the_evaluators_decider_settings() -> None:
    settings = Settings(
        _env_file=None,
        decider_url="http://decider.test:9000",
        evaluator_timeout_seconds=42,
    )

    guard = RequestGuard.from_settings(settings)

    assert isinstance(guard.decider, RetryingDecider)
    assert isinstance(guard.decider.decider, HttpDecider)
    assert guard.decider.decider.timeout == 42
    assert guard.prompt == PROMPT
    assert guard.settings is settings
