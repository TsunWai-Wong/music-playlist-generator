"""Tests for the decider's wire format.

The responses used here have the shape of the decider's documented output. The
requests and responses are also checked against the decider package's own
schema, so a change there that this module no longer matches is noticed.
"""

import math

import pytest
from pydantic import ValidationError

from pop_can.agent.decider import (
    DeciderRequest,
    DeciderResponse,
    NoulQuestion,
    ScoreAnswer,
    ScoreQuestion,
)

LEVELS = ["Not at all", "Partly", "Mostly", "Fully"]
LEGEND = {"0": "Not at all", "1": "Partly", "2": "Mostly", "3": "Fully"}

DOCUMENTED_RESPONSE = {
    "model": "strands-decider-2B-qwen3.5-v1-2610",
    "answers": {"is_urgent": {"type": "noul", "noul": 0.6166}},
    "usage": {"input_tokens": 2995, "output_tokens": 2},
    "latency_ms": 33705.96,
}
SCORE_RESPONSE = {
    "model": "strands-decider-2B-qwen3.5-v1-2610",
    "answers": {
        "theme": {
            "type": "score",
            "score": 2.4,
            "legend": LEGEND,
            "probabilities": {"0": 0.0, "1": 0.2, "2": 0.4, "3": 0.4},
            "confidence": 0.8,
        }
    },
    "usage": {"input_tokens": 2995, "output_tokens": 2},
    "latency_ms": 1200.0,
}


def make_request() -> DeciderRequest:
    """Build a request that holds one question of each kind."""
    return DeciderRequest(
        state="The customer reports that two payments were charged.",
        questions={
            "is_urgent": NoulQuestion(
                instructions="Does this issue require urgent attention?"
            ),
            "severity": ScoreQuestion(
                instructions="How serious is the issue?", criteria=LEVELS
            ),
        },
    )


def test_the_request_serializes_to_a_state_and_named_questions() -> None:
    """The request has the shape the decider documents."""
    assert make_request().model_dump(mode="json") == {
        "state": "The customer reports that two payments were charged.",
        "questions": {
            "is_urgent": {
                "type": "noul",
                "instructions": "Does this issue require urgent attention?",
            },
            "severity": {
                "type": "score",
                "instructions": "How serious is the issue?",
                "criteria": LEVELS,
            },
        },
    }


def test_a_serialized_request_reads_back_as_the_same_request() -> None:
    """Each question comes back as its own kind, told apart by ``type``."""
    request = make_request()

    restored = DeciderRequest.model_validate(request.model_dump(mode="json"))

    assert restored == request
    assert isinstance(restored.questions["severity"], ScoreQuestion)


def test_the_request_is_accepted_by_the_decider_packages_own_schema() -> None:
    """What this module sends validates against ``SystemOneRequest``."""
    schema = pytest.importorskip("strands_decider.schema")

    parsed = schema.SystemOneRequest.model_validate(
        make_request().model_dump(mode="json")
    )

    assert {name: type(q).__name__ for name, q in parsed.questions.items()} == {
        "is_urgent": "NoulQuestion",
        "severity": "ScoreQuestion",
    }


def test_a_blank_state_or_question_is_rejected() -> None:
    """The decider is never sent an empty state or an empty question."""
    with pytest.raises(ValidationError):
        DeciderRequest(state=" ", questions={})
    with pytest.raises(ValidationError):
        NoulQuestion(instructions=" ")
    with pytest.raises(ValidationError):
        ScoreQuestion(instructions=" ", criteria=LEVELS)


@pytest.mark.parametrize(
    "criteria",
    [["Only one level"], [f"Level {n}" for n in range(11)], ["Low", " "]],
    ids=["one level", "eleven levels", "blank level"],
)
def test_a_score_question_needs_two_to_ten_named_levels(criteria: list[str]) -> None:
    """The decider rates against between 2 and 10 levels, each described."""
    with pytest.raises(ValidationError):
        ScoreQuestion(instructions="How much?", criteria=criteria)


def test_a_question_of_a_kind_not_modelled_is_rejected() -> None:
    """A ``choice`` question is refused until something uses it."""
    with pytest.raises(ValidationError):
        DeciderRequest.model_validate(
            {
                "state": "A state.",
                "questions": {
                    "route": {
                        "type": "choice",
                        "instructions": "Which team?",
                        "criteria": {"billing": "Payments", "sales": "Pricing"},
                    }
                },
            }
        )


def test_the_documented_response_parses() -> None:
    """The decider's output shape becomes a typed response."""
    response = DeciderResponse.model_validate(DOCUMENTED_RESPONSE)

    assert response.model == "strands-decider-2B-qwen3.5-v1-2610"
    assert response.answers["is_urgent"].type == "noul"
    assert response.usage is not None
    assert response.usage.input_tokens == 2995
    assert response.usage.output_tokens == 2
    assert response.latency_ms == 33705.96


def test_a_score_answer_parses_and_reports_how_far_up_the_levels_it_is() -> None:
    """A level of 2.4 on levels 0 to 3 is eight tenths of the way up."""
    response = DeciderResponse.model_validate(SCORE_RESPONSE)

    answer = response.answers["theme"]
    assert isinstance(answer, ScoreAnswer)
    assert answer.score == 2.4
    assert answer.fraction == pytest.approx(0.8)


@pytest.mark.parametrize(
    ("score", "expected"),
    [(0, 0.0), (1.5, 0.5), (3, 1.0)],
    ids=["bottom", "mid", "top"],
)
def test_the_ends_of_the_levels_are_zero_and_one(score: float, expected: float) -> None:
    """The lowest level is a fraction of 0 and the highest is 1."""
    answer = ScoreAnswer(type="score", score=score, legend=LEGEND)

    assert answer.fraction == pytest.approx(expected)


@pytest.mark.parametrize("score", [-0.1, 3.1, math.nan, math.inf])
def test_a_score_outside_the_levels_is_rejected(score: float) -> None:
    """A score below the lowest or above the highest level is an error."""
    with pytest.raises(ValidationError):
        ScoreAnswer(type="score", score=score, legend=LEGEND)


def test_a_score_answer_needs_a_legend_of_at_least_two_levels() -> None:
    """Without levels there is nothing to measure the score against."""
    with pytest.raises(ValidationError):
        ScoreAnswer(type="score", score=0.0, legend={"0": "Only"})


def test_both_kinds_of_answer_are_accepted_by_the_decider_packages_schema() -> None:
    """The documented outputs are also valid for the package's response type."""
    schema = pytest.importorskip("strands_decider.schema")

    assert schema.SystemOneResponse.model_validate(DOCUMENTED_RESPONSE)
    assert schema.SystemOneResponse.model_validate(SCORE_RESPONSE)


def test_usage_and_latency_are_optional_and_unknown_fields_are_ignored() -> None:
    """A response without telemetry, or with extra fields, still parses."""
    response = DeciderResponse.model_validate(
        {
            "model": "strands-decider",
            "answers": {"theme": {"type": "noul", "noul": 0.5, "note": "x"}},
            "trace_id": "abc",
        }
    )

    assert response.usage is None
    assert response.latency_ms is None


@pytest.mark.parametrize("value", [-0.1, 1.1, math.nan, math.inf])
def test_a_yes_no_answer_outside_zero_to_one_is_rejected(value: float) -> None:
    """A probability the decider returns outside the scale is an error."""
    data = DOCUMENTED_RESPONSE | {"answers": {"theme": {"type": "noul", "noul": value}}}

    with pytest.raises(ValidationError):
        DeciderResponse.model_validate(data)


def test_an_answer_of_a_kind_not_modelled_is_rejected() -> None:
    """A ``choice`` answer is refused until something uses it."""
    data = DOCUMENTED_RESPONSE | {
        "answers": {"theme": {"type": "choice", "choice": "billing", "confidence": 1.0}}
    }

    with pytest.raises(ValidationError):
        DeciderResponse.model_validate(data)


@pytest.mark.parametrize(
    "bad",
    [{"input_tokens": -1, "output_tokens": 2}, {"input_tokens": 1}],
    ids=["negative tokens", "missing output tokens"],
)
def test_invalid_usage_is_rejected(bad: dict[str, int]) -> None:
    """Token counts must be present and not negative when usage is given."""
    with pytest.raises(ValidationError):
        DeciderResponse.model_validate(DOCUMENTED_RESPONSE | {"usage": bad})


def test_a_negative_latency_is_rejected() -> None:
    """A latency below zero cannot be real."""
    with pytest.raises(ValidationError):
        DeciderResponse.model_validate(DOCUMENTED_RESPONSE | {"latency_ms": -1.0})
