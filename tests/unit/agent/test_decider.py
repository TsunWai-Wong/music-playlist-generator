"""Tests for the decider's wire format and for ``HttpDecider``.

The responses used here have the shape of the decider's documented output. The
requests and responses are also checked against the decider package's own
schema, so a change there that this module no longer matches is noticed.
``HttpDecider`` is tested with a stub in place of ``requests.post``, plus one
real connection to a port nothing listens on. ``RetryingDecider`` is tested with
a scripted decider and a recorded sleep, so no test waits.
"""

import json
import math
import socket
import traceback
from typing import Any

import pytest
import requests
from pydantic import SecretStr, ValidationError

from pop_can.agent.decider import (
    DeciderError,
    DeciderErrorKind,
    DeciderRequest,
    DeciderResponse,
    HttpDecider,
    NoulQuestion,
    RetryingDecider,
    ScoreAnswer,
    ScoreQuestion,
)
from pop_can.config import DeciderApi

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


BASE_URL = "http://decider.example.test:8000"
API_KEY = "dk-very-secret-key"


class StubPost:
    """Stands in for ``requests.post``: returns or raises what it was given."""

    def __init__(self, outcome: requests.Response | Exception) -> None:
        """Remember what every call should do.

        Args:
            outcome: A response to return, or an exception to raise.
        """
        self.outcome = outcome
        self.calls: list[dict[str, Any]] = []

    def __call__(self, url: str, **kwargs: Any) -> requests.Response:
        """Record the call, then return or raise the outcome.

        Args:
            url: The URL that was posted to.
            kwargs: The other arguments of the call.

        Returns:
            The response this stub was given.
        """
        self.calls.append({"url": url, **kwargs})
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def http_response(status: int, body: object) -> requests.Response:
    """Build a real ``requests`` response.

    Args:
        status: The HTTP status.
        body: Text or bytes sent as the body, or an object sent as JSON.

    Returns:
        The response.
    """
    response = requests.Response()
    response.status_code = status
    if isinstance(body, bytes):
        response._content = body
    else:
        response._content = (
            body.encode() if isinstance(body, str) else json.dumps(body).encode()
        )
    return response


def make_decider(
    post: StubPost,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str = BASE_URL,
) -> HttpDecider:
    """Build an ``HttpDecider`` that sends through ``post``.

    Args:
        post: The stub that stands in for ``requests.post``.
        model: The model name to send, if any.
        api_key: The API key, if any.
        base_url: The decider's base URL.

    Returns:
        The decider.
    """
    return HttpDecider(
        base_url=base_url,
        timeout=7.5,
        model=model,
        api_key=None if api_key is None else SecretStr(api_key),
        post=post,
    )


def test_a_call_posts_the_request_and_returns_the_response() -> None:
    """The request goes to ``/v1/systemone`` as JSON, with the timeout."""
    post = StubPost(http_response(200, SCORE_RESPONSE))
    request = make_request()

    response = make_decider(post, base_url=BASE_URL + "/").ask(request)

    assert response == DeciderResponse.model_validate(SCORE_RESPONSE)
    [call] = post.calls
    assert call["url"] == BASE_URL + "/v1/systemone"
    assert call["json"] == request.model_dump(mode="json")
    assert call["timeout"] == 7.5
    assert call["headers"] == {}


CLOUDFLARE_URL = BASE_URL + "/client/v4/accounts/abc/ai/run/@cf/cloudflare/clef"


def make_cloudflare_decider(post: StubPost) -> HttpDecider:
    """Build an ``HttpDecider`` for a model on Cloudflare Workers AI.

    Args:
        post: The stub that stands in for ``requests.post``.

    Returns:
        The decider.
    """
    return HttpDecider(
        base_url=CLOUDFLARE_URL + "/",
        timeout=7.5,
        model="clef",
        api_key=SecretStr(API_KEY),
        api=DeciderApi.CLOUDFLARE,
        post=post,
    )


def test_the_cloudflare_api_posts_to_the_whole_url_and_unwraps_the_result() -> None:
    """The URL is used as given and the answer is read from ``result``."""
    envelope = {"result": SCORE_RESPONSE, "success": True, "errors": [], "messages": []}
    post = StubPost(http_response(200, envelope))
    request = make_request()

    response = make_cloudflare_decider(post).ask(request)

    assert response == DeciderResponse.model_validate(SCORE_RESPONSE)
    [call] = post.calls
    assert call["url"] == CLOUDFLARE_URL
    assert call["json"] == request.model_dump(mode="json") | {"model": "clef"}
    assert call["headers"] == {"Authorization": f"Bearer {API_KEY}"}


def test_the_cloudflare_api_rejects_a_response_without_the_envelope() -> None:
    """A bare response is not what Cloudflare sends, so it is not accepted."""
    post = StubPost(http_response(200, SCORE_RESPONSE))

    with pytest.raises(DeciderError) as caught:
        make_cloudflare_decider(post).ask(make_request())

    assert caught.value.kind is DeciderErrorKind.INVALID_RESPONSE


def test_the_model_name_is_sent_only_when_one_is_set() -> None:
    """Without a model the decider chooses its own."""
    without = StubPost(http_response(200, SCORE_RESPONSE))
    with_model = StubPost(http_response(200, SCORE_RESPONSE))

    make_decider(without).ask(make_request())
    make_decider(with_model, model="strands-decider-latest").ask(make_request())

    assert "model" not in without.calls[0]["json"]
    assert with_model.calls[0]["json"]["model"] == "strands-decider-latest"


def test_the_api_key_is_sent_as_a_bearer_token_only_when_set() -> None:
    """A local decider gets no authorization header; a hosted one gets the key."""
    local = StubPost(http_response(200, SCORE_RESPONSE))
    hosted = StubPost(http_response(200, SCORE_RESPONSE))

    make_decider(local).ask(make_request())
    make_decider(hosted, api_key=API_KEY).ask(make_request())

    assert local.calls[0]["headers"] == {}
    assert hosted.calls[0]["headers"] == {"Authorization": f"Bearer {API_KEY}"}


def test_the_gateway_is_named_only_when_one_is_set() -> None:
    """Without a gateway no gateway header is sent; with one it is."""
    without = StubPost(http_response(200, SCORE_RESPONSE))
    with_gateway = StubPost(http_response(200, SCORE_RESPONSE))

    make_decider(without).ask(make_request())
    HttpDecider(
        base_url=BASE_URL,
        timeout=7.5,
        model=None,
        api_key=None,
        gateway_id="default",
        post=with_gateway,
    ).ask(make_request())

    assert "cf-aig-gateway-id" not in without.calls[0]["headers"]
    assert with_gateway.calls[0]["headers"] == {"cf-aig-gateway-id": "default"}


FAILURES = [
    pytest.param(
        requests.ConnectionError("no route"),
        DeciderErrorKind.UNREACHABLE,
        True,
        None,
        id="connection refused",
    ),
    pytest.param(
        requests.ReadTimeout("Read timed out."),
        DeciderErrorKind.TIMEOUT,
        True,
        None,
        id="read timeout",
    ),
    pytest.param(
        requests.ConnectTimeout("Connect timed out."),
        DeciderErrorKind.TIMEOUT,
        True,
        None,
        id="connect timeout",
    ),
    pytest.param(
        requests.exceptions.MissingSchema("Invalid URL"),
        DeciderErrorKind.UNREACHABLE,
        False,
        None,
        id="bad url",
    ),
    *[
        pytest.param(
            http_response(status, "oops"),
            DeciderErrorKind.HTTP_STATUS,
            retryable,
            status,
            id=f"status {status}",
        )
        for status, retryable in [
            (408, True),
            (429, True),
            (500, True),
            (502, True),
            (503, True),
            (504, True),
            (529, True),
            (401, False),
            (403, False),
            (404, False),
            (422, False),
        ]
    ],
    pytest.param(
        http_response(200, "not json"),
        DeciderErrorKind.INVALID_RESPONSE,
        False,
        200,
        id="not json",
    ),
    pytest.param(
        http_response(200, {"model": "m"}),
        DeciderErrorKind.INVALID_RESPONSE,
        False,
        200,
        id="no answers",
    ),
    pytest.param(
        http_response(
            200, {"model": "m", "answers": {"t": {"type": "noul", "noul": 2}}}
        ),
        DeciderErrorKind.INVALID_RESPONSE,
        False,
        200,
        id="answer out of range",
    ),
]


@pytest.mark.parametrize(("outcome", "kind", "retryable", "status"), FAILURES)
def test_every_failure_becomes_a_decider_error(
    outcome: requests.Response | Exception,
    kind: DeciderErrorKind,
    retryable: bool,
    status: int | None,
) -> None:
    """Each way a call can fail is one error that says whether to try again."""
    with pytest.raises(DeciderError) as caught:
        make_decider(StubPost(outcome)).ask(make_request())

    assert caught.value.kind is kind
    assert caught.value.retryable is retryable
    assert caught.value.status_code == status


def test_errors_never_show_the_url_the_key_or_the_reply() -> None:
    """Nothing secret reaches the message, the repr or the printed traceback."""
    leaky = requests.ConnectionError(
        f"HTTPConnectionPool(host='decider.example.test'): {BASE_URL} {API_KEY}"
    )
    body = f"reply containing {API_KEY}"
    for outcome in (leaky, http_response(500, body), http_response(200, body)):
        with pytest.raises(DeciderError) as caught:
            make_decider(StubPost(outcome), api_key=API_KEY).ask(make_request())

        printed = "".join(traceback.format_exception(caught.value))
        for text in (str(caught.value), repr(caught.value), printed):
            assert API_KEY not in text
            assert "decider.example.test" not in text
            assert "reply containing" not in text


def test_a_real_refused_connection_is_a_retryable_error() -> None:
    """Connecting to a port nothing listens on fails as ``unreachable``."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    decider = HttpDecider(
        base_url=f"http://127.0.0.1:{port}", timeout=2, model=None, api_key=None
    )

    with pytest.raises(DeciderError) as caught:
        decider.ask(make_request())

    assert caught.value.kind is DeciderErrorKind.UNREACHABLE
    assert caught.value.retryable is True


@pytest.mark.parametrize(
    ("outcome", "rate_limited"),
    [
        pytest.param(http_response(429, "slow down"), True, id="status 429"),
        pytest.param(http_response(529, "overloaded"), True, id="status 529"),
        pytest.param(http_response(503, "down"), False, id="status 503"),
        pytest.param(http_response(401, "no key"), False, id="status 401"),
        pytest.param(http_response(422, "bad request"), False, id="status 422"),
        pytest.param(requests.ReadTimeout("slow"), False, id="read timeout"),
        pytest.param(requests.ConnectionError("no route"), False, id="refused"),
    ],
)
def test_only_a_rate_limit_or_overload_is_marked_rate_limited(
    outcome: requests.Response | Exception, rate_limited: bool
) -> None:
    """A timeout is retryable but not rate limited; 429 and 529 are both."""
    with pytest.raises(DeciderError) as caught:
        make_decider(StubPost(outcome)).ask(make_request())

    assert caught.value.rate_limited is rate_limited


class ScriptedDecider:
    """A decider that returns queued outcomes and counts the calls."""

    def __init__(self, *outcomes: DeciderResponse | DeciderError) -> None:
        """Queue what the next calls should return or raise.

        Args:
            outcomes: One response or error per expected call, in order.
        """
        self.outcomes = list(outcomes)
        self.calls = 0

    def ask(self, request: DeciderRequest) -> DeciderResponse:
        """Count the call, then return or raise the next queued outcome.

        Args:
            request: The request that was sent.

        Returns:
            The next queued response.
        """
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, DeciderError):
            raise outcome
        return outcome


def make_failure(*, rate_limited: bool) -> DeciderError:
    """Build a decider error that is, or is not, a rate limit.

    Args:
        rate_limited: Whether the error is a rate limit.

    Returns:
        The error.
    """
    if rate_limited:
        return DeciderError(
            DeciderErrorKind.HTTP_STATUS,
            "The decider refused the request with status 429.",
            retryable=True,
            rate_limited=True,
            status_code=429,
        )
    return DeciderError(
        DeciderErrorKind.TIMEOUT, "The decider did not answer in time.", retryable=True
    )


def make_retrying(
    decider: ScriptedDecider, max_attempts: int = 3, backoff_seconds: float = 4.0
) -> tuple[RetryingDecider, list[float]]:
    """Build a retrying decider whose waits are recorded, not slept.

    Args:
        decider: The scripted decider to ask.
        max_attempts: Most times to ask in all.
        backoff_seconds: The wait before the first new attempt.

    Returns:
        The retrying decider and the list its waits are appended to.
    """
    sleeps: list[float] = []
    return RetryingDecider(
        decider, max_attempts, backoff_seconds, sleeps.append
    ), sleeps


def test_an_answer_on_the_first_try_is_returned_without_waiting() -> None:
    """Nothing is repeated when nothing went wrong."""
    reply = DeciderResponse.model_validate(SCORE_RESPONSE)
    scripted = ScriptedDecider(reply)
    retrying, sleeps = make_retrying(scripted)

    assert retrying.ask(make_request()) == reply
    assert scripted.calls == 1
    assert sleeps == []


def test_a_rate_limit_is_asked_again_after_a_wait() -> None:
    """The second attempt answers, and the wait is half to all of the backoff."""
    reply = DeciderResponse.model_validate(SCORE_RESPONSE)
    scripted = ScriptedDecider(make_failure(rate_limited=True), reply)
    retrying, sleeps = make_retrying(scripted, backoff_seconds=4.0)

    assert retrying.ask(make_request()) == reply
    assert scripted.calls == 2
    [wait] = sleeps
    assert 2.0 <= wait <= 4.0


def test_each_wait_is_twice_as_long_as_the_one_before() -> None:
    """The ranges for the first three waits are 2-4, 4-8 and 8-16 seconds."""
    reply = DeciderResponse.model_validate(SCORE_RESPONSE)
    scripted = ScriptedDecider(*[make_failure(rate_limited=True)] * 3, reply)
    retrying, sleeps = make_retrying(scripted, max_attempts=4, backoff_seconds=4.0)

    retrying.ask(make_request())

    first, second, third = sleeps
    assert 2.0 <= first <= 4.0
    assert 4.0 <= second <= 8.0
    assert 8.0 <= third <= 16.0


def test_the_last_rate_limit_is_raised_after_the_attempts_are_used() -> None:
    """With three attempts there are three calls and two waits, then the error."""
    final = make_failure(rate_limited=True)
    scripted = ScriptedDecider(
        make_failure(rate_limited=True), make_failure(rate_limited=True), final
    )
    retrying, sleeps = make_retrying(scripted, max_attempts=3)

    with pytest.raises(DeciderError) as caught:
        retrying.ask(make_request())

    assert caught.value is final
    assert scripted.calls == 3
    assert len(sleeps) == 2


def test_a_timeout_is_not_asked_again() -> None:
    """A timed-out request may still be running, so it is raised at once."""
    timeout = make_failure(rate_limited=False)
    scripted = ScriptedDecider(timeout)
    retrying, sleeps = make_retrying(scripted)

    with pytest.raises(DeciderError) as caught:
        retrying.ask(make_request())

    assert caught.value is timeout
    assert scripted.calls == 1
    assert sleeps == []


def test_one_attempt_never_asks_again() -> None:
    """``max_attempts`` of 1 turns retrying off."""
    failure = make_failure(rate_limited=True)
    scripted = ScriptedDecider(failure)
    retrying, sleeps = make_retrying(scripted, max_attempts=1)

    with pytest.raises(DeciderError) as caught:
        retrying.ask(make_request())

    assert caught.value is failure
    assert scripted.calls == 1
    assert sleeps == []


def test_real_429_and_529_replies_are_asked_again_until_one_answers() -> None:
    """The flag set by ``HttpDecider`` is what ``RetryingDecider`` acts on."""
    replies = [
        http_response(429, "slow down"),
        http_response(529, "overloaded"),
        http_response(200, SCORE_RESPONSE),
    ]
    calls: list[str] = []

    def post(url: str, **kwargs: Any) -> requests.Response:
        calls.append(url)
        return replies.pop(0)

    http_decider = HttpDecider(
        base_url=BASE_URL, timeout=7.5, model=None, api_key=None, post=post
    )
    retrying = RetryingDecider(http_decider, 3, 1.0, lambda seconds: None)

    response = retrying.ask(make_request())

    assert response == DeciderResponse.model_validate(SCORE_RESPONSE)
    assert len(calls) == 3
