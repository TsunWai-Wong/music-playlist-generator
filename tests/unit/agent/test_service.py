"""Tests for the retry and fallback policy of ``LLMService.generate``.

Providers are scripted fakes registered under test names: each call pops the
next outcome and either raises it or returns it. ``time.sleep`` and the jitter
are patched, so a backoff is recorded rather than waited out, and every service
gets its own cooldown record so one test's resting models never leak into the
next. No network, no model and no ``.env`` are involved.
"""

from dataclasses import dataclass, field
from typing import cast

import httpx
import pytest
from google.genai import errors as genai_errors
from pydantic import BaseModel, ValidationError

from pop_can.agent import ModelGateway, StructuredResponse, Usage, llm_service
from pop_can.agent.llm_service import LLMService
from pop_can.agent.providers import (
    AllModelsFailed,
    CooldownRecord,
    ErrorClass,
    Provider,
    classify_error,
    registry,
)
from pop_can.agent.providers.errors import StructuredOutputError

BACKOFF_SECONDS = 0.5

type Outcome = Exception | StructuredResponse[BaseModel]


class Greeting(BaseModel):
    """The response model the service is asked for."""

    text: str


@dataclass
class Call:
    """The arguments one provider received."""

    system: str
    prompt: str
    model: str | None
    timeout: float


@dataclass
class Script:
    """What a fake provider will do, and what it was asked.

    Attributes:
        outcomes: One per call, in order: raised if an exception, else returned.
        calls: Every call received, in order.
    """

    outcomes: list[Outcome]
    calls: list[Call] = field(default_factory=list)


def make_response(text: str = "hello") -> StructuredResponse[BaseModel]:
    """A successful response that reports usage."""
    return StructuredResponse[BaseModel](
        output=Greeting(text=text),
        model="model-0",
        usage=Usage(input_tokens=12, output_tokens=3, total_tokens=15),
    )


def make_api_error(
    cls: type[genai_errors.APIError], code: int, message: str
) -> genai_errors.APIError:
    """A Gemini SDK error with the given HTTP status and message."""
    return cls(code, {"error": {"message": message, "status": "TEST"}})


def make_validation_error() -> ValidationError:
    """A real pydantic validation error."""
    with pytest.raises(ValidationError) as raised:
        Greeting.model_validate({})
    return raised.value


def install(
    monkeypatch: pytest.MonkeyPatch, name: str, outcomes: list[Outcome]
) -> Script:
    """Register a scripted fake provider under ``name``."""
    script = Script(outcomes)

    class FakeProvider:
        default_model = "fake-default"

        def __init__(self, model: str | None = None, timeout: float | None = None):
            pass

        def generate(
            self,
            system: str,
            prompt: str,
            response_model: type[BaseModel],
            *,
            model: str | None,
            timeout: float,
        ) -> StructuredResponse[BaseModel]:
            script.calls.append(Call(system, prompt, model, timeout))
            outcome = script.outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    monkeypatch.setitem(registry.providers, name, cast(type[Provider], FakeProvider))
    return script


def make_service(
    monkeypatch: pytest.MonkeyPatch, *plans: tuple[list[Outcome], int]
) -> tuple[LLMService, list[Script]]:
    """A service over one fake provider per ``(outcomes, max_attempts)`` plan."""
    scripts = []
    chain: list[dict[str, object]] = []
    for index, (outcomes, max_attempts) in enumerate(plans):
        name = f"fake-{index}"
        scripts.append(install(monkeypatch, name, outcomes))
        chain.append(
            {"provider": name, "model": f"model-{index}", "max_attempts": max_attempts}
        )
    service = LLMService(
        chain=cast(list, chain),
        backoff_seconds=BACKOFF_SECONDS,
        cooldowns=CooldownRecord(),
    )
    return service, scripts


def generate(service: LLMService, model: str | None = None) -> StructuredResponse:
    """One structured call through the service."""
    return service.generate(
        "Be friendly.", "Say hello.", Greeting, model=model, timeout=5.0
    )


@pytest.fixture(autouse=True)
def no_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep ``LLMService`` from loading ``.env`` into the test process."""
    monkeypatch.setattr(llm_service, "load_dotenv", lambda: False)


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record every backoff instead of waiting, with the jitter at its maximum."""
    delays: list[float] = []
    monkeypatch.setattr(llm_service.time, "sleep", delays.append)
    monkeypatch.setattr(llm_service.random, "uniform", lambda low, high: high)
    return delays


def test_a_transient_failure_is_retried_and_the_response_kept_whole(
    monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    success = make_response()
    service, (script,) = make_service(
        monkeypatch, ([httpx.ReadTimeout(""), success], 3)
    )

    response = generate(service)

    assert response == success
    assert response.usage == Usage(input_tokens=12, output_tokens=3, total_tokens=15)
    assert len(script.calls) == 2
    assert sleeps == [BACKOFF_SECONDS]


def test_every_attempt_gets_the_same_request_and_timeout(
    monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    service, (script,) = make_service(
        monkeypatch, ([httpx.ReadTimeout(""), make_response()], 2)
    )

    generate(service)

    assert script.calls == [Call("Be friendly.", "Say hello.", "model-0", 5.0)] * 2


def test_backoff_doubles_between_attempts(
    monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    timeouts: list[Outcome] = [httpx.ReadTimeout("")] * 3
    service, _ = make_service(monkeypatch, ([*timeouts, make_response()], 4))

    generate(service)

    assert sleeps == [BACKOFF_SECONDS, BACKOFF_SECONDS * 2, BACKOFF_SECONDS * 4]


def test_the_number_of_calls_never_exceeds_the_attempt_limits(
    monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    first: list[Outcome] = [httpx.ReadTimeout("")] * 10
    second: list[Outcome] = [httpx.ConnectError("")] * 10
    service, (first_script, second_script) = make_service(
        monkeypatch, (first, 3), (second, 2)
    )

    with pytest.raises(AllModelsFailed) as raised:
        generate(service)

    assert len(first_script.calls) == 3
    assert len(second_script.calls) == 2
    assert len(raised.value.failures) == 5


def test_an_unavailable_model_falls_through_without_a_retry(
    monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    quota = make_api_error(genai_errors.ClientError, 429, "quota exceeded")
    service, (first_script, second_script) = make_service(
        monkeypatch, ([quota], 3), ([make_response()], 3)
    )

    response = generate(service)

    assert response.output == Greeting(text="hello")
    assert len(first_script.calls) == 1
    assert len(second_script.calls) == 1
    assert second_script.calls[0].model == "model-1"
    assert sleeps == []


@pytest.mark.parametrize(
    "error",
    [
        ValueError("bad request"),
        StructuredOutputError("output did not match"),
        make_validation_error(),
    ],
    ids=["unknown", "structured-output", "validation"],
)
def test_permanent_errors_are_raised_at_once_without_retry_or_fallback(
    monkeypatch: pytest.MonkeyPatch, sleeps: list[float], error: Exception
) -> None:
    service, (first_script, second_script) = make_service(
        monkeypatch, ([error], 3), ([make_response()], 3)
    )

    with pytest.raises(Exception) as raised:
        generate(service)

    assert raised.value is error
    assert len(first_script.calls) == 1
    assert second_script.calls == []
    assert sleeps == []


def test_exhaustion_keeps_every_failure_in_order(
    monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    timeout = httpx.ReadTimeout("slow")
    quota = make_api_error(genai_errors.ClientError, 429, "quota exceeded")
    service, _ = make_service(monkeypatch, ([timeout, timeout], 2), ([quota], 2))

    with pytest.raises(AllModelsFailed) as raised:
        generate(service)

    failures = raised.value.failures
    assert [(str(choice), error) for choice, error in failures] == [
        ("fake-0/model-0", timeout),
        ("fake-0/model-0", timeout),
        ("fake-1/model-1", quota),
    ]
    assert raised.value.__cause__ is quota
    assert "ReadTimeout" in str(raised.value)
    assert "fake-1/model-1" in str(raised.value)


def test_a_pinned_model_goes_to_the_first_choice_with_no_fallback(
    monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    quota = make_api_error(genai_errors.ClientError, 429, "quota exceeded")
    service, (first_script, second_script) = make_service(
        monkeypatch, ([quota], 3), ([make_response()], 3)
    )

    with pytest.raises(AllModelsFailed):
        generate(service, model="pinned")

    assert [call.model for call in first_script.calls] == ["pinned"]
    assert second_script.calls == []


def test_the_service_can_stand_in_for_a_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, _ = make_service(monkeypatch, ([make_response("hi")], 1))
    gateway: ModelGateway = service

    response = gateway.generate(
        "Be friendly.", "Say hello.", Greeting, model=None, timeout=5.0
    )

    assert response.output == Greeting(text="hi")


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (httpx.ReadTimeout(""), ErrorClass.TRANSIENT),
        (httpx.ConnectTimeout(""), ErrorClass.TRANSIENT),
        (httpx.ConnectError(""), ErrorClass.TRANSIENT),
        (TimeoutError(), ErrorClass.TRANSIENT),
        (ConnectionRefusedError(), ErrorClass.TRANSIENT),
        (
            make_api_error(genai_errors.ServerError, 503, "overloaded"),
            ErrorClass.TRANSIENT,
        ),
        (
            make_api_error(genai_errors.ClientError, 429, "quota"),
            ErrorClass.RATE_LIMITED,
        ),
        (
            make_api_error(genai_errors.ServerError, 529, "overloaded"),
            ErrorClass.RATE_LIMITED,
        ),
        (
            type("RateLimitError", (Exception,), {})("slow down"),
            ErrorClass.RATE_LIMITED,
        ),
        (
            make_api_error(genai_errors.ClientError, 403, "forbidden"),
            ErrorClass.UNAVAILABLE,
        ),
        (
            make_api_error(genai_errors.ClientError, 400, "API key not valid"),
            ErrorClass.UNAVAILABLE,
        ),
        (
            make_api_error(
                genai_errors.ClientError, 400, "Invalid JSON payload received."
            ),
            ErrorClass.PERMANENT,
        ),
        (StructuredOutputError("no match"), ErrorClass.PERMANENT),
        (make_validation_error(), ErrorClass.PERMANENT),
        (RuntimeError("bug"), ErrorClass.PERMANENT),
    ],
    ids=[
        "read-timeout",
        "connect-timeout",
        "connect-error",
        "builtin-timeout",
        "builtin-connection",
        "server-503",
        "client-429",
        "server-529",
        "rate-limit-error-name",
        "client-403",
        "bad-api-key",
        "bad-schema",
        "structured-output",
        "validation",
        "unknown",
    ],
)
def test_errors_are_classified_by_what_to_do_about_them(
    error: Exception, expected: ErrorClass
) -> None:
    assert classify_error(error) is expected
