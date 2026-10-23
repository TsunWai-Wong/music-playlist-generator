"""The Strands decider: its wire format and a client for it.

The decider reads a ``state`` and answers a set of named questions. Two kinds
of question are modelled here:

* ``noul``: a yes/no question, answered with the probability of yes.
* ``score``: a rating against an ordered list of levels (from the lowest to
  the highest), answered with the expected level, counted from 0.

The request and response types know nothing about playlists; they follow the
shape of the decider's own schema (``strands_decider.schema``) without
importing it, so using them never depends on that package. The decider also has
``choice`` questions, which are not modelled because nothing uses them yet.

``HttpDecider`` sends a request to the decider's ``POST /v1/systemone``, the
same path whether the decider is a local ``strands-decider serve`` or a hosted
service that follows the Jev API. A decider model on Cloudflare Workers AI
(Clef) is reached with ``DeciderApi.CLOUDFLARE``: the URL is the model's whole
``/ai/run/...`` endpoint and the answer comes wrapped in a ``result`` field.
Every way a call can fail is raised as a
``DeciderError`` with fixed text, so no URL, key or response body reaches a log
or a person. ``RetryingDecider`` wraps any decider and asks again, after a wait,
when the answer was a rate limit.

Like ``models.py`` beside it, this module loads no vendor SDK.
"""

import random
import time
from collections.abc import Callable
from enum import StrEnum
from typing import Annotated, Literal, Protocol, Self

import requests
from opentelemetry import trace
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    model_validator,
)

from pop_can.agent.providers.errors import ErrorClass, classify_error
from pop_can.config import DeciderApi, NonBlankStr, Settings

Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]


class NoulQuestion(BaseModel):
    """A yes/no question, answered with the probability of yes.

    Attributes:
        type: Always ``noul``.
        instructions: The question itself.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["noul"] = "noul"
    instructions: NonBlankStr


class ScoreQuestion(BaseModel):
    """A rating against ordered levels.

    The decider accepts from 2 to 10 levels.

    Attributes:
        type: Always ``score``.
        instructions: The question itself.
        criteria: What each level means, from the lowest level to the highest.
    """

    model_config = ConfigDict(extra="forbid")

    type: Literal["score"] = "score"
    instructions: NonBlankStr
    criteria: list[NonBlankStr] = Field(min_length=2, max_length=10)


DeciderQuestion = Annotated[NoulQuestion | ScoreQuestion, Field(discriminator="type")]


class DeciderRequest(BaseModel):
    """What is sent to the decider.

    Attributes:
        state: The situation the questions are about.
        questions: The questions, by name. The decider answers under the same
            names.
    """

    model_config = ConfigDict(extra="forbid")

    state: NonBlankStr
    questions: dict[str, DeciderQuestion]


class NoulAnswer(BaseModel):
    """The decider's answer to a ``noul`` question.

    Attributes:
        type: Always ``noul``.
        noul: The probability that the answer is yes, from 0 to 1.
    """

    model_config = ConfigDict(extra="ignore")

    type: Literal["noul"]
    noul: Probability


class ScoreAnswer(BaseModel):
    """The decider's answer to a ``score`` question.

    Attributes:
        type: Always ``score``.
        score: The expected level, counted from 0 for the lowest level. It is
            between levels when the decider is unsure which one applies.
        legend: What each level meant, keyed by the level's number as text.
    """

    model_config = ConfigDict(extra="ignore")

    type: Literal["score"]
    score: float = Field(ge=0, allow_inf_nan=False)
    legend: dict[str, str] = Field(min_length=2)

    @model_validator(mode="after")
    def check_score_is_within_the_levels(self) -> Self:
        """Reject a score above the highest level.

        Returns:
            The validated answer.

        Raises:
            ValueError: If ``score`` is greater than the highest level.
        """
        highest = len(self.legend) - 1
        if self.score > highest:
            raise ValueError(f"Score {self.score} is above the highest level {highest}")
        return self

    @property
    def fraction(self) -> Probability:
        """How far up the levels the score is: 0 is the lowest, 1 the highest."""
        return self.score / (len(self.legend) - 1)


DeciderAnswer = Annotated[NoulAnswer | ScoreAnswer, Field(discriminator="type")]


class DeciderUsage(BaseModel):
    """Token counts the decider reports for one call.

    Attributes:
        input_tokens: Tokens read.
        output_tokens: Tokens generated.
    """

    model_config = ConfigDict(extra="ignore")

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)


class DeciderResponse(BaseModel):
    """What the decider returns.

    Fields the decider adds later are ignored, because this is another
    service's contract. Everything read here is still checked.

    Attributes:
        model: The decider model that answered.
        answers: The answer to each question, under the question's name.
        usage: Token counts, if reported.
        latency_ms: How long the call took, in milliseconds, if reported.
    """

    model_config = ConfigDict(extra="ignore")

    model: NonBlankStr
    answers: dict[str, DeciderAnswer]
    usage: DeciderUsage | None = None
    latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class CloudflareEnvelope(BaseModel):
    """Cloudflare's wrapper around the response of a model on Workers AI.

    Attributes:
        result: The decider's response.
    """

    model_config = ConfigDict(extra="ignore")

    result: DeciderResponse


class Decider(Protocol):
    """What the evaluator needs from the decider: one answer set per request."""

    def ask(self, request: DeciderRequest) -> DeciderResponse:
        """Send a request and return the decider's answers.

        Args:
            request: The state and the questions.

        Returns:
            The decider's response.

        Raises:
            DeciderError: If the decider could not be reached, refused the
                request, or returned something unreadable.
        """
        ...


class DeciderErrorKind(StrEnum):
    """How a call to the decider failed."""

    UNREACHABLE = "unreachable"
    TIMEOUT = "timeout"
    HTTP_STATUS = "http_status"
    INVALID_RESPONSE = "invalid_response"


class DeciderError(Exception):
    """A call to the decider failed.

    The message is fixed text built from the kind and the status. It never
    contains the URL, a header, the API key or any part of a response body.

    Attributes:
        kind: How the call failed.
        retryable: Whether asking again later may succeed.
        rate_limited: Whether the decider refused because it is rate limited
            or overloaded, which clears if the caller waits.
        status_code: The HTTP status, if the decider replied with one.
    """

    def __init__(
        self,
        kind: DeciderErrorKind,
        message: str,
        *,
        retryable: bool,
        rate_limited: bool = False,
        status_code: int | None = None,
    ) -> None:
        """Describe a failed call.

        Args:
            kind: How the call failed.
            message: What to tell the reader; must not contain secrets.
            retryable: Whether asking again later may succeed.
            rate_limited: Whether the decider is rate limited or overloaded.
            status_code: The HTTP status, if the decider replied with one.
        """
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable
        self.rate_limited = rate_limited
        self.status_code = status_code


class HttpStatusError(Exception):
    """An HTTP error status, in the shape ``classify_error`` reads.

    Attributes:
        status_code: The HTTP status the decider replied with.
    """

    def __init__(self, status_code: int) -> None:
        """Record the status.

        Args:
            status_code: The HTTP status the decider replied with.
        """
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


def is_retryable(error: Exception) -> bool:
    """Say whether a failed call is worth repeating later.

    Timeouts, dropped connections, server errors and rate limits are, as
    ``classify_error`` reads them. A refused key, an unknown model or a request
    the decider rejects are not.

    Args:
        error: What went wrong, as ``classify_error`` reads it.

    Returns:
        ``True`` if asking again later may succeed.
    """
    return classify_error(error) in (ErrorClass.TRANSIENT, ErrorClass.RATE_LIMITED)


def is_rate_limited(error: Exception) -> bool:
    """Say whether a failed call was refused for rate limiting or overload.

    Args:
        error: What went wrong, as ``classify_error`` reads it.

    Returns:
        ``True`` for a rate limit (429) or an overloaded service (529).
    """
    return classify_error(error) is ErrorClass.RATE_LIMITED


class HttpDecider:
    """Ask a decider over HTTP.

    Each call makes its own request and shares nothing, so calls may be made
    from several threads at once.
    """

    def __init__(
        self,
        base_url: str,
        timeout: float,
        model: str | None,
        api_key: SecretStr | None,
        api: DeciderApi = DeciderApi.SYSTEMONE,
        gateway_id: str | None = None,
        post: Callable[..., requests.Response] = requests.post,
    ) -> None:
        """Set where and how to ask.

        Args:
            base_url: The decider's base URL; the request goes to
                ``/v1/systemone`` under it. For the Cloudflare API it is the
                model's whole ``/ai/run/...`` endpoint.
            timeout: Seconds to wait for each answer.
            model: The model name to send with each request, or ``None`` to
                let the decider use its own.
            api_key: Sent as a bearer token, or ``None`` to send no
                authorization.
            api: How the endpoint is addressed and the response wrapped.
            gateway_id: The Cloudflare AI Gateway to send the request through,
                or ``None`` to name none.
            post: The function that sends the request; replaced in tests.
        """
        self.api = api
        self.gateway_id = gateway_id
        base = base_url.rstrip("/")
        self.url = base if api is DeciderApi.CLOUDFLARE else f"{base}/v1/systemone"
        self.timeout = timeout
        self.model = model
        self.api_key = api_key
        self.post = post

    def ask(self, request: DeciderRequest) -> DeciderResponse:
        """Send a request and return the decider's answers.

        Args:
            request: The state and the questions.

        Returns:
            The decider's response.

        Raises:
            DeciderError: If the decider could not be reached, did not answer in
                time, replied with an error status, or returned a body that is
                not a valid response.
        """
        body = request.model_dump(mode="json")
        if self.model is not None:
            body["model"] = self.model
        headers = {}
        if self.api_key is not None:
            headers["Authorization"] = f"Bearer {self.api_key.get_secret_value()}"
        if self.gateway_id is not None:
            headers["cf-aig-gateway-id"] = self.gateway_id
        try:
            response = self.post(
                self.url, json=body, headers=headers, timeout=self.timeout
            )
        except requests.Timeout as error:
            raise DeciderError(
                DeciderErrorKind.TIMEOUT,
                "The decider did not answer in time.",
                retryable=is_retryable(error),
            ) from None
        except requests.RequestException as error:
            raise DeciderError(
                DeciderErrorKind.UNREACHABLE,
                "The decider could not be reached.",
                retryable=is_retryable(error),
            ) from None
        if response.status_code >= 400:
            refusal = HttpStatusError(response.status_code)
            raise DeciderError(
                DeciderErrorKind.HTTP_STATUS,
                f"The decider refused the request with status {response.status_code}.",
                retryable=is_retryable(refusal),
                rate_limited=is_rate_limited(refusal),
                status_code=response.status_code,
            )
        try:
            if self.api is DeciderApi.CLOUDFLARE:
                return CloudflareEnvelope.model_validate_json(response.content).result
            return DeciderResponse.model_validate_json(response.content)
        except ValidationError:
            raise DeciderError(
                DeciderErrorKind.INVALID_RESPONSE,
                "The decider returned a response that could not be read.",
                retryable=False,
                status_code=response.status_code,
            ) from None


class RetryingDecider:
    """Ask another decider again, after a wait, while it is rate limited.

    Only a rate limit or an overloaded service (HTTP 429 or 529) is asked
    again; both clear when the caller waits. Every other failure is raised at
    once, a timeout included: a request that timed out may still be running on
    the decider, and sending it again would queue behind it. Each call keeps its
    own count, so calls may be made from several threads at once.
    """

    def __init__(
        self,
        decider: Decider,
        max_attempts: int,
        backoff_seconds: float,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Set how often and how long to wait.

        Args:
            decider: The decider to ask.
            max_attempts: Most times to ask in all; 1 never asks again.
            backoff_seconds: The wait before the first new attempt. It doubles
                for each one after, and half of each wait is random so that
                callers rate limited together do not return together.
            sleep: The function that waits; replaced in tests.
        """
        self.decider = decider
        self.max_attempts = max_attempts
        self.backoff_seconds = backoff_seconds
        self.sleep = sleep

    def ask(self, request: DeciderRequest) -> DeciderResponse:
        """Send a request, asking again after a wait if it is rate limited.

        Args:
            request: The state and the questions.

        Returns:
            The decider's response.

        Raises:
            DeciderError: If the last attempt failed, or an attempt failed for
                a reason other than a rate limit.
        """
        for attempt in range(1, self.max_attempts):
            try:
                return self.decider.ask(request)
            except DeciderError as error:
                if not error.rate_limited:
                    raise
                wait = self.wait_seconds(attempt)
                trace.get_current_span().add_event(
                    "rate_limited", {"attempt": attempt, "wait_seconds": wait}
                )
                self.sleep(wait)
        return self.decider.ask(request)

    def wait_seconds(self, attempt: int) -> float:
        """Say how long to wait after a failed attempt.

        Args:
            attempt: Which attempt just failed, counted from 1.

        Returns:
            Between half and all of ``backoff_seconds`` doubled once for each
            earlier attempt.
        """
        full = self.backoff_seconds * 2 ** (attempt - 1)
        return full / 2 + random.uniform(0, full / 2)


def build_decider(settings: Settings) -> Decider:
    """Build the decider that the settings name, retrying while it is rate limited.

    The evaluator and the request guardrail both ask this decider, so they are
    built the same way: the same URL, key, model, timeout and retry limits.

    Args:
        settings: Settings that hold the decider's API, URL, key, model and
            gateway, the timeout and the retry limits.

    Returns:
        An HTTP decider wrapped in a retry for rate limits.
    """
    http_decider = HttpDecider(
        base_url=settings.decider_url,
        timeout=settings.evaluator_timeout_seconds,
        model=settings.evaluator_model,
        api_key=settings.decider_api_key,
        api=settings.decider_api,
        gateway_id=settings.decider_gateway_id,
    )
    return RetryingDecider(
        http_decider,
        max_attempts=settings.evaluator_max_attempts,
        backoff_seconds=settings.evaluator_backoff_seconds,
    )
