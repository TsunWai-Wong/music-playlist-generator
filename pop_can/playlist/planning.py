"""Check a playlist request and plan the searches for it.

``RequestGuard`` comes first: one call to the decider asks whether the request
may proceed under the application's input policy
(``prompts/request_guardrail.toml``). It answers allow or reject, and a failure
to get an answer is an error, never a silent allow.

A language model then rewrites an allowed request into search queries
(``QueryRewriter``),
and code checks what it returned (``validate_query_plan``). How many queries to
ask for depends on the request's variability (``target_query_count``): few
queries that stay close to the request when variability is low, more queries
that explore further when it is high.

The rewriter sees the request as data under fixed instructions
(``prompts/query_rewriter.toml``), has no tools and no database, and answers in a
fixed schema. Its answer is never trusted: ``validate_query_plan`` rejects a
wrong count, a repeated, blank or oversize query, and a query that names a
preferred or avoided artist or an avoided term. Error messages say what was
wrong without quoting the request or the answer, so they are safe to log.
"""

import json
import math
import tomllib
from collections.abc import Sequence
from enum import StrEnum
from typing import Any, Protocol, Self

from pydantic import ConfigDict

from pop_can.agent.decider import (
    Decider,
    DeciderError,
    DeciderErrorKind,
    DeciderRequest,
    DeciderUsage,
    NoulAnswer,
    NoulQuestion,
    Probability,
    build_decider,
)
from pop_can.agent.models import ModelGateway, StructuredResponse
from pop_can.config import NonBlankStr, Settings
from pop_can.playlist.models import (
    PlanningAction,
    PlaylistRequest,
    QueryPlan,
    StrictModel,
)
from pop_can.playlist.prompts import load_prompt
from pop_can.playlist.ranking import variability_position


class InvalidQueryPlan(ValueError):
    """The rewriter's queries cannot be searched.

    The message never contains the request or the queries.
    """


def request_fields(request: PlaylistRequest) -> dict[str, object]:
    """Pick the parts of a request that a model is shown.

    These are the person's own words: the theme, moods, scenario, preferred and
    avoided artists and avoided terms. The ones the request leaves empty are left
    out. The song count and the variability are not text to judge or rewrite, so
    they are not included.

    Args:
        request: The playlist request.

    Returns:
        The non-empty fields by name.
    """
    fields: dict[str, object] = {
        "theme": request.theme,
        "mood": request.mood,
        "scenario": request.scenario,
        "preferred_artists": request.preferred_artists,
        "avoid_artists": request.avoid_artists,
        "avoid_terms": request.avoid_terms,
    }
    return {name: value for name, value in fields.items() if value}


def drop_additional_properties(schema: dict[str, Any]) -> None:
    """Remove ``additionalProperties`` from a model's JSON schema.

    Gemini rejects a response schema that has it, which is what a model that
    forbids extra fields produces. The model still forbids them when it
    validates the answer.

    Args:
        schema: The JSON schema Pydantic generated; changed in place.
    """
    schema.pop("additionalProperties", None)


class RewrittenQueries(StrictModel):
    """What the rewriter must answer with.

    Attributes:
        queries: The rewritten search queries, as the model wrote them. The
            plan validator checks them.
    """

    model_config = ConfigDict(json_schema_extra=drop_additional_properties)

    queries: list[str]


class RewriterPrompt(StrictModel):
    """The rewriter's instructions, from ``prompts/query_rewriter.toml``.

    Attributes:
        version: Changes whenever the wording does.
        system: Fixed instructions; holds no request text.
        prompt: Template for the message; see the file for its placeholders.
    """

    version: int
    system: NonBlankStr
    prompt: NonBlankStr


def load_rewriter_prompt() -> RewriterPrompt:
    """Read the rewriter's instructions.

    Returns:
        The instructions.
    """
    return RewriterPrompt.model_validate(
        tomllib.loads(load_prompt("query_rewriter.toml"))
    )


def target_query_count(request: PlaylistRequest, settings: Settings) -> int:
    """Say how many queries the rewriter must return for a request.

    The count is interpolated between ``query_plan_count_at_min_variability``
    and ``query_plan_count_at_max_variability`` by where the request's
    variability lies in the range requests may have, and rounded half up.

    Args:
        request: The playlist request, validated with ``settings``.
        settings: Settings that hold the two counts, the largest plan and the
            variability range.

    Returns:
        A count from 1 to ``query_plan_max_count`` that never falls as
        variability rises.
    """
    lowest = settings.query_plan_count_at_min_variability
    highest = settings.query_plan_count_at_max_variability
    position = variability_position(request, settings)
    count = math.floor(lowest + position * (highest - lowest) + 0.5)
    return min(count, settings.query_plan_max_count)


def normalize_text(text: str) -> str:
    """Collapse the whitespace in a query to single spaces.

    Args:
        text: The query as the rewriter wrote it.

    Returns:
        The words of ``text`` separated by single spaces.
    """
    return " ".join(text.split())


def forbidden_terms(request: PlaylistRequest) -> list[str]:
    """List the words a rewritten query may not contain.

    These are the preferred and avoided artists and the avoided terms, in lower
    case. One that the request's own theme, moods or scenario already contains is
    left out: the person wrote it, so the rewriter repeating it is not an
    invention.

    Args:
        request: The playlist request.

    Returns:
        The terms to look for in a query, compared ignoring case.
    """
    own_text = " ".join([request.theme, *request.mood, request.scenario or ""])
    own_text = own_text.casefold()
    terms = [*request.preferred_artists, *request.avoid_artists, *request.avoid_terms]
    return [term.casefold() for term in terms if term.casefold() not in own_text]


def validate_query_plan(
    queries: Sequence[str], request: PlaylistRequest, count: int, max_length: int
) -> QueryPlan:
    """Check the queries the rewriter returned and make them a plan.

    Whitespace is normalised. The answer is then rejected, never repaired, if it
    does not hold exactly ``count`` queries, if any query is blank, longer than
    ``max_length`` or the same as another ignoring case, or if any query
    contains a preferred artist, an avoided artist or an avoided term (see
    ``forbidden_terms``). Whether the queries keep the request's intent is not
    checked here.

    Args:
        queries: The queries as the rewriter wrote them.
        request: The playlist request they were written for.
        count: How many queries were asked for.
        max_length: Longest query allowed, in characters.

    Returns:
        The plan, with the normalised queries in the order given.

    Raises:
        InvalidQueryPlan: If any rule is broken. The message does not quote the
            queries.
    """
    texts = [normalize_text(query) for query in queries]
    if len(texts) != count:
        raise InvalidQueryPlan(f"Expected {count} queries, got {len(texts)}.")
    if not all(texts):
        raise InvalidQueryPlan("A query was blank.")
    if any(len(text) > max_length for text in texts):
        raise InvalidQueryPlan(f"A query was longer than {max_length} characters.")
    if len({text.casefold() for text in texts}) != count:
        raise InvalidQueryPlan("A query was repeated.")
    terms = forbidden_terms(request)
    if any(term in text.casefold() for text in texts for term in terms):
        raise InvalidQueryPlan(
            "A query named a preferred or avoided artist or an avoided term."
        )
    return QueryPlan(queries=texts)


class QueryRewriter(Protocol):
    """What the planner needs from a rewriter: queries for a request."""

    def rewrite(
        self, request: PlaylistRequest, count: int
    ) -> StructuredResponse[RewrittenQueries]:
        """Rewrite a request into search queries with one model call.

        Args:
            request: The playlist request.
            count: How many queries to ask for.

        Returns:
            The queries as the model wrote them, unchecked, with the model that
            answered and its token usage.
        """
        ...


class LlmQueryRewriter:
    """Rewrite a request into search queries with a language model.

    One call per rewrite, with no tools, no retries and no conversation
    history. A failed call raises whatever the gateway raises.
    """

    def __init__(
        self, gateway: ModelGateway, prompt: RewriterPrompt, settings: Settings
    ) -> None:
        """Keep what a rewrite needs.

        Args:
            gateway: The model to ask.
            prompt: The instructions.
            settings: Settings that hold the model name, the timeout, the
                longest query and the variability range.
        """
        self.gateway = gateway
        self.prompt = prompt
        self.settings = settings

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        """Build a rewriter that asks the Gemini model named in the settings.

        Args:
            settings: Settings that hold the Gemini API key, the rewriter's
                model and timeout, and the query limits.

        Returns:
            The rewriter.

        Raises:
            ValueError: If the API key or the model name is not set.
        """
        if settings.gemini_api_key is None or settings.query_rewriter_model is None:
            raise ValueError(
                "GEMINI_API_KEY and QUERY_REWRITER_MODEL must both be set to "
                "rewrite queries."
            )
        from pop_can.agent.providers.gemini_provider import GeminiProvider

        gateway = GeminiProvider(
            model=settings.query_rewriter_model,
            api_key=settings.gemini_api_key.get_secret_value(),
            timeout=settings.query_rewriter_timeout_seconds,
        )
        return cls(gateway, load_rewriter_prompt(), settings)

    def rewrite(
        self, request: PlaylistRequest, count: int
    ) -> StructuredResponse[RewrittenQueries]:
        """Rewrite a request into search queries with one model call.

        Args:
            request: The playlist request.
            count: How many queries to ask for.

        Returns:
            The queries as the model wrote them, unchecked, with the model that
            answered and its token usage.
        """
        return self.gateway.generate(
            self.prompt.system,
            self.render(request, count),
            RewrittenQueries,
            model=self.settings.query_rewriter_model,
            timeout=self.settings.query_rewriter_timeout_seconds,
        )

    def render(self, request: PlaylistRequest, count: int) -> str:
        """Fill in the message template for a request.

        The request text appears only inside the JSON data; the fields the
        request leaves empty are left out.

        Args:
            request: The playlist request.
            count: How many queries to ask for.

        Returns:
            The message to send.
        """
        return self.prompt.prompt.format(
            query_count=count,
            max_length=self.settings.query_plan_text_max_length,
            variability_min=self.settings.request_variability_min,
            variability_max=self.settings.request_variability_max,
            variability=request.variability,
            request_json=json.dumps(request_fields(request), ensure_ascii=False),
        )


class GuardrailPrompt(StrictModel):
    """The guardrail's question, from ``prompts/request_guardrail.toml``.

    Attributes:
        version: Changes whenever the wording does.
        name: What the decider's answer is filed under.
        question: The yes/no question, with the policy and its examples.
    """

    version: int
    name: NonBlankStr
    question: NoulQuestion


def parse_guardrail_prompt(text: str) -> GuardrailPrompt:
    """Read the guardrail's question from the text of its prompt file.

    Args:
        text: The TOML text: a ``version`` and exactly one question table.

    Returns:
        The question, named after its table.

    Raises:
        ValueError: If the version is missing or the file holds anything other
            than exactly one question.
    """
    tables = tomllib.loads(text)
    version = tables.pop("version", None)
    if version is None or len(tables) != 1:
        raise ValueError(
            "The guardrail prompt needs a version and exactly one question."
        )
    [(name, table)] = tables.items()
    return GuardrailPrompt(
        version=version, name=name, question=NoulQuestion.model_validate(table)
    )


def load_guardrail_prompt() -> GuardrailPrompt:
    """Read the guardrail's question from ``prompts/request_guardrail.toml``.

    Returns:
        The question.
    """
    return parse_guardrail_prompt(load_prompt("request_guardrail.toml"))


class GuardrailFailure(StrEnum):
    """Why the guardrail gave no usable answer."""

    UNAVAILABLE = "unavailable"
    INVALID_RESPONSE = "invalid_response"


class GuardrailError(Exception):
    """The guardrail could not tell whether the request may proceed.

    This is an operational failure, not a rejection: the request was neither
    allowed nor refused. The message is fixed text and never contains the request
    or anything the decider said.

    Attributes:
        failure: Why there was no usable answer.
        retryable: Whether trying the same request again later may succeed.
    """

    def __init__(self, failure: GuardrailFailure, *, retryable: bool) -> None:
        """Describe the failure.

        Args:
            failure: Why there was no usable answer.
            retryable: Whether trying again later may succeed.
        """
        if failure is GuardrailFailure.UNAVAILABLE:
            message = "The request check is unavailable."
        else:
            message = "The request check gave an answer that could not be used."
        super().__init__(message)
        self.failure = failure
        self.retryable = retryable


class GuardVerdict(StrictModel):
    """The guardrail's decision about one request.

    Attributes:
        action: Whether the request may proceed.
        allow_probability: The probability, from 0 to 1, that the decider gave
            for letting the request proceed.
        usage: The decider's token counts for the call, if it reported them.
    """

    action: PlanningAction
    allow_probability: Probability
    usage: DeciderUsage | None = None


class RequestGuard:
    """Ask the decider whether a playlist request may proceed.

    One decider call per request, whatever the request holds. The decision does
    not depend on the request's variability or song count, which are not sent.
    """

    def __init__(
        self, decider: Decider, prompt: GuardrailPrompt, settings: Settings
    ) -> None:
        """Keep what a check needs.

        Args:
            decider: Carries the question to the decider.
            prompt: The question to ask.
            settings: Settings that hold the allow threshold.
        """
        self.decider = decider
        self.prompt = prompt
        self.settings = settings

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        """Build a guard that asks the decider named in the settings.

        It asks the same decider, with the same timeout and retry limits, as the
        song evaluator.

        Args:
            settings: Settings that hold the decider and the allow threshold.

        Returns:
            The guard.
        """
        return cls(build_decider(settings), load_guardrail_prompt(), settings)

    def check(self, request: PlaylistRequest) -> GuardVerdict:
        """Decide whether a request may proceed.

        The request is allowed when the decider's probability of yes is at least
        ``query_guard_allow_threshold``, and rejected when it is lower.

        Args:
            request: The validated playlist request.

        Returns:
            The decision, the probability behind it and the call's token usage.

        Raises:
            GuardrailError: If the decider could not be asked, or its answer is
                missing or not a yes/no answer. The request is not allowed in
                that case.
        """
        try:
            response = self.decider.ask(self.build_request(request))
        except DeciderError as error:
            if error.kind is DeciderErrorKind.INVALID_RESPONSE:
                failure = GuardrailFailure.INVALID_RESPONSE
            else:
                failure = GuardrailFailure.UNAVAILABLE
            raise GuardrailError(failure, retryable=error.retryable) from error
        answer = response.answers.get(self.prompt.name)
        if not isinstance(answer, NoulAnswer):
            raise GuardrailError(GuardrailFailure.INVALID_RESPONSE, retryable=False)
        allowed = answer.noul >= self.settings.query_guard_allow_threshold
        return GuardVerdict(
            action=PlanningAction.ALLOW if allowed else PlanningAction.REJECT,
            allow_probability=answer.noul,
            usage=response.usage,
        )

    def build_request(self, request: PlaylistRequest) -> DeciderRequest:
        """Build the one decider request for a playlist request.

        All the person's words go into one state, as JSON data.

        Args:
            request: The validated playlist request.

        Returns:
            The state and the guardrail question.
        """
        return DeciderRequest(
            state=json.dumps(request_fields(request), ensure_ascii=False),
            questions={self.prompt.name: self.prompt.question},
        )
