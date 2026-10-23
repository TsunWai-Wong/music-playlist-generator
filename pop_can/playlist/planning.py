"""Check a playlist request and plan the searches for it.

``RequestGuard`` comes first: one call to the decider asks whether the request
may proceed under the application's input policy
(``prompts/request_guardrail.toml``). It answers allow or reject, and a failure
to get an answer is an error, never a silent allow.

``PlanningService`` runs the whole stage: the guard, then for an allowed request
the plan. The plan always starts with the base queries, which code builds from
the request's own words (``build_base_plan``).

A language model may add associative queries after them (``QueryRewriter``):
searches that keep the mood and change the story, so that a playlist can hold
songs near the request and not only exact matches. The model writes only a theme
and a scenario for each (``AssociativeQuery``); code adds the request's own mood.
Code checks the text (``validate_query_plan``). How many to ask for depends on
the request's variability (``associative_query_count``): none at the lowest
variability, more as it rises. When the rewriter fails or its answer is invalid,
the plan holds the base queries alone.

The rewriter sees the request as data under fixed instructions
(``prompts/query_rewriter.toml``), has no tools and no database, and answers in a
fixed schema. Its answer is never trusted: ``validate_query_plan`` rejects a
wrong count, a repeated, blank or oversize query, and a query that names a
preferred or avoided artist or an avoided term. Error messages say what was
wrong without quoting the request or the answer, so they are safe to log.
"""

import json
import logging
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
from pop_can.monitoring import log_event
from pop_can.playlist.models import (
    PlanningAction,
    PlanningResult,
    PlaylistRequest,
    QueryPlan,
    StrictModel,
)
from pop_can.playlist.prompts import load_prompt
from pop_can.playlist.ranking import interpolated_count

logger = logging.getLogger(__name__)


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


class AssociativeQuery(StrictModel):
    """One associative query, as the model wrote it.

    The model writes only the theme and the scenario. The mood is the request's
    own, added by ``text``, so that a query always keeps the mood.

    Attributes:
        theme: A related theme, in a short phrase.
        scenario: A related scenario, in a short phrase; ``None`` when the
            request has no scenario.
    """

    model_config = ConfigDict(json_schema_extra=drop_additional_properties)

    theme: str
    scenario: str | None = None

    def text(self, mood: Sequence[str]) -> str:
        """Write the query as search text.

        Args:
            mood: The request's moods.

        Returns:
            The theme, the moods and the scenario, with single spaces between
            words.
        """
        return join_words(self.theme, *mood, self.scenario or "")


class RewrittenQueries(StrictModel):
    """What the rewriter must answer with.

    Attributes:
        queries: The associative queries, as the model wrote them. The plan
            validator checks their text.
    """

    model_config = ConfigDict(json_schema_extra=drop_additional_properties)

    queries: list[AssociativeQuery]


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


def associative_query_count(
    request: PlaylistRequest, settings: Settings, base_count: int
) -> int:
    """Say how many associative queries the rewriter must return for a request.

    The count is interpolated between
    ``associative_query_count_at_min_variability`` and
    ``associative_query_count_at_max_variability`` by where the request's
    variability lies in the range requests may have (see
    ``interpolated_count``), and cut so that the whole plan stays within
    ``query_plan_max_count``.

    Args:
        request: The playlist request, validated with ``settings``.
        settings: Settings that hold the two counts, the largest plan and the
            variability range.
        base_count: How many base queries the plan already holds; at most
            ``query_plan_max_count``.

    Returns:
        A count from 0 that does not fall as variability rises, unless the
        largest plan cuts it.
    """
    count = interpolated_count(
        request,
        settings,
        settings.associative_query_count_at_min_variability,
        settings.associative_query_count_at_max_variability,
    )
    return min(count, settings.query_plan_max_count - base_count)


def join_words(*parts: str) -> str:
    """Join pieces of text into one string with single spaces between words.

    Args:
        parts: Pieces of text; any whitespace inside them is collapsed.

    Returns:
        The words of every piece, in order, separated by one space.
    """
    return " ".join(" ".join(parts).split())


def build_base_plan(request: PlaylistRequest, max_queries: int) -> QueryPlan:
    """Build the base queries for a request from its own words, without a model.

    The queries come in this order: the theme; the theme with the moods, if the
    request has any; the theme with the scenario, if it has one; the theme with
    the moods and the scenario, if it has both. Two queries with the same
    words, ignoring case, are one query, and the first is kept.
    The plan is then cut to ``max_queries`` from the end, so the theme query is
    always kept, and a repeated query never uses up one of the places.

    Args:
        request: The validated playlist request.
        max_queries: Most queries to return; at least 1.

    Returns:
        The distinct queries, theme first. The request is not changed.

    Raises:
        ValueError: If ``max_queries`` is less than 1.
    """
    if max_queries < 1:
        raise ValueError(f"max_queries must be at least 1, got {max_queries}")

    angles = [join_words(request.theme)]
    if request.mood:
        angles.append(join_words(request.theme, *request.mood))
    if request.scenario:
        angles.append(join_words(request.theme, request.scenario))
    if request.mood and request.scenario:
        angles.append(join_words(request.theme, *request.mood, request.scenario))

    distinct: dict[str, str] = {}
    for text in angles:
        distinct.setdefault(text.casefold(), text)
    return QueryPlan(queries=list(distinct.values())[:max_queries])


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
    texts = [join_words(query) for query in queries]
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
    """What the planner needs from a rewriter: associative queries for a request."""

    def rewrite(
        self, request: PlaylistRequest, count: int
    ) -> StructuredResponse[RewrittenQueries]:
        """Write associative search queries for a request with one model call.

        Args:
            request: The playlist request.
            count: How many associative queries to ask for.

        Returns:
            The queries as the model wrote them, unchecked, with the model that
            answered and its token usage.
        """
        ...


class LlmQueryRewriter:
    """Write associative search queries for a request with a language model.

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
        """Write associative search queries for a request with one model call.

        Args:
            request: The playlist request.
            count: How many associative queries to ask for.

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
            count: How many associative queries to ask for.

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


class QueryPlanUnavailable(Exception):
    """The base queries of a request could not be built.

    The message is fixed text and never contains the request.
    """


class RequestChecker(Protocol):
    """What the planner needs from a guard: a verdict for a request."""

    def check(self, request: PlaylistRequest) -> GuardVerdict:
        """Decide whether a request may proceed.

        Args:
            request: The validated playlist request.

        Returns:
            The decision.

        Raises:
            GuardrailError: If no decision could be made.
        """
        ...


class PlanningService:
    """Decide whether a request may proceed and, if so, plan its searches.

    One guard call per request. The plan of an allowed request holds the base
    queries and, when there is a rewriter and the request's variability calls for
    them, the associative queries of one rewriter call. If the rewriter fails or
    returns an invalid answer, the associative queries are left out: the request
    is already allowed, so the base queries alone are safe. A rejection is a
    result, not an error.
    """

    def __init__(
        self,
        guard: RequestChecker,
        rewriter: QueryRewriter | None,
        settings: Settings,
    ) -> None:
        """Keep what planning needs.

        Args:
            guard: Decides whether the request may proceed.
            rewriter: Writes associative queries for an allowed request, or
                ``None`` to plan every request with the base queries alone.
            settings: Settings that hold the query counts and limits.
        """
        self.guard = guard
        self.rewriter = rewriter
        self.settings = settings

    def plan(self, request: PlaylistRequest) -> PlanningResult:
        """Plan the searches for a request, or reject it.

        Args:
            request: The validated playlist request.

        Returns:
            A rejection with no plan, or an allowed result whose plan holds the
            base queries and any associative ones.

        Raises:
            GuardrailError: If the guard could not decide. The request is
                neither allowed nor rejected, and the rewriter is not called.
            QueryPlanUnavailable: If the base queries could not be built.
        """
        verdict = self.guard.check(request)
        if verdict.action is PlanningAction.REJECT:
            return PlanningResult(action=PlanningAction.REJECT)
        return PlanningResult(
            action=PlanningAction.ALLOW, query_plan=self.queries_for(request)
        )

    def queries_for(self, request: PlaylistRequest) -> QueryPlan:
        """Get the search queries for an allowed request.

        The base queries come first, then the associative ones (see
        ``associative_queries``).

        Args:
            request: The validated playlist request.

        Returns:
            The base queries followed by any associative queries.

        Raises:
            QueryPlanUnavailable: If the base queries cannot be built.
        """
        try:
            base = build_base_plan(request, self.settings.query_plan_max_count)
        except ValueError as error:
            raise QueryPlanUnavailable(
                "No search queries could be made for the request."
            ) from error
        extra = self.associative_queries(request, len(base.queries))
        return QueryPlan(queries=[*base.queries, *extra])

    def associative_queries(
        self, request: PlaylistRequest, base_count: int
    ) -> list[str]:
        """Ask the rewriter for the associative queries of a request.

        Nothing is asked when there is no rewriter or the request's variability
        calls for none. The rewriter's answer is checked by
        ``validate_query_plan``. Any failure of the rewriter, whatever the
        provider raised, or of that check gives no associative queries, and is
        logged by its type only, never its text.

        Args:
            request: The validated playlist request.
            base_count: How many base queries the plan holds.

        Returns:
            The checked associative queries; empty when none were asked for or
            the rewriter failed.
        """
        count = associative_query_count(request, self.settings, base_count)
        if self.rewriter is None or count == 0:
            return []
        try:
            response = self.rewriter.rewrite(request, count)
            texts = [query.text(request.mood) for query in response.output.queries]
            return validate_query_plan(
                texts, request, count, self.settings.query_plan_text_max_length
            ).queries
        except Exception as error:
            log_event(
                logger,
                logging.WARNING,
                "query_rewrite_failed",
                error_type=type(error).__name__,
            )
            return []
