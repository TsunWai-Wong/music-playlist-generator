"""Embed text with a Gemini embedding model, waiting out per-minute rate limits.

``GeminiEmbedder`` has the same ``encode_batch(texts, prompt)`` call as the local
``Embedder``, so the embed stage (``pop_can.etl.song_embedder``) can use either.

A rate limit is handled by what the API says it is:

* A per-minute limit names a wait of seconds; the batch is asked again after it.
* A per-day limit (the quota id says ``PerDay``) clears only at the daily reset,
  hours away, so the call stops at once with ``DailyQuotaExhausted``. The caller can
  run again after the reset, or with another key; work already stored is kept.
* Any wait longer than ``embedding_max_wait_seconds`` is treated the same way.
* A payment error (HTTP 402: the prepaid credits are used up) cannot be waited out
  at all, so the call stops at once with ``CreditsDepleted``. Another key, or more
  credits, is needed.

All three stops are ``QuotaExhausted``, so a caller can handle them together. Errors
never contain the key, the texts or the request.
"""

import logging
import time
from collections.abc import Callable, Sequence
from http import HTTPStatus
from typing import Self

from google import genai
from google.genai import errors, types
from openinference.semconv.trace import EmbeddingAttributes, SpanAttributes

from pop_can.agent.providers.errors import ErrorClass, classify_error
from pop_can.config import Settings
from pop_can.monitoring import get_tracer, log_event
from pop_can.search.prompts import DOCUMENT_PROMPT, QUERY_PROMPT

logger = logging.getLogger(__name__)

tracer = get_tracer(__name__)

DAILY_QUOTA_MARKER = "PerDay"


class QuotaExhausted(RuntimeError):
    """The API cannot be used now, and waiting a short while will not change that."""


class RateLimitNotLifted(QuotaExhausted):
    """The API was still rate limited after the last attempt, or asked for too long a wait."""


class DailyQuotaExhausted(RateLimitNotLifted):
    """A per-day quota is used up, so the limit lifts only at the daily reset."""


class CreditsDepleted(QuotaExhausted):
    """The account's prepaid credits are used up, so no call is answered."""


def error_entries(error: errors.APIError) -> list[dict[str, object]]:
    """Read the detail entries of an API error.

    Args:
        error: The error the API raised.

    Returns:
        The entries of ``error.details``, or an empty list when there are none.
    """
    details = error.details
    if not isinstance(details, dict):
        return []
    entries = details.get("error", {}).get("details", [])
    return [entry for entry in entries if isinstance(entry, dict)]


def retry_delay_seconds(error: errors.APIError) -> float | None:
    """Read the wait a rate-limit error asks for.

    The API puts it in the error's ``RetryInfo`` entry as text such as ``"46s"``.

    Args:
        error: The error the API raised.

    Returns:
        The wait in seconds, or ``None`` when the error names none or it cannot
        be read.
    """
    for entry in error_entries(error):
        delay = entry.get("retryDelay")
        if isinstance(delay, str) and delay.endswith("s"):
            try:
                return float(delay.removesuffix("s"))
            except ValueError:
                return None
    return None


def quota_ids(error: errors.APIError) -> list[str]:
    """Read the names of the quotas a rate-limit error says were exceeded.

    Args:
        error: The error the API raised.

    Returns:
        The quota ids from the error's ``QuotaFailure`` entry, such as
        ``EmbedContentRequestsPerDayPerProjectPerModel-FreeTier``.
    """
    ids: list[str] = []
    for entry in error_entries(error):
        violations = entry.get("violations")
        if not isinstance(violations, list):
            continue
        for violation in violations:
            quota_id = violation.get("quotaId") if isinstance(violation, dict) else None
            if isinstance(quota_id, str):
                ids.append(quota_id)
    return ids


class GeminiEmbedder:
    """Embeds texts with a Gemini embedding model."""

    def __init__(
        self,
        client: genai.Client,
        model: str,
        dimensions: int,
        max_attempts: int,
        retry_wait_seconds: float,
        max_wait_seconds: float,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Set the model and the rules for asking again.

        Args:
            client: The Gemini API client.
            model: The embedding model, for example ``gemini-embedding-2``.
            dimensions: Length of each vector asked for.
            max_attempts: Most times to ask for one batch when rate limited,
                counting the first.
            retry_wait_seconds: Wait before asking again when the rate limit names
                no wait of its own.
            max_wait_seconds: Longest wait accepted; a limit that asks for more
                stops the call.
            sleep: Waits for a number of seconds; replaced in tests.
        """
        self._client = client
        self.model = model
        self.dimensions: int | None = dimensions
        self._max_attempts = max_attempts
        self._retry_wait_seconds = retry_wait_seconds
        self._max_wait_seconds = max_wait_seconds
        self._sleep = sleep

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        """Build an embedder from the Gemini key, model and limits in the settings.

        Args:
            settings: Settings that hold the key, the model, the vector length and
                the retry rules.

        Returns:
            The embedder.

        Raises:
            ValueError: If the Gemini API key or the embedding model is not set.
        """
        if settings.embedding_model is None or settings.gemini_api_key is None:
            raise ValueError("EMBEDDING_MODEL and GEMINI_API_KEY must both be set.")
        return cls(
            client=genai.Client(api_key=settings.gemini_api_key.get_secret_value()),
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            max_attempts=settings.embedding_max_attempts,
            retry_wait_seconds=settings.embedding_retry_wait_seconds,
            max_wait_seconds=settings.embedding_max_wait_seconds,
        )

    def encode(self, text: str, prompt: str = QUERY_PROMPT) -> list[float]:
        """Embed one search query, inside an ``embed_query`` trace span.

        Only this single-text path is traced; ``encode_batch`` is also the
        ingest path, where a span per batch would bury the query traces.

        Args:
            text: The query.
            prompt: The prefix that tells the model the text is a query.

        Returns:
            The query's vector.

        Raises:
            QuotaExhausted: As ``encode_batch``.
        """
        with tracer.start_as_current_span(
            "embed_query", openinference_span_kind="embedding"
        ) as span:
            span.set_input(text)
            span.set_attribute(SpanAttributes.EMBEDDING_MODEL_NAME, self.model)
            span.set_attribute(
                f"{SpanAttributes.EMBEDDING_EMBEDDINGS}.0."
                f"{EmbeddingAttributes.EMBEDDING_TEXT}",
                text,
            )
            return self.encode_batch([text], prompt)[0]

    def encode_batch(
        self, texts: Sequence[str], prompt: str = DOCUMENT_PROMPT
    ) -> list[list[float]]:
        """Embed texts, waiting and asking again when rate limited per minute.

        Each text goes in its own ``Content``: a list of plain strings would come
        back as one vector for the whole list.

        Args:
            texts: The texts to embed.
            prompt: The prefix that tells the model what the text is for, with
                ``{}`` where the text goes.

        Returns:
            One vector per text, in the same order.

        Raises:
            CreditsDepleted: If the API says the prepaid credits are used up.
            DailyQuotaExhausted: If the API says a per-day quota is used up.
            RateLimitNotLifted: If the API was rate limited on every attempt, or
                asked for a wait longer than allowed.
            ValueError: If the API returned a different number of vectors than
                texts.
            errors.APIError: For any failure that is not a rate limit.
        """
        contents: list[types.ContentUnionDict] = [
            types.Content(parts=[types.Part(text=prompt.format(text))])
            for text in texts
        ]
        config = types.EmbedContentConfig(output_dimensionality=self.dimensions)
        for attempt in range(1, self._max_attempts + 1):
            try:
                response = self._client.models.embed_content(
                    model=self.model, contents=contents, config=config
                )
            except errors.APIError as error:
                if error.code == HTTPStatus.PAYMENT_REQUIRED:
                    raise CreditsDepleted(
                        f"the account has no credits left: {error.message}"
                    ) from error
                if classify_error(error) is not ErrorClass.RATE_LIMITED:
                    raise
                self._wait_or_stop(error, attempt)
                continue
            vectors = [
                list(embedding.values or []) for embedding in response.embeddings or []
            ]
            if len(vectors) != len(texts):
                raise ValueError(f"asked for {len(texts)} vectors, got {len(vectors)}")
            return vectors
        raise AssertionError(
            "max_attempts is at least 1, so the loop returns or raises"
        )

    def _wait_or_stop(self, error: errors.APIError, attempt: int) -> None:
        """Wait out a per-minute rate limit, or raise when waiting is no use.

        Args:
            error: The rate-limit error.
            attempt: Which attempt just failed, counted from 1.

        Raises:
            DailyQuotaExhausted: If a per-day quota is used up.
            RateLimitNotLifted: If this was the last attempt, or the wait asked for
                is longer than allowed.
        """
        if any(DAILY_QUOTA_MARKER in quota for quota in quota_ids(error)):
            raise DailyQuotaExhausted(
                f"the daily quota is used up: {error.message}"
            ) from error
        if attempt == self._max_attempts:
            raise RateLimitNotLifted(
                f"still rate limited after {attempt} attempts: {error.message}"
            ) from error
        wait = retry_delay_seconds(error) or self._retry_wait_seconds
        if wait > self._max_wait_seconds:
            raise RateLimitNotLifted(
                f"asked to wait {wait:.0f} s, more than the {self._max_wait_seconds:.0f} s "
                f"allowed: {error.message}"
            ) from error
        log_event(
            logger,
            logging.WARNING,
            "embedding_rate_limited",
            wait_seconds=wait,
            attempt=attempt,
            max_attempts=self._max_attempts,
        )
        self._sleep(wait)
