"""Tests for the Gemini embedder and how it handles rate limits.

The SDK client is replaced by a fake that answers from a queue, so no network, key
or account is needed and no test waits for real.
"""

import logging
from types import SimpleNamespace
from typing import Any, cast

import pytest
from google.genai import Client, errors
from pydantic import SecretStr

from pop_can.config import Settings
from pop_can.search.gemini_embedder import (
    CreditsDepleted,
    DailyQuotaExhausted,
    GeminiEmbedder,
    QuotaExhausted,
    RateLimitNotLifted,
    quota_ids,
    retry_delay_seconds,
)

MODEL = "gemini-embedding-2"
DAILY = "EmbedContentRequestsPerDayPerProjectPerModel-FreeTier"
PER_MINUTE = "EmbedContentRequestsPerMinutePerProjectPerModel-FreeTier"


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove every settings variable so tests see only the values they build."""
    for field_name in Settings.model_fields:
        monkeypatch.delenv(field_name.upper(), raising=False)


def rate_limit(quota_id: str | None = PER_MINUTE, delay: str | None = "12s") -> Any:
    """Build the error the API raises for a rate limit.

    Args:
        quota_id: The quota named in the error, or ``None`` for none.
        delay: The wait named in the error, such as ``"12s"``, or ``None``.

    Returns:
        The error.
    """
    details: list[dict[str, object]] = []
    if quota_id is not None:
        details.append(
            {
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaId": quota_id}],
            }
        )
    if delay is not None:
        details.append(
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay}
        )
    body = {
        "error": {
            "code": 429,
            "message": "You exceeded your current quota.",
            "status": "RESOURCE_EXHAUSTED",
            "details": details,
        }
    }
    return errors.ClientError(429, body)


def answer(*vectors: list[float]) -> Any:
    """Build the SDK's answer holding the vectors.

    Args:
        vectors: One vector per text.

    Returns:
        A response with an ``embeddings`` list.
    """
    return SimpleNamespace(
        embeddings=[SimpleNamespace(values=vector) for vector in vectors]
    )


class FakeModels:
    """Stand-in for the SDK's ``models`` resource that answers from a queue."""

    def __init__(self, *outcomes: Any) -> None:
        """Queue the answers and errors.

        Args:
            outcomes: One response, or one error to raise, per expected call.
        """
        self.outcomes = list(outcomes)
        self.requests: list[dict[str, Any]] = []

    def embed_content(self, **kwargs: Any) -> Any:
        """Record the call, then return or raise the next outcome.

        Args:
            kwargs: The arguments of the call.

        Returns:
            The next queued response.
        """
        self.requests.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make_embedder(
    models: FakeModels,
    max_attempts: int = 3,
    max_wait_seconds: float = 300,
    sleeps: list[float] | None = None,
) -> GeminiEmbedder:
    """Build an embedder on a fake client.

    Args:
        models: The fake that answers the calls.
        max_attempts: Most times to ask for one batch.
        max_wait_seconds: Longest wait accepted.
        sleeps: A list that collects the waits, if given.

    Returns:
        The embedder.
    """
    collected = sleeps if sleeps is not None else []
    return GeminiEmbedder(
        client=cast(Client, SimpleNamespace(models=models)),
        model=MODEL,
        dimensions=3072,
        max_attempts=max_attempts,
        retry_wait_seconds=60,
        max_wait_seconds=max_wait_seconds,
        sleep=collected.append,
    )


def test_each_text_is_its_own_content_with_the_prefix_and_the_length() -> None:
    models = FakeModels(answer([1.0, 0.0], [0.0, 1.0]))

    vectors = make_embedder(models).encode_batch(
        ["first song", "second song"], "title: none | text: {}"
    )

    [request] = models.requests
    assert request["model"] == MODEL
    texts = [content.parts[0].text for content in request["contents"]]
    assert texts == [
        "title: none | text: first song",
        "title: none | text: second song",
    ]
    assert request["config"].output_dimensionality == 3072
    assert vectors == [[1.0, 0.0], [0.0, 1.0]]


def test_a_different_number_of_vectors_than_texts_is_an_error() -> None:
    with pytest.raises(ValueError, match="asked for 2 vectors, got 1"):
        make_embedder(FakeModels(answer([1.0]))).encode_batch(["a", "b"], "{}")


def test_a_per_minute_limit_is_waited_out_for_as_long_as_the_api_says(
    caplog: pytest.LogCaptureFixture,
) -> None:
    sleeps: list[float] = []
    models = FakeModels(rate_limit(delay="12s"), answer([1.0]))

    with caplog.at_level(logging.WARNING, logger="pop_can.search.gemini_embedder"):
        vectors = make_embedder(models, sleeps=sleeps).encode_batch(["a"], "{}")

    assert vectors == [[1.0]]
    assert sleeps == [12.0]
    assert len(models.requests) == 2
    [record] = caplog.records
    assert record.getMessage() == "embedding_rate_limited"


def test_a_limit_that_names_no_wait_uses_the_configured_one() -> None:
    sleeps: list[float] = []
    models = FakeModels(rate_limit(delay=None), answer([1.0]))

    make_embedder(models, sleeps=sleeps).encode_batch(["a"], "{}")

    assert sleeps == [60.0]


def test_a_daily_quota_stops_at_once_without_waiting() -> None:
    sleeps: list[float] = []
    models = FakeModels(rate_limit(quota_id=DAILY, delay="58830s"), answer([1.0]))

    with pytest.raises(DailyQuotaExhausted, match="daily quota is used up") as caught:
        make_embedder(models, sleeps=sleeps).encode_batch(["a secret song"], "{}")

    assert isinstance(caught.value, RateLimitNotLifted)
    assert sleeps == []
    assert len(models.requests) == 1
    assert "secret" not in str(caught.value)


def test_depleted_credits_stop_at_once_and_are_not_a_rate_limit() -> None:
    sleeps: list[float] = []
    depleted = errors.ClientError(
        402,
        {
            "error": {
                "code": 402,
                "message": "Your prepayment credits are depleted.",
                "status": "RESOURCE_EXHAUSTED",
            }
        },
    )
    models = FakeModels(depleted, answer([1.0]))

    with pytest.raises(CreditsDepleted, match="no credits left") as caught:
        make_embedder(models, sleeps=sleeps).encode_batch(["a secret song"], "{}")

    assert isinstance(caught.value, QuotaExhausted)
    assert not isinstance(caught.value, RateLimitNotLifted)
    assert sleeps == []
    assert len(models.requests) == 1
    assert "secret" not in str(caught.value)


def test_every_stop_is_one_kind_of_exhausted_quota() -> None:
    assert issubclass(DailyQuotaExhausted, QuotaExhausted)
    assert issubclass(RateLimitNotLifted, QuotaExhausted)
    assert issubclass(CreditsDepleted, QuotaExhausted)


def test_a_wait_longer_than_allowed_stops_without_waiting() -> None:
    sleeps: list[float] = []
    models = FakeModels(rate_limit(delay="400s"))

    with pytest.raises(RateLimitNotLifted, match="asked to wait 400 s"):
        make_embedder(models, max_wait_seconds=300, sleeps=sleeps).encode_batch(
            ["a"], "{}"
        )

    assert sleeps == []


def test_a_limit_that_never_lifts_is_reported_after_the_last_attempt() -> None:
    sleeps: list[float] = []
    models = FakeModels(rate_limit(), rate_limit(), rate_limit())

    with pytest.raises(RateLimitNotLifted, match="after 3 attempts") as caught:
        make_embedder(models, max_attempts=3, sleeps=sleeps).encode_batch(["a"], "{}")

    assert not isinstance(caught.value, DailyQuotaExhausted)
    assert len(models.requests) == 3
    assert sleeps == [12.0, 12.0]


def test_another_error_is_raised_as_it_is() -> None:
    bad_request = errors.ClientError(
        400, {"error": {"code": 400, "message": "bad", "status": "INVALID_ARGUMENT"}}
    )
    models = FakeModels(bad_request)

    with pytest.raises(errors.ClientError):
        make_embedder(models).encode_batch(["a"], "{}")

    assert len(models.requests) == 1


def test_the_wait_and_the_quotas_are_read_from_the_error() -> None:
    error = rate_limit(quota_id=DAILY, delay="46s")

    assert retry_delay_seconds(error) == 46.0
    assert quota_ids(error) == [DAILY]


@pytest.mark.parametrize(
    "error",
    [
        errors.ClientError(429, {"error": {"code": 429, "message": "x"}}),
        errors.ClientError(429, "not a mapping"),
        rate_limit(quota_id=None, delay="soon"),
    ],
    ids=["no_details", "not_a_mapping", "unreadable_delay"],
)
def test_an_error_without_readable_details_names_no_wait_and_no_quota(
    error: Any,
) -> None:
    assert retry_delay_seconds(error) is None
    assert quota_ids(error) == []


def test_the_embedder_needs_a_key_and_a_model() -> None:
    with pytest.raises(ValueError, match="EMBEDDING_MODEL and GEMINI_API_KEY"):
        GeminiEmbedder.from_settings(Settings(_env_file=None))
    with pytest.raises(ValueError, match="EMBEDDING_MODEL and GEMINI_API_KEY"):
        GeminiEmbedder.from_settings(
            Settings(_env_file=None, gemini_api_key=SecretStr("k"))
        )


def test_the_embedder_takes_its_model_length_and_limits_from_the_settings() -> None:
    settings = Settings(
        _env_file=None,
        gemini_api_key=SecretStr("test-key"),
        embedding_model="embed-model",
        embedding_dimensions=1536,
        embedding_max_attempts=4,
        embedding_retry_wait_seconds=9,
        embedding_max_wait_seconds=77,
    )

    embedder = GeminiEmbedder.from_settings(settings)

    assert (embedder.model, embedder.dimensions) == ("embed-model", 1536)
    assert embedder._max_attempts == 4
    assert embedder._retry_wait_seconds == 9
    assert embedder._max_wait_seconds == 77


def test_a_query_is_embedded_with_the_query_prefix_and_comes_back_as_one_vector() -> (
    None
):
    models = FakeModels(answer([0.25, 0.75]))

    vector = make_embedder(models).encode("a quiet song")

    [request] = models.requests
    assert [content.parts[0].text for content in request["contents"]] == [
        "task: search result | query: a quiet song"
    ]
    assert vector == [0.25, 0.75]
