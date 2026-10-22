"""Tests for the deterministic fallback query plan and the searches built from it.

A plan is built from a validated ``PlaylistRequest``, so every test builds one
with ``Settings`` as the validation context. The tables name each case and give
the exact query texts expected, which pins down the wording the searches see.
"""

import pytest

from pop_can.config import Settings
from pop_can.playlist import PlaylistRequest
from pop_can.playlist.models import QueryPlan
from pop_can.playlist.planning import build_fallback_plan
from pop_can.playlist.retrieval import retrieval_queries

SCOPE_ARTISTS = ["Coldplay", "Radiohead"]


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove every settings variable so tests see only the values they build."""
    for field_name in Settings.model_fields:
        monkeypatch.delenv(field_name.upper(), raising=False)


@pytest.fixture
def settings() -> Settings:
    """Settings as loaded from ``config.toml``."""
    return Settings(_env_file=None)


def request_with(settings: Settings, **overrides: object) -> PlaylistRequest:
    """Build a request from a minimal valid base plus ``overrides``.

    Args:
        settings: Settings that supply the request limits.
        overrides: Fields that replace or extend the base.

    Returns:
        The validated request.
    """
    fields = {"theme": "starting over", "song_count": 12} | overrides
    return PlaylistRequest.model_validate(fields, context=settings)


def scope_example(settings: Settings) -> PlaylistRequest:
    """Build the normalized example request from the project scope.

    Args:
        settings: Settings that supply the request limits.

    Returns:
        The validated request.
    """
    return request_with(
        settings,
        mood=["hopeful", "slightly melancholic"],
        scenario="late-night driving",
        preferred_artists=SCOPE_ARTISTS,
        variability=0.7,
    )


def test_scope_example_plans_the_theme_mood_scenario_and_full_request_queries(
    settings: Settings,
) -> None:
    """The example request gives four predictable queries, theme first."""
    plan = build_fallback_plan(scope_example(settings), max_queries=4)

    assert plan.queries == [
        "starting over",
        "starting over hopeful slightly melancholic",
        "starting over late-night driving",
        "starting over hopeful slightly melancholic late-night driving",
    ]


def test_the_plan_is_marked_as_a_fallback_and_identifies_queries_by_position(
    settings: Settings,
) -> None:
    """Retrieval and tracing can tell the plan is not the rewriter's."""
    plan = build_fallback_plan(scope_example(settings), max_queries=4)

    assert plan.fallback_used is True
    assert plan.query_ids == ["q1", "q2", "q3", "q4"]


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        pytest.param({}, ["starting over"], id="theme_only"),
        pytest.param(
            {"mood": ["hopeful"]},
            ["starting over", "starting over hopeful"],
            id="mood_only",
        ),
        pytest.param(
            {"scenario": "studying"},
            ["starting over", "starting over studying"],
            id="scenario_only",
        ),
        pytest.param(
            {"mood": ["hopeful"], "scenario": "studying"},
            [
                "starting over",
                "starting over hopeful",
                "starting over studying",
                "starting over hopeful studying",
            ],
            id="mood_and_scenario",
        ),
        pytest.param(
            {"scenario": "  late    night \n driving "},
            ["starting over", "starting over late night driving"],
            id="inner_whitespace_collapsed",
        ),
        pytest.param(
            {"theme": "放下過去重新開始", "mood": ["希望"]},
            ["放下過去重新開始", "放下過去重新開始 希望"],
            id="chinese_text",
        ),
        pytest.param(
            {"preferred_artists": SCOPE_ARTISTS},
            ["starting over"],
            id="artists_alone_add_no_query",
        ),
        pytest.param(
            {
                "avoid_artists": ["Oasis"],
                "avoid_terms": ["rock"],
                "variability": 0.9,
                "song_count": 30,
            },
            ["starting over"],
            id="avoid_rules_variability_and_count_add_no_query",
        ),
    ],
)
def test_plan_follows_what_the_request_asks_for(
    settings: Settings, overrides: dict[str, object], expected: list[str]
) -> None:
    """Only the angles the request has words for become queries."""
    plan = build_fallback_plan(request_with(settings, **overrides), max_queries=4)

    assert plan.queries == expected


def test_avoid_rules_never_reach_the_query_text(settings: Settings) -> None:
    """Avoided artists and terms are never put into a query's text."""
    request = request_with(
        settings,
        mood=["hopeful"],
        scenario="studying",
        avoid_artists=["Oasis"],
        avoid_terms=["rock"],
    )

    plan = build_fallback_plan(request, max_queries=4)

    for text in plan.queries:
        assert "Oasis" not in text
        assert "rock" not in text


def test_preferred_artists_stay_out_of_the_query_text(settings: Settings) -> None:
    """Preferred artists lift songs in the search; they are not search words."""
    plan = build_fallback_plan(scope_example(settings), max_queries=4)

    for text in plan.queries:
        assert not any(artist in text for artist in SCOPE_ARTISTS)


def test_repeated_query_is_kept_once_and_uses_one_place(settings: Settings) -> None:
    """A scenario that repeats the moods, ignoring case, gives one query."""
    request = request_with(settings, mood=["hopeful"], scenario="Hopeful")

    full_plan = build_fallback_plan(request, max_queries=4)
    one_place = build_fallback_plan(request, max_queries=2)

    expected = [
        "starting over",
        "starting over hopeful",
        "starting over hopeful Hopeful",
    ]
    assert full_plan.queries == expected
    assert one_place.queries == expected[:2]


def test_cap_keeps_the_earliest_queries(settings: Settings) -> None:
    """Each cap gives a prefix of the full plan, and never more than exists."""
    request = scope_example(settings)
    full_plan = build_fallback_plan(request, max_queries=4)

    for cap in range(1, 6):
        plan = build_fallback_plan(request, max_queries=cap)
        assert plan.queries == full_plan.queries[:cap]
        assert len(plan.queries) == min(cap, 4)


def test_theme_query_survives_the_smallest_cap(settings: Settings) -> None:
    """With room for one query, the theme alone is searched."""
    plan = build_fallback_plan(scope_example(settings), max_queries=1)

    assert plan.queries == ["starting over"]


@pytest.mark.parametrize("max_queries", [0, -1])
def test_cap_below_one_is_rejected(settings: Settings, max_queries: int) -> None:
    """A plan without the theme query is never returned."""
    with pytest.raises(ValueError, match="max_queries must be at least 1"):
        build_fallback_plan(scope_example(settings), max_queries=max_queries)


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({}, id="theme_only"),
        pytest.param({"mood": ["hopeful"], "scenario": "Hopeful"}, id="repeat"),
        pytest.param(
            {
                "mood": ["hopeful"],
                "scenario": "studying",
                "preferred_artists": SCOPE_ARTISTS,
                "avoid_terms": ["rock"],
            },
            id="everything",
        ),
    ],
)
def test_plan_is_non_empty_distinct_and_repeatable(
    settings: Settings, overrides: dict[str, object]
) -> None:
    """Texts are never blank, never repeat, and the request is left unchanged."""
    request = request_with(settings, **overrides)
    before = request.model_dump()

    plan = build_fallback_plan(request, max_queries=4)

    assert plan.queries[0] == "starting over"
    assert all(text.strip() for text in plan.queries)
    assert len({text.casefold() for text in plan.queries}) == len(plan.queries)
    assert build_fallback_plan(request, max_queries=4) == plan
    assert request.model_dump() == before


def test_cap_comes_from_the_settings(settings: Settings) -> None:
    """The configured cap does not cut the plan the scope example needs."""
    plan = build_fallback_plan(
        scope_example(settings), max_queries=settings.query_plan_max_count
    )

    assert len(plan.queries) == 4 <= settings.query_plan_max_count


@pytest.mark.parametrize(
    ("overrides", "query_count"),
    [({"mood": ["hopeful"]}, 2), ({"scenario": "studying"}, 2), ({}, 1)],
    ids=["mood_only", "scenario_only", "neither"],
)
def test_the_full_request_needs_both_a_mood_and_a_scenario(
    settings: Settings, overrides: dict[str, object], query_count: int
) -> None:
    """With only one of them, the full request would repeat another query."""
    plan = build_fallback_plan(request_with(settings, **overrides), max_queries=4)

    assert len(plan.queries) == query_count


def test_retrieval_queries_are_identified_by_position(settings: Settings) -> None:
    """Each text becomes a query named after its place in the plan."""
    request = scope_example(settings)
    plan = build_fallback_plan(request, max_queries=4)

    queries = retrieval_queries(request, plan)

    assert [query.query_id for query in queries] == ["q1", "q2", "q3", "q4"]
    assert [query.text for query in queries] == plan.queries


def test_every_query_carries_the_preferred_artists_of_the_request(
    settings: Settings,
) -> None:
    """Preferred artists apply to each query, whoever wrote the plan."""
    request = scope_example(settings)
    plan = QueryPlan(queries=["a new beginning", "sunrise after a long night"])

    queries = retrieval_queries(request, plan)

    assert [query.preferred_artists for query in queries] == [SCOPE_ARTISTS] * 2


def test_absent_artists_are_not_invented(settings: Settings) -> None:
    """A request without preferred artists gives queries without any."""
    request = request_with(settings, mood=["hopeful"], scenario="studying")
    plan = build_fallback_plan(request, max_queries=4)

    queries = retrieval_queries(request, plan)

    assert [query.preferred_artists for query in queries] == [[], [], [], []]


def test_queries_do_not_share_their_artist_list(settings: Settings) -> None:
    """Changing one query's artists leaves the others and the request alone."""
    request = scope_example(settings)
    queries = retrieval_queries(request, build_fallback_plan(request, max_queries=4))

    queries[0].preferred_artists.append("Oasis")

    assert queries[1].preferred_artists == SCOPE_ARTISTS
    assert request.preferred_artists == SCOPE_ARTISTS
