"""Tests for the retrieval query plan.

A plan is built from a validated ``PlaylistRequest``, so every test builds one
with ``Settings`` as the validation context. The tables name each case and give
the exact query texts expected, which pins down the wording the searches see.
"""

import pytest

from pop_can.config import Settings
from pop_can.playlist import PlaylistRequest
from pop_can.playlist.models import QueryKind, RetrievalQuery
from pop_can.playlist.retrieval import build_query_plan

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


def kinds_and_texts(plan: list[RetrievalQuery]) -> list[tuple[QueryKind, str]]:
    """Reduce a plan to its kinds and texts.

    Args:
        plan: The queries to describe.

    Returns:
        One ``(kind, text)`` pair per query, in plan order.
    """
    return [(query.kind, query.text) for query in plan]


def test_scope_example_plans_the_theme_mood_scenario_and_full_request_queries(
    settings: Settings,
) -> None:
    """The example request gives four predictable queries, theme first."""
    plan = build_query_plan(scope_example(settings), max_queries=4)

    assert kinds_and_texts(plan) == [
        (QueryKind.THEME, "starting over"),
        (QueryKind.THEME_MOOD, "starting over hopeful slightly melancholic"),
        (QueryKind.THEME_SCENARIO, "starting over late-night driving"),
        (
            QueryKind.THEME_MOOD_SCENARIO,
            "starting over hopeful slightly melancholic late-night driving",
        ),
    ]


def test_every_query_carries_the_preferred_artists(settings: Settings) -> None:
    """Preferred artists apply to each query and stay out of the query text."""
    plan = build_query_plan(scope_example(settings), max_queries=4)

    assert [query.preferred_artists for query in plan] == [SCOPE_ARTISTS] * 4
    for query in plan:
        assert not any(artist in query.text for artist in SCOPE_ARTISTS)


def test_queries_do_not_share_their_artist_list(settings: Settings) -> None:
    """Changing one query's artists leaves the others and the request alone."""
    request = scope_example(settings)
    plan = build_query_plan(request, max_queries=4)

    plan[0].preferred_artists.append("Oasis")

    assert plan[1].preferred_artists == SCOPE_ARTISTS
    assert request.preferred_artists == SCOPE_ARTISTS


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        pytest.param(
            {},
            [(QueryKind.THEME, "starting over")],
            id="theme_only",
        ),
        pytest.param(
            {"mood": ["hopeful"]},
            [
                (QueryKind.THEME, "starting over"),
                (QueryKind.THEME_MOOD, "starting over hopeful"),
            ],
            id="mood_only",
        ),
        pytest.param(
            {"scenario": "studying"},
            [
                (QueryKind.THEME, "starting over"),
                (QueryKind.THEME_SCENARIO, "starting over studying"),
            ],
            id="scenario_only",
        ),
        pytest.param(
            {"mood": ["hopeful"], "scenario": "studying"},
            [
                (QueryKind.THEME, "starting over"),
                (QueryKind.THEME_MOOD, "starting over hopeful"),
                (QueryKind.THEME_SCENARIO, "starting over studying"),
                (QueryKind.THEME_MOOD_SCENARIO, "starting over hopeful studying"),
            ],
            id="mood_and_scenario",
        ),
        pytest.param(
            {"scenario": "  late    night \n driving "},
            [
                (QueryKind.THEME, "starting over"),
                (QueryKind.THEME_SCENARIO, "starting over late night driving"),
            ],
            id="inner_whitespace_collapsed",
        ),
        pytest.param(
            {"theme": "放下過去重新開始", "mood": ["希望"]},
            [
                (QueryKind.THEME, "放下過去重新開始"),
                (QueryKind.THEME_MOOD, "放下過去重新開始 希望"),
            ],
            id="chinese_text",
        ),
        pytest.param(
            {"preferred_artists": SCOPE_ARTISTS},
            [(QueryKind.THEME, "starting over")],
            id="artists_alone_add_no_query",
        ),
        pytest.param(
            {
                "avoid_artists": ["Oasis"],
                "avoid_terms": ["rock"],
                "variability": 0.9,
                "song_count": 30,
            },
            [(QueryKind.THEME, "starting over")],
            id="avoid_rules_variability_and_count_add_no_query",
        ),
    ],
)
def test_plan_follows_what_the_request_asks_for(
    settings: Settings,
    overrides: dict[str, object],
    expected: list[tuple[QueryKind, str]],
) -> None:
    """Only the angles the request has words for become queries."""
    plan = build_query_plan(request_with(settings, **overrides), max_queries=4)

    assert kinds_and_texts(plan) == expected


def test_absent_artists_are_not_invented(settings: Settings) -> None:
    """A request without preferred artists gives queries without any."""
    request = request_with(settings, mood=["hopeful"], scenario="studying")

    plan = build_query_plan(request, max_queries=4)

    assert [query.preferred_artists for query in plan] == [[], [], [], []]


def test_avoid_rules_never_reach_the_query_text(settings: Settings) -> None:
    """Avoided artists and terms are never put into a query's text."""
    request = request_with(
        settings,
        mood=["hopeful"],
        scenario="studying",
        avoid_artists=["Oasis"],
        avoid_terms=["rock"],
    )

    plan = build_query_plan(request, max_queries=4)

    for query in plan:
        assert "Oasis" not in query.text
        assert "rock" not in query.text
        assert query.preferred_artists == []


def test_repeated_query_is_kept_once_and_uses_one_place(settings: Settings) -> None:
    """A scenario that repeats the moods, ignoring case, gives one query."""
    request = request_with(settings, mood=["hopeful"], scenario="Hopeful")

    full_plan = build_query_plan(request, max_queries=4)
    one_place = build_query_plan(request, max_queries=2)

    expected = [
        (QueryKind.THEME, "starting over"),
        (QueryKind.THEME_MOOD, "starting over hopeful"),
        (QueryKind.THEME_MOOD_SCENARIO, "starting over hopeful Hopeful"),
    ]
    assert kinds_and_texts(full_plan) == expected
    assert kinds_and_texts(one_place) == expected[:2]


def test_cap_keeps_the_earliest_queries(settings: Settings) -> None:
    """Each cap gives a prefix of the full plan, and never more than exists."""
    request = scope_example(settings)
    full_plan = build_query_plan(request, max_queries=4)

    for cap in range(1, 6):
        plan = build_query_plan(request, max_queries=cap)
        assert plan == full_plan[:cap]
        assert len(plan) == min(cap, 4)


def test_theme_query_survives_the_smallest_cap(settings: Settings) -> None:
    """With room for one query, the theme alone is searched."""
    plan = build_query_plan(scope_example(settings), max_queries=1)

    assert kinds_and_texts(plan) == [(QueryKind.THEME, "starting over")]


@pytest.mark.parametrize("max_queries", [0, -1])
def test_cap_below_one_is_rejected(settings: Settings, max_queries: int) -> None:
    """A plan without the theme query is never returned."""
    with pytest.raises(ValueError, match="max_queries must be at least 1"):
        build_query_plan(scope_example(settings), max_queries=max_queries)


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

    plan = build_query_plan(request, max_queries=4)

    texts = [query.text for query in plan]
    assert plan[0].kind is QueryKind.THEME
    assert all(text.strip() for text in texts)
    assert len({text.casefold() for text in texts}) == len(texts)
    assert build_query_plan(request, max_queries=4) == plan
    assert request.model_dump() == before


def test_cap_comes_from_the_settings(settings: Settings) -> None:
    """The configured cap does not cut the plan the scope example needs."""
    plan = build_query_plan(
        scope_example(settings), max_queries=settings.query_plan_max_count
    )

    assert len(plan) == 4 <= settings.query_plan_max_count


def test_the_full_request_needs_both_a_mood_and_a_scenario(
    settings: Settings,
) -> None:
    """With only one of them, the full request would repeat another query."""
    for overrides in ({"mood": ["hopeful"]}, {"scenario": "studying"}, {}):
        plan = build_query_plan(request_with(settings, **overrides), max_queries=4)

        assert QueryKind.THEME_MOOD_SCENARIO not in [query.kind for query in plan]
