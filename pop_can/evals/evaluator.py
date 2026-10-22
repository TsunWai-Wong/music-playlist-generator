"""Measure how well search and the song evaluator (the decider) work.

Two evaluations read the ground-truth files in ``pop_can/evals/data``:

* ``evaluate_search`` runs each row's request through the text and vector
  search, once for every query of the deterministic fallback plan (``q1`` the
  theme alone, ``q2`` with the moods, ``q3`` with the scenario and ``q4`` with
  both), and reports Hit Rate@K and MRR@K for finding the row's song. The hybrid
  search is fused from the same results at every pairing of the ``--rrf-k`` and
  ``--vector-weight`` levels you give, so the report shows what each level
  changes. Every search is also scored on the merged pool: the results of the
  four queries merged the way the playlist workflow merges them.
* ``evaluate_decider`` asks the decider about a song for each of its requests
  and compares the scores and the ``match`` with the labels.

Both need the services that ``scripts.check_services`` checks, and the decider
run also needs the decider named by ``DECIDER_URL``. Each run writes its scores
to ``<command>_<YYYYmmdd_HHMMSS>.json`` in ``evaluation_results_dir``
(``config.toml``), so results files sort by when the run started. A decider call
can take about 40 seconds, so keep ``--sample-size`` small to try it::

    uv run python -m pop_can.evals.evaluator search \\
        --ground-truth pop_can/evals/data/ground_truth.jsonl --k 5 10 20 30 \\
        --rrf-k 10 20 60 --vector-weight 1 2
    uv run python -m pop_can.evals.evaluator decider \\
        --ground-truth pop_can/evals/data/evaluator_ground_truth.jsonl \\
        --sample-size 10 --seed 42
"""

import argparse
import random
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime
from functools import partial
from itertools import product
from pathlib import Path
from typing import NamedTuple, Protocol, Self

from pydantic import BaseModel, model_validator
from tqdm import tqdm

from pop_can.catalog.song_repository import Song
from pop_can.config import Settings
from pop_can.playlist.evaluator import EvaluatorError, SongEvaluator
from pop_can.playlist.models import (
    EvaluationScores,
    LyricPassage,
    PassageSource,
    PlaylistRequest,
    RetrievalQuery,
    SongCandidate,
    SongSummary,
    StrictModel,
)
from pop_can.playlist.planning import build_fallback_plan
from pop_can.playlist.retrieval import (
    CandidateRetriever,
    merge_query_results,
    retrieval_queries,
)
from pop_can.search.hybrid_search import fuse_rankings

type SearchFunction = Callable[[str, int], Sequence[SongCandidate]]
type Parameter = int | float | list[int] | list[float]


class RetrievalCase(StrictModel):
    """A request written from one song, which search should find.

    Attributes:
        song_id: The song the request was written from: the one right answer.
        title: The song's title.
        artist: The song's singers.
        theme: What the songs should be about.
        mood: The moods the listener wants.
        scenario: The listening situation.
    """

    song_id: int
    title: str
    artist: str
    theme: str
    mood: list[str]
    scenario: str


class RequestFields(StrictModel):
    """The parts of a playlist request that the evaluator judges.

    Attributes:
        theme: What the songs should be about.
        mood: The moods the listener wants.
        scenario: The listening situation.
    """

    theme: str
    mood: list[str]
    scenario: str


class RequestLabels(StrictModel):
    """What the decider should conclude about one song and one request.

    Attributes:
        include: Whether the song belongs on a playlist for the request.
        theme: Whether the song fits the theme.
        mood: Whether the song fits the mood; ``None`` if not labeled.
        scenario: Whether the song fits the scenario; ``None`` if not labeled.
    """

    include: bool
    theme: bool
    mood: bool | None
    scenario: bool | None


class DeciderCase(StrictModel):
    """One song, the requests it is judged against and the expected verdicts.

    Attributes:
        song_id: The song to evaluate.
        title: The song's title.
        requests: The requests by kind, such as ``positive`` or
            ``hard_negative``.
        labels: The expected verdict for each request, under the same kinds.
    """

    song_id: int
    title: str
    requests: dict[str, RequestFields]
    labels: dict[str, RequestLabels]

    @model_validator(mode="after")
    def check_labels_match_requests(self) -> Self:
        """Reject a case in which a request has no label or a label no request.

        Returns:
            The validated case.

        Raises:
            ValueError: If the kinds of requests and labels differ.
        """
        if self.requests.keys() != self.labels.keys():
            raise ValueError("Every request needs a label and every label a request")
        return self


class SearchScore(StrictModel):
    """How well one search found the right song with one kind of query.

    Attributes:
        method: The search: ``text``, ``vector`` or a hybrid level such as
            ``hybrid k=20 tw=1 vw=2`` (``k`` is ``rrf_k``, ``tw`` and ``vw`` the
            text and vector weights).
        query: The kind of query, such as ``theme`` or ``theme_mood``, or
            ``merged_pool`` for the pool the queries make together.
        k: How many results were looked at.
        hit_rate: The share of cases whose song is among the first ``k``.
        mrr: The mean of ``1 / rank`` of the song, counting 0 when it is not
            among the first ``k``.
    """

    method: str
    query: str
    k: int
    hit_rate: float
    mrr: float

    def describe(self) -> str:
        """Describe the score on one line.

        Returns:
            The line.
        """
        return (
            f"{self.query:<15} K={self.k:<3} {self.method:<26} "
            f"hit rate {self.hit_rate:.3f}  MRR {self.mrr:.3f}"
        )


class DeciderOutcome(StrictModel):
    """What the decider said about one song for one request.

    Attributes:
        kind: The kind of request, such as ``positive``.
        labels: What the decider should have concluded.
        scores: The scores the decider gave.
        match: Whether the scores make the song a match.
    """

    kind: str
    labels: RequestLabels
    scores: EvaluationScores
    match: bool


class DeciderSummary(StrictModel):
    """How the decider's verdicts compare with the labels.

    Attributes:
        judged: How many song and request pairs the decider evaluated.
        failures: How many pairs could not be evaluated.
        match_rate: The share of pairs that matched, for each kind of request.
        precision: The share of matches that should have been included.
        recall: The share of pairs to include that matched.
        f1: The harmonic mean of precision and recall.
        dimension_limit: The lowest score that counts as fitting a dimension.
        dimension_accuracy: For each dimension, the share of labeled pairs
            where scoring at least ``dimension_limit`` agrees with the label.
    """

    judged: int
    failures: int
    match_rate: dict[str, float]
    precision: float | None
    recall: float | None
    f1: float | None
    dimension_limit: float
    dimension_accuracy: dict[str, float]

    def describe(self) -> str:
        """Describe the summary in a few lines.

        Returns:
            The lines.
        """
        rates = ", ".join(
            f"{kind} {rate:.3f}" for kind, rate in self.match_rate.items()
        )
        accuracy = ", ".join(
            f"{name} {value:.3f}" for name, value in self.dimension_accuracy.items()
        )
        return "\n".join(
            [
                f"Judged {self.judged}/{self.judged + self.failures} pairs "
                f"({self.failures} failures)",
                f"Match rate by request: {rates}",
                f"Match against include: precision {format_score(self.precision)}, "
                f"recall {format_score(self.recall)}, F1 {format_score(self.f1)}",
                f"Accuracy per dimension at {self.dimension_limit}: {accuracy}",
            ]
        )


class EvaluationRun(StrictModel):
    """One run of an evaluation, as written to its results file.

    Attributes:
        command: The evaluation that ran: ``search`` or ``decider``.
        ran_at: When the run started, with its UTC offset.
        ground_truth: The ground-truth file the run read.
        parameters: The other arguments of the run, such as ``k``, ``rrf_k`` or
            ``seed``.
        results: The scores of the run.
    """

    command: str
    ran_at: datetime
    ground_truth: Path
    parameters: dict[str, Parameter]
    results: list[SearchScore] | DeciderSummary

    def save(self, directory: Path) -> Path:
        """Write the run to a JSON file named after the evaluation and its start.

        The time in the name runs from the year to the second, so file names
        sort in the order the runs started.

        Args:
            directory: The folder for results files; created if missing.

        Returns:
            The file that was written.
        """
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.command}_{self.ran_at:%Y%m%d_%H%M%S}.json"
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        return path


class SongSource(Protocol):
    """Where the evaluator reads songs from."""

    def get_song(self, song_id: int) -> Song:
        """Fetch one song.

        Args:
            song_id: The song's id in the curated catalog.

        Returns:
            The song.
        """


def load_cases[T: BaseModel](path: Path, model: type[T]) -> list[T]:
    """Read a JSON Lines ground-truth file.

    Args:
        path: The file, with one case per line.
        model: The model each line must fit.

    Returns:
        The cases, in file order.
    """
    with path.open(encoding="utf-8") as lines:
        return [model.model_validate_json(line) for line in lines if line.strip()]


def candidate_from_song(song: Song) -> SongCandidate:
    """Build the candidate the decider is shown for a song.

    The full lyric is the one passage, as for a song that only the semantic
    search found.

    Args:
        song: The song, with its lyric.

    Returns:
        The candidate; it has no passage if the song has no lyric.
    """
    passages = (
        [LyricPassage(passage_id="p1", source=PassageSource.LYRIC, text=song.lyric)]
        if song.lyric and song.lyric.strip()
        else []
    )
    return SongCandidate(
        song=SongSummary(song_id=song.song_id, title=song.title, singers=song.singers),
        passages=passages,
    )


def ratio(numerator: int, denominator: int) -> float | None:
    """Divide two counts.

    Args:
        numerator: The count above the line.
        denominator: The count below the line.

    Returns:
        The quotient, or ``None`` if the denominator is 0.
    """
    return numerator / denominator if denominator else None


def format_score(value: float | None) -> str:
    """Write a score for people.

    Args:
        value: The score, or ``None`` if it could not be computed.

    Returns:
        The score to three decimals, or ``n/a``.
    """
    return "n/a" if value is None else f"{value:.3f}"


def dimension_accuracy(
    pairs: Iterable[tuple[float | None, bool | None]], limit: float
) -> float | None:
    """Say how often scoring at least the limit agrees with the label.

    Args:
        pairs: A score and a label for each pair; a pair missing either is
            left out.
        limit: The lowest score that counts as fitting.

    Returns:
        The share of pairs that agree, or ``None`` if no pair has both.
    """
    judged = [
        (score >= limit, label)
        for score, label in pairs
        if score is not None and label is not None
    ]
    return ratio(sum(fits == label for fits, label in judged), len(judged))


def summarize_decider(
    outcomes: Sequence[DeciderOutcome], failures: int, dimension_limit: float
) -> DeciderSummary:
    """Compare the decider's verdicts with the labels.

    Args:
        outcomes: What the decider said about each pair it evaluated.
        failures: How many pairs could not be evaluated.
        dimension_limit: The lowest score that counts as fitting a dimension.

    Returns:
        The summary.
    """
    true_positives = sum(o.match and o.labels.include for o in outcomes)
    false_positives = sum(o.match and not o.labels.include for o in outcomes)
    false_negatives = sum(not o.match and o.labels.include for o in outcomes)
    precision = ratio(true_positives, true_positives + false_positives)
    recall = ratio(true_positives, true_positives + false_negatives)
    if precision is None or recall is None:
        f1 = None
    else:
        f1 = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )

    matches_by_kind: dict[str, list[bool]] = {}
    for outcome in outcomes:
        matches_by_kind.setdefault(outcome.kind, []).append(outcome.match)

    pairs_by_dimension: dict[str, list[tuple[float | None, bool | None]]] = {
        "theme": [(o.scores.theme, o.labels.theme) for o in outcomes],
        "mood": [(o.scores.mood, o.labels.mood) for o in outcomes],
        "scenario": [(o.scores.scenario, o.labels.scenario) for o in outcomes],
    }
    return DeciderSummary(
        judged=len(outcomes),
        failures=failures,
        match_rate={
            kind: sum(matches) / len(matches)
            for kind, matches in matches_by_kind.items()
        },
        precision=precision,
        recall=recall,
        f1=f1,
        dimension_limit=dimension_limit,
        dimension_accuracy={
            name: accuracy
            for name, pairs in pairs_by_dimension.items()
            if (accuracy := dimension_accuracy(pairs, dimension_limit)) is not None
        },
    )


class SearchOutcome(NamedTuple):
    """What the two searches found for one query.

    Attributes:
        song_id: The song the query should find.
        text: The full-text results, best first.
        vector: The semantic results, best first.
    """

    song_id: int
    text: list[SongCandidate]
    vector: list[SongCandidate]


type Fuser = Callable[[SearchOutcome], list[SongCandidate]]


def fuse_outcome(
    outcome: SearchOutcome, rrf_k: int, text_weight: float, vector_weight: float
) -> list[SongCandidate]:
    """Fuse the two rankings of an outcome the way the hybrid search does.

    Args:
        outcome: What the two searches found.
        rrf_k: The Reciprocal Rank Fusion constant.
        text_weight: How much the full-text ranking counts.
        vector_weight: How much the semantic ranking counts.

    Returns:
        The candidates with their fused scores, best first.
    """
    return fuse_rankings(
        outcome.text, outcome.vector, rrf_k, text_weight, vector_weight
    )


class Evalutator:
    """Scores search and the decider against ground-truth cases."""

    settings: Settings
    text_search: SearchFunction
    vector_search: SearchFunction
    songs: SongSource
    song_evaluator: SongEvaluator

    def __init__(
        self,
        settings: Settings,
        text_search: SearchFunction,
        vector_search: SearchFunction,
        songs: SongSource,
        song_evaluator: SongEvaluator,
    ) -> None:
        """Store what the evaluations need.

        Args:
            settings: Settings that hold the query plan, pool size, text weight
                and request limits.
            text_search: The full-text search. It takes a query and how many
                results to return, best first.
            vector_search: The semantic search, called the same way.
            songs: Where to read the songs the decider is asked about.
            song_evaluator: The song evaluator to measure.
        """
        self.settings = settings
        self.text_search = text_search
        self.vector_search = vector_search
        self.songs = songs
        self.song_evaluator = song_evaluator

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        """Build an evaluator on the services that ``settings`` names.

        Loads the embedding model, so build one evaluator and reuse it.

        Args:
            settings: The application settings.

        Returns:
            An evaluator of the text, vector and hybrid search.
        """
        retriever = CandidateRetriever.from_settings(settings)
        searcher = retriever.searcher
        return cls(
            settings,
            lambda query, depth: searcher.text_searcher.search(
                query, depth, settings.passage_max_count, settings.passage_max_length
            ),
            searcher.vector_searcher.search,
            retriever.songs,
            SongEvaluator.from_settings(settings),
        )

    def evaluate_search(
        self,
        cases: Sequence[RetrievalCase],
        k_values: Sequence[int],
        rrf_k_values: Sequence[int],
        vector_weights: Sequence[float],
    ) -> list[SearchScore]:
        """Score the text and vector searches and every level of the hybrid search.

        Both searches run once per query, to the depth of the candidate pool.
        The hybrid search is fused from those same results at every pairing of
        ``rrf_k_values`` and ``vector_weights``, with the configured text
        weight, so the levels differ only in how the rankings are fused. The
        smaller K values are cut from the same rankings. After the scores for
        each query (``q1``, ``q2``, ... by position in the plan) come those of
        the ``merged_pool``: for each case, the results of its queries merged
        by ``merge_query_results``, as the playlist workflow merges them. Each
        query's results are first cut to ``candidate_pool_max``, as a hybrid
        search cuts them. The text and vector searches alone are merged the
        same way, each ranking scored with the configured ``rrf_k``.

        Args:
            cases: The requests and the song each should find.
            k_values: How many results to look at; each at least 1 and at most
                ``candidate_pool_max``.
            rrf_k_values: Levels of the fusion constant; each at least 1.
            vector_weights: Levels of the semantic ranking's weight; each above
                0.

        Returns:
            The scores, which are also printed.

        Raises:
            ValueError: If there are no cases, or a K, an ``rrf_k`` or a weight
                is missing or out of range.
        """
        depth = self.settings.candidate_pool_max
        if not cases:
            raise ValueError("The ground truth has no cases.")
        if not k_values or not 1 <= min(k_values) <= max(k_values) <= depth:
            raise ValueError(f"Every K must be from 1 to candidate_pool_max ({depth}).")
        if not rrf_k_values or min(rrf_k_values) < 1:
            raise ValueError("Every rrf_k must be at least 1.")
        if not vector_weights or min(vector_weights) <= 0:
            raise ValueError("Every vector weight must be above 0.")

        fusers = self._fusers(rrf_k_values, vector_weights)
        lines: dict[str, dict[str, list[list[int]]]] = {}
        for found in self._conduct_search(cases, depth):
            song_id = found[0][1].song_id
            for method, fuser in fusers.items():
                fused = [(query, fuser(outcome)[:depth]) for query, outcome in found]
                rankings = {query.query_id: ranked for query, ranked in fused}
                rankings["merged_pool"] = merge_query_results(
                    fused, depth, self.settings.passage_max_count
                )
                for name, ranked in rankings.items():
                    lines.setdefault(name, {}).setdefault(method, []).append(
                        [int(candidate.song.song_id == song_id) for candidate in ranked]
                    )

        scores: list[SearchScore] = []
        for query, method_lines in lines.items():
            for k in sorted(k_values):
                for method, case_lines in method_lines.items():
                    cut = [line[:k] for line in case_lines]
                    scores.append(
                        SearchScore(
                            method=method,
                            query=query,
                            k=k,
                            hit_rate=self._calculate_hit_rate(cut),
                            mrr=self._calculate_mrr(cut),
                        )
                    )
        previous = scores[0].query
        for score in scores:
            if score.query != previous:
                print()
                previous = score.query
            print(score.describe())
        return scores

    def evaluate_decider(
        self, cases: Sequence[DeciderCase], sample_size: int, seed: int
    ) -> DeciderSummary:
        """Ask the decider about a sample of songs and compare it with the labels.

        Each sampled song is evaluated once for each of its requests. A pair
        whose evaluation fails is counted and skipped, not allowed to stop the
        run.

        Args:
            cases: The songs, their requests and the expected verdicts.
            sample_size: How many songs to sample; all of them if there are
                fewer.
            seed: Seeds the sample, so two runs evaluate the same songs.

        Returns:
            The summary, which is also printed.
        """
        sampled = random.Random(seed).sample(
            list(cases), k=min(sample_size, len(cases))
        )
        outcomes: list[DeciderOutcome] = []
        failures = 0
        for case in tqdm(sampled, desc="Evaluating songs"):
            candidate = candidate_from_song(self.songs.get_song(case.song_id))
            for kind, fields in case.requests.items():
                request = self._request(fields.theme, fields.mood, fields.scenario)
                try:
                    evaluated = self.song_evaluator.evaluate(
                        request, candidate
                    ).evaluated
                except EvaluatorError as error:
                    failures += 1
                    print(
                        f"Evaluation failed for song {case.song_id} ({kind}): {error}"
                    )
                    continue
                outcomes.append(
                    DeciderOutcome(
                        kind=kind,
                        labels=case.labels[kind],
                        scores=evaluated.scores,
                        match=evaluated.match,
                    )
                )
        summary = summarize_decider(
            outcomes, failures, self.settings.match_min_dimension
        )
        print(summary.describe())
        return summary

    def _request(self, theme: str, mood: list[str], scenario: str) -> PlaylistRequest:
        """Build a valid playlist request from the parts that are judged.

        Args:
            theme: What the songs should be about.
            mood: The moods the listener wants.
            scenario: The listening situation.

        Returns:
            The request, asking for the fewest songs allowed.
        """
        return PlaylistRequest.model_validate(
            {
                "theme": theme,
                "mood": mood,
                "scenario": scenario,
                "song_count": self.settings.request_song_count_min,
            },
            context=self.settings,
        )

    def _query_plan(self, case: RetrievalCase) -> list[RetrievalQuery]:
        """Plan the searches for a case the way retrieval plans them.

        Args:
            case: The case to search for.

        Returns:
            The queries, theme first.
        """
        request = self._request(case.theme, case.mood, case.scenario)
        plan = build_fallback_plan(request, self.settings.query_plan_max_count)
        return retrieval_queries(request, plan)

    def _fusers(
        self, rrf_k_values: Sequence[int], vector_weights: Sequence[float]
    ) -> dict[str, Fuser]:
        """Name every search to score and say how to rank an outcome with it.

        The text and vector searches alone are ranked with the configured
        ``rrf_k`` and weights, which only matter once their queries are merged.

        Args:
            rrf_k_values: Levels of the fusion constant.
            vector_weights: Levels of the semantic ranking's weight.

        Returns:
            The text and vector searches, then one hybrid search for each
            pairing of the levels, by name.
        """
        text_weight = self.settings.hybrid_text_weight
        fixed = partial(
            fuse_outcome,
            rrf_k=self.settings.rrf_k,
            text_weight=text_weight,
            vector_weight=self.settings.hybrid_vector_weight,
        )
        fusers: dict[str, Fuser] = {
            "text": lambda outcome: fixed(outcome._replace(vector=[])),
            "vector": lambda outcome: fixed(outcome._replace(text=[])),
        }
        for rrf_k, vector_weight in product(rrf_k_values, vector_weights):
            name = f"hybrid k={rrf_k} tw={text_weight:g} vw={vector_weight:g}"
            fusers[name] = partial(
                fuse_outcome,
                rrf_k=rrf_k,
                text_weight=text_weight,
                vector_weight=vector_weight,
            )
        return fusers

    def _conduct_search(
        self, cases: Sequence[RetrievalCase], depth: int
    ) -> list[list[tuple[RetrievalQuery, SearchOutcome]]]:
        """Run both searches for every query of every case.

        Args:
            cases: The requests and the song each should find.
            depth: How many results to fetch for each query from each search.

        Returns:
            For each case, its queries in plan order with what the searches
            found for each.
        """
        return [
            [
                (
                    query,
                    SearchOutcome(
                        case.song_id,
                        list(self.text_search(query.text, depth)),
                        list(self.vector_search(query.text, depth)),
                    ),
                )
                for query in self._query_plan(case)
            ]
            for case in tqdm(cases, desc="Conducting searches")
        ]

    @staticmethod
    def _calculate_hit_rate(results: Sequence[Sequence[int]]) -> float:
        """Calculate the share of cases whose song is among the results.

        Args:
            results: For each case, 1 where a result is its song, else 0.

        Returns:
            The hit rate.
        """
        return sum(1 in line for line in results) / len(results)

    @staticmethod
    def _calculate_mrr(results: Sequence[Sequence[int]]) -> float:
        """Calculate the mean reciprocal rank of the song.

        Args:
            results: For each case, 1 where a result is its song, else 0.

        Returns:
            The mean of ``1 / rank`` of the song, counting 0 when it is not
            among the results.
        """
        reciprocal_ranks = (
            next((1 / rank for rank, hit in enumerate(line, start=1) if hit), 0.0)
            for line in results
        )
        return sum(reciprocal_ranks) / len(results)


def run_search(
    settings: Settings,
    ground_truth: Path,
    k_values: Sequence[int],
    rrf_k_values: Sequence[int] | None,
    vector_weights: Sequence[float] | None,
) -> tuple[list[SearchScore], Path]:
    """Evaluate the searches and write the run to a results file.

    Args:
        settings: The application settings; they name the results folder and
            the text weight.
        ground_truth: The JSON Lines file of ``RetrievalCase`` rows.
        k_values: How many results to look at; each at least 1.
        rrf_k_values: Levels of the fusion constant to compare; the configured
            ``rrf_k`` if ``None``.
        vector_weights: Levels of the semantic ranking's weight to compare; the
            configured ``hybrid_vector_weight`` if ``None``.

    Returns:
        The scores and the results file.
    """
    rrf_k_values = rrf_k_values or [settings.rrf_k]
    vector_weights = vector_weights or [settings.hybrid_vector_weight]
    cases = load_cases(ground_truth, RetrievalCase)
    ran_at = datetime.now().astimezone()
    scores = Evalutator.from_settings(settings).evaluate_search(
        cases, k_values, rrf_k_values, vector_weights
    )
    run = EvaluationRun(
        command="search",
        ran_at=ran_at,
        ground_truth=ground_truth,
        parameters={
            "k": list(k_values),
            "rrf_k": list(rrf_k_values),
            "text_weight": settings.hybrid_text_weight,
            "vector_weights": list(vector_weights),
        },
        results=scores,
    )
    path = run.save(settings.evaluation_results_dir)
    print(f"Saved {path}")
    return scores, path


def run_decider(
    settings: Settings, ground_truth: Path, sample_size: int, seed: int
) -> tuple[DeciderSummary, Path]:
    """Evaluate the decider and write the run to a results file.

    Args:
        settings: The application settings; they name the results folder.
        ground_truth: The JSON Lines file of ``DeciderCase`` rows.
        sample_size: How many songs to sample.
        seed: Seeds the sample, so two runs evaluate the same songs.

    Returns:
        The summary and the results file.
    """
    cases = load_cases(ground_truth, DeciderCase)
    ran_at = datetime.now().astimezone()
    summary = Evalutator.from_settings(settings).evaluate_decider(
        cases, sample_size, seed
    )
    run = EvaluationRun(
        command="decider",
        ran_at=ran_at,
        ground_truth=ground_truth,
        parameters={"sample_size": sample_size, "seed": seed},
        results=summary,
    )
    path = run.save(settings.evaluation_results_dir)
    print(f"Saved {path}")
    return summary, path


def add_commands(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Add the ``search`` and ``decider`` commands and their arguments.

    Args:
        commands: The sub-commands of a parser, which gain the two evaluations.
    """
    search = commands.add_parser("search", help="Hit Rate@K and MRR@K of the searches")
    search.add_argument("--ground-truth", type=Path, required=True)
    search.add_argument("--k", type=int, nargs="+", required=True)
    search.add_argument(
        "--rrf-k",
        type=int,
        nargs="+",
        help="levels of the fusion constant to compare; the configured rrf_k if omitted",
    )
    search.add_argument(
        "--vector-weight",
        type=float,
        nargs="+",
        help="levels of the semantic ranking's weight to compare; the configured "
        "hybrid_vector_weight if omitted",
    )

    decider = commands.add_parser("decider", help="the decider against the labels")
    decider.add_argument("--ground-truth", type=Path, required=True)
    decider.add_argument("--sample-size", type=int, required=True)
    decider.add_argument("--seed", type=int, required=True)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: Arguments without the program name; ``None`` reads ``sys.argv``.

    Returns:
        The parsed arguments, with the chosen evaluation in ``command``.
    """
    parser = argparse.ArgumentParser(
        description="Measure search or the song evaluator against ground truth."
    )
    add_commands(parser.add_subparsers(dest="command", required=True))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the chosen evaluation, print its scores and write its results file.

    Args:
        argv: Arguments without the program name; ``None`` reads ``sys.argv``.
    """
    args = parse_args(argv)
    settings = Settings()
    if args.command == "search":
        run_search(settings, args.ground_truth, args.k, args.rrf_k, args.vector_weight)
    else:
        run_decider(settings, args.ground_truth, args.sample_size, args.seed)


if __name__ == "__main__":
    main()
