"""Draw the scores of ``pop_can.evals.evaluator`` as charts.

``plot_search`` turns the scores of ``evaluate_search`` into a grid of line
charts, and ``plot_decider`` turns the summary of ``evaluate_decider`` into
bar charts. The command line takes the arguments of the evaluator, runs the
evaluation and saves the chart as a PNG beside the run's results file, under the
same name. It needs the same services as the evaluator. A run that is already
saved can be charted without evaluating again, which is how to chart a long run
afterwards::

    uv run python -m pop_can.evals.charts search \\
        --ground-truth pop_can/evals/data/ground_truth.jsonl --k 5 10 20 30 \\
        --rrf-k 10 20 60 --vector-weight 1 2
    uv run python -m pop_can.evals.charts decider \\
        --ground-truth pop_can/evals/data/evaluator_ground_truth.jsonl \\
        --sample-size 10 --seed 42
    uv run python -m pop_can.evals.charts plot \\
        --results pop_can/evals/results/search_20261020_122125.json
"""

import argparse
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.typing import RcKeyType

from pop_can.config import Settings
from pop_can.evals.evaluator import (
    DeciderSummary,
    EvaluationRun,
    SearchScore,
    add_commands,
    run_decider,
    run_search,
)

SERIES_COLORS = (
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#9a5fd1",
    "#d4a017",
    "#d6407a",
    "#2fa9c9",
    "#7a8a2b",
    "#8c564b",
    "#52514e",
)

CHART_STYLE: dict[RcKeyType, object] = {
    "figure.dpi": 150,
    "figure.facecolor": "#fcfcfb",
    "axes.facecolor": "#fcfcfb",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "text.color": "#0b0b0b",
    "axes.labelcolor": "#52514e",
    "axes.edgecolor": "#c3c2b7",
    "xtick.color": "#898781",
    "ytick.color": "#898781",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlelocation": "left",
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e1e0d9",
    "grid.linewidth": 1,
    "lines.linewidth": 2,
    "lines.markersize": 6,
    "lines.markeredgecolor": "#fcfcfb",
    "lines.markeredgewidth": 1.5,
}


def axis_limit(highest: float) -> float:
    """Pick the top of a score axis so the lines fill the panel.

    The axis starts at 0, so bar and line heights stay honest, and stops just
    above the highest score, rounded up to a tenth, so that differences of a few
    points are visible.

    Args:
        highest: The highest score that will be drawn, from 0 to 1.

    Returns:
        The top of the axis: at least 0.1 and at most 1.
    """
    return min(1.0, max(0.1, math.ceil(highest * 11) / 10))


def plot_search(scores: Sequence[SearchScore]) -> Figure:
    """Chart Hit Rate@K and MRR@K of every search for every kind of query.

    One column per kind of query, with the merged pool of the queries last, and
    one row per metric, with a line for each search. A search keeps its color in
    every panel.

    Args:
        scores: The scores that ``evaluate_search`` returned.

    Returns:
        The figure.
    """
    queries = list(dict.fromkeys(score.query for score in scores))
    methods = list(dict.fromkeys(score.method for score in scores))
    k_values = sorted({score.k for score in scores})
    metrics: dict[str, Callable[[SearchScore], float]] = {
        "Hit rate@K": lambda score: score.hit_rate,
        "MRR@K": lambda score: score.mrr,
    }
    with rc_context(CHART_STYLE):
        figure = Figure(
            figsize=(4 * len(queries), 3.5 * len(metrics)), layout="constrained"
        )
        axes = figure.subplots(
            len(metrics), len(queries), sharex=True, sharey="row", squeeze=False
        )
        for row, (label, value) in enumerate(metrics.items()):
            upper = axis_limit(max(value(score) for score in scores))
            for column, query in enumerate(queries):
                ax = axes[row, column]
                for index, method in enumerate(methods):
                    line = sorted(
                        (s for s in scores if s.query == query and s.method == method),
                        key=lambda score: score.k,
                    )
                    ax.plot(
                        [score.k for score in line],
                        [value(score) for score in line],
                        marker="o",
                        color=SERIES_COLORS[index],
                        label=method,
                        clip_on=False,
                    )
                ax.set_ylim(0, upper)
                ax.set_xticks(k_values)
                if row == 0:
                    ax.set_title(query.replace("_", " "))
                if column == 0:
                    ax.set_ylabel(label)
                if row == len(metrics) - 1:
                    ax.set_xlabel("K")
        figure.suptitle("Search: finding the right song", x=0, ha="left")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        figure.legend(
            handles,
            labels,
            loc="outside lower center",
            ncol=min(len(labels), len(queries)),
            frameon=False,
        )
    return figure


def plot_decider(summary: DeciderSummary) -> Figure:
    """Chart how the decider's verdicts compare with the labels.

    Three bar charts: the match rate for each kind of request, precision,
    recall and F1 of the matches, and the accuracy for each dimension. A score
    that could not be computed is left out.

    Args:
        summary: The summary that ``evaluate_decider`` returned.

    Returns:
        The figure.
    """
    panels: dict[str, Mapping[str, float | None]] = {
        "Match rate by request": summary.match_rate,
        "Match against include": {
            "precision": summary.precision,
            "recall": summary.recall,
            "F1": summary.f1,
        },
        f"Accuracy per dimension (score ≥ {summary.dimension_limit})": (
            summary.dimension_accuracy
        ),
    }
    with rc_context(CHART_STYLE):
        figure = Figure(figsize=(4 * len(panels), 3.8), layout="constrained")
        axes = figure.subplots(1, len(panels), sharey=True, squeeze=False)[0]
        for ax, (title, values) in zip(axes, panels.items(), strict=True):
            shown = {
                name.replace("_", " "): value
                for name, value in values.items()
                if value is not None
            }
            bars = ax.bar(
                list(shown), list(shown.values()), width=0.4, color=SERIES_COLORS[0]
            )
            ax.bar_label(bars, fmt="%.2f", padding=3)
            ax.set_title(title)
            ax.set_ylim(0, 1.1)
            ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
            ax.grid(axis="x", visible=False)
        figure.suptitle(
            f"Decider: {summary.judged}/{summary.judged + summary.failures} pairs judged",
            x=0,
            ha="left",
        )
    return figure


def plot_run(run: EvaluationRun) -> Figure:
    """Chart a saved run, whichever evaluation it came from.

    Args:
        run: The run, as read from its results file.

    Returns:
        The figure.
    """
    if isinstance(run.results, DeciderSummary):
        return plot_decider(run.results)
    return plot_search(run.results)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the command line.

    Args:
        argv: Arguments without the program name; ``None`` reads ``sys.argv``.

    Returns:
        The parsed arguments, with the chosen command in ``command``.
    """
    parser = argparse.ArgumentParser(
        description="Chart an evaluation, or a run that is already saved."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    add_commands(commands)
    plot = commands.add_parser("plot", help="chart a saved results file")
    plot.add_argument("--results", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Chart a saved run, or run an evaluation and chart it.

    The chart is saved beside the run's results file, under the same name.

    Args:
        argv: Arguments without the program name; ``None`` reads ``sys.argv``.
    """
    args = parse_args(argv)
    settings = Settings()
    if args.command == "plot":
        results_file = args.results
        run = EvaluationRun.model_validate_json(
            results_file.read_text(encoding="utf-8")
        )
        figure = plot_run(run)
    elif args.command == "search":
        scores, results_file = run_search(
            settings, args.ground_truth, args.k, args.rrf_k, args.vector_weight
        )
        figure = plot_search(scores)
    else:
        summary, results_file = run_decider(
            settings, args.ground_truth, args.sample_size, args.seed
        )
        figure = plot_decider(summary)
    chart_file = results_file.with_suffix(".png")
    figure.savefig(chart_file)
    print(f"Saved {chart_file}")


if __name__ == "__main__":
    main()
