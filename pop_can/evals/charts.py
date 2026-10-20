"""Draw the scores of ``pop_can.evals.evaluator`` as charts.

``plot_search`` turns the scores of ``evaluate_search`` into a grid of line
charts, and ``plot_decider`` turns the summary of ``evaluate_decider`` into
bar charts. The command line takes the arguments of the evaluator, runs the
evaluation and saves the chart as a PNG beside the run's results file, under the
same name. It needs the same services as the evaluator::

    uv run python -m pop_can.evals.charts search \\
        --ground-truth pop_can/evals/data/ground_truth.jsonl --k 5 10 20 30
    uv run python -m pop_can.evals.charts decider \\
        --ground-truth pop_can/evals/data/evaluator_ground_truth.jsonl \\
        --sample-size 10 --seed 42
"""

from collections.abc import Callable, Mapping, Sequence

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.typing import RcKeyType

from pop_can.config import Settings
from pop_can.evals.evaluator import (
    DeciderSummary,
    SearchScore,
    parse_args,
    run_decider,
    run_search,
)

SERIES_COLORS = ("#2a78d6", "#eb6834", "#1baf7a")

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


def plot_search(scores: Sequence[SearchScore]) -> Figure:
    """Chart Hit Rate@K and MRR@K of every search for every kind of query.

    One column per kind of query and one row per metric, with a line for each
    search. A search keeps its color in every panel.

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
            len(metrics), len(queries), sharex=True, sharey=True, squeeze=False
        )
        for row, (label, value) in enumerate(metrics.items()):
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
                ax.set_ylim(0, 1)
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
            handles, labels, loc="outside lower center", ncol=len(labels), frameon=False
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


def main(argv: Sequence[str] | None = None) -> None:
    """Run the chosen evaluation and save its chart beside its results file.

    Args:
        argv: Arguments without the program name; ``None`` reads ``sys.argv``.
    """
    args = parse_args(argv)
    settings = Settings()
    if args.command == "search":
        scores, results_file = run_search(settings, args.ground_truth, args.k)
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
