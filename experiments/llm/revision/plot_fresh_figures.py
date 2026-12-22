"""Render manuscript Figures 2--3 from frozen fresh random-split outputs.

Inputs are the two-seed candidate bundle and the Flash/ULTRA result
paths used by summarize_fresh_matrix. No inference is performed.
Shuffles and candidate seeds are averaged within qid; plots use the
intersection across all conditions. Degree profiles pool relations,
retain zero degrees, and are descriptive 50-query running means, not
estimates of a biological threshold.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import rankdata, spearmanr

from experiments.llm.revision.figure_style import (
    CHANCE_LINE,
    GREY_DARK,
    GREY_MARK,
    LINE_WIDTH,
    REGIME_DISPLAY,
    STYLE,
    TEXT,
    TYPE_PT,
    WIDTH_IN,
    configure_style,
    line_kwargs,
    panel_header,
    signed,
    vertical_ylabel,
)
from experiments.llm.revision.figure_style import (
    save_figure as save_audited,
)
from experiments.llm.revision.summarize_fresh_matrix import (
    CONDITIONS,
    EXPECTED_CANDIDATES,
    EXPECTED_QUERIES,
    REGIMES,
    SEEDS,
    bootstrap_mean,
    load_flash,
    load_jsonl,
    load_ultra,
    sha256,
    write_csv,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import NDArray

HIGH_DEGREE_THRESHOLD = 1000
RELATION_DISPLAY = {
    "Target_Disease": "Target disease",
    "Biomarker_Disease": "Biomarker disease",
    "Suppression": "Suppression",
}
# Legends sit at the top of Figures 3, 4 and S; this much height is reserved.
LEGEND_BAND_IN = 0.5
PROFILE_HEIGHT_IN = 4.4
# Degree axes stop here; the annotation reports the sparse tail beyond it.
AXIS_MAX_DEGREE = 3000
SERIES = (*CONDITIONS, "ULTRA")
# Colours, dashes and labels live in figure_style.STYLE (figure_spec.md, sections
# 2-3). Internal regime keys stay "rand"/"mixed"; only displayed names change.
LABELS = tuple(STYLE[condition].label for condition in CONDITIONS)
COLORS = tuple(STYLE[series].edge for series in SERIES)  # box edges in the square
MARKER_COUNT = 6  # markers per running-mean curve, staggered between series
EFFECTS = {
    "name_no_context": np.array([-1, 0, 1, 0, 0]),
    "context_placeholder": np.array([-1, 1, 0, 0, 0]),
    "context_name": np.array([0, 0, -1, 1, 0]),
    "name_with_context": np.array([0, -1, 0, 1, 0]),
    "interaction": np.array([1, -1, -1, 1, 0]),
}


def load_gold_metadata(
    bundle: Path,
) -> tuple[dict[str, int], dict[str, str], list[Path]]:
    """Validate gold-tail degrees, relations and roster identity across
    draws."""
    reference: dict[str, tuple[int, str]] | None = None
    paths = []
    for seed in SEEDS:
        for regime in REGIMES:
            path = bundle / f"candidates_seed{seed}_{regime}.jsonl"
            paths.append(path)
            metadata: dict[str, tuple[int, str]] = {}
            for row in load_jsonl(path):
                candidates = row["candidates"]
                if not isinstance(candidates, list):
                    message = f"Invalid candidates in {path}"
                    raise TypeError(message)
                golds = [
                    item
                    for item in candidates
                    if isinstance(item, dict) and item["is_gold"]
                ]
                if len(golds) != 1:
                    message = f"Expected one gold in {path}: {row['qid']}"
                    raise ValueError(message)
                degree = int(str(golds[0]["train_degree"]))
                qid = str(row["qid"])
                relation = str(row["relation"])
                if degree < 0 or qid in metadata:
                    message = f"Negative degree or duplicate qid: {qid}"
                    raise ValueError(message)
                metadata[qid] = (degree, relation)
            if len(metadata) != EXPECTED_QUERIES or (
                reference is not None and metadata != reference
            ):
                message = f"Gold degree or roster mismatch in {path}"
                raise ValueError(message)
            reference = metadata
    if reference is None:
        message = "No candidate data loaded"
        raise ValueError(message)
    degrees = {qid: values[0] for qid, values in reference.items()}
    relations = {qid: values[1] for qid, values in reference.items()}
    return degrees, relations, paths


def rolling_profile(
    degrees: NDArray[np.float64],
    values: NDArray[np.float64],
    window: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return full-window means of log10(degree + 1) and reciprocal rank.

    Equal-degree boundary ties are included together, preventing qid ordering
    from determining membership. Windows contain at least ``window`` queries.
    """
    if not 1 <= window <= len(degrees) or values.shape[0] != len(degrees):
        message = "Window must fit the aligned degree and score arrays"
        raise ValueError(message)
    if (
        np.any(degrees < 0)
        or not np.isfinite(degrees).all()
        or not np.isfinite(values).all()
    ):
        message = "Degrees and scores must be finite; degrees must be nonnegative"
        raise ValueError(message)
    order = np.argsort(degrees, kind="stable")
    sorted_degree, sorted_values = degrees[order], values[order]
    windows = sorted(
        {
            (
                int(np.searchsorted(sorted_degree, sorted_degree[start], side="left")),
                int(
                    np.searchsorted(
                        sorted_degree, sorted_degree[start + window - 1], side="right"
                    )
                ),
            )
            for start in range(len(degrees) - window + 1)
        }
    )
    horizontal = np.array(
        [np.log10(sorted_degree[left:right] + 1).mean() for left, right in windows]
    )
    vertical = np.array(
        [sorted_values[left:right].mean(axis=0) for left, right in windows]
    )
    return horizontal, vertical


def save_figure(
    figure: Figure, output: Path, name: str, *, tight: bool = True
) -> None:
    """Export vector and 300-DPI raster copies after a layout audit.

    ``tight=False`` keeps the exact figure size (180 mm wide); ``tight=True`` crops
    to the content, which makes the width depend on the layout.
    """
    save_audited(figure, output / name, tight=tight)


def square_panel(
    axis: Axes,
    values: NDArray[np.float64],
    regime: str,
    seed: int,
    replicates: int,
) -> list[dict[str, object]]:
    """Draw a paired information-access square and return plotted effect
    values."""
    positions = ((0.12, 0.18), (0.12, 0.80), (0.88, 0.18), (0.88, 0.80))
    for index, (horizontal, vertical) in enumerate(positions):
        axis.text(
            horizontal,
            vertical,
            f"{LABELS[index]}\nMRR@20 {values[:, index].mean():.3f}",
            ha="center",
            va="center",
            color=GREY_DARK,
            fontsize=9,
            bbox={"facecolor": "white", "edgecolor": COLORS[index], "pad": 5},
        )
    rows = []
    for effect, weights in EFFECTS.items():
        differences = values @ weights
        low, high = bootstrap_mean(differences, seed=seed, replicates=replicates)
        rows.append(
            {
                "regime": regime,
                "effect": effect,
                "n_qids": len(values),
                "difference": float(differences.mean()),
                "ci_low": low,
                "ci_high": high,
            }
        )
    by_name = {str(row["effect"]): row for row in rows}
    edges = (
        ("name_no_context", (0.33, 0.18), (0.67, 0.18), (0.50, -0.02)),
        ("name_with_context", (0.33, 0.80), (0.67, 0.80), (0.50, 1.00)),
        ("context_placeholder", (0.12, 0.29), (0.12, 0.69), (0.12, 0.49)),
        ("context_name", (0.88, 0.29), (0.88, 0.69), (0.88, 0.49)),
    )
    for effect, start, end, label in edges:
        axis.annotate(
            "", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": GREY_MARK}
        )
        row = by_name[effect]
        axis.text(
            *label,
            f"{signed(row['difference'])}\n[{signed(row['ci_low'])}, {signed(row['ci_high'])}]",
            ha="center",
            va="center",
            fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 2},
        )
    interaction = by_name["interaction"]
    axis.text(
        0.50,
        0.49,
        f"Interaction\n{signed(interaction['difference'])}\n"
        f"[{signed(interaction['ci_low'])}, {signed(interaction['ci_high'])}]",
        ha="center",
        va="center",
        fontsize=8,
    )
    axis.set(
        xlim=(-0.15, 1.15),
        ylim=(-0.15, 1.17),
        title=f"{REGIME_DISPLAY[regime]} | n = {len(values)} queries",
    )
    axis.set_axis_off()
    return rows


def validate_summary(
    flash: dict[tuple[int, str, str, str], float],
    summary: Path,
) -> None:
    """Check condition-specific fresh means against the published table
    bundle."""
    with (summary / "cross_seed_summary.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            regime, condition = row["regime"], row["condition"]
            qids = {key[3] for key in flash if key[:3] == (SEEDS[0], regime, condition)}
            complete = [
                qid
                for qid in qids
                if all((seed, regime, condition, qid) in flash for seed in SEEDS)
            ]
            mean = np.mean(
                [
                    flash[(seed, regime, condition, qid)]
                    for qid in complete
                    for seed in SEEDS
                ]
            )
            if len(complete) != int(row["n_qids"]) or not np.isclose(
                mean, float(row["flash_mrr"]), atol=1e-12
            ):
                message = f"Figure input disagrees with table: {regime}/{condition}"
                raise ValueError(message)


def profile_panel(
    axis: Axes,
    degrees: NDArray[np.float64],
    values: NDArray[np.float64],
    relations: NDArray[np.str_],
    *,
    regime: str,
    window: int,
    max_degree: int,
    labels: tuple[str, ...],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Draw one degree profile and return correlations and plotted
    coordinates."""
    horizontal, vertical = rolling_profile(degrees, values, window)
    correlations: list[dict[str, object]] = []
    curves: list[dict[str, object]] = []
    step = max(1, len(horizontal) // MARKER_COUNT)
    for index, series in enumerate(SERIES):
        kwargs = line_kwargs(series)
        kwargs["label"] = labels[index]
        axis.plot(
            horizontal,
            vertical[:, index],
            markevery=(index * step // len(SERIES), step),
            **kwargs,
        )
        correlations.append(
            {
                "regime": regime,
                "series": series,
                "scope": "pooled",
                "relation": "all",
                "n_qids": len(values),
                "spearman_rho": float(spearmanr(degrees, values[:, index]).statistic),
            }
        )
        degree_ranks = rankdata(degrees)
        score_ranks = rankdata(values[:, index])
        for relation in sorted(set(relations)):
            mask = relations == relation
            correlations.append(
                {
                    "regime": regime,
                    "series": series,
                    "scope": "relation",
                    "relation": relation,
                    "n_qids": int(mask.sum()),
                    "spearman_rho": float(
                        spearmanr(degrees[mask], values[mask, index]).statistic
                    ),
                }
            )
            degree_ranks[mask] -= degree_ranks[mask].mean()
            score_ranks[mask] -= score_ranks[mask].mean()
        correlations.append(
            {
                "regime": regime,
                "series": series,
                "scope": "relation_adjusted",
                "relation": "all",
                "n_qids": len(values),
                "spearman_rho": float(np.corrcoef(degree_ranks, score_ranks)[0, 1]),
            }
        )
        for location, mean in zip(horizontal, vertical[:, index], strict=True):
            curves.append(
                {
                    "regime": regime,
                    "series": series,
                    "mean_log10_degree_plus_one": float(location),
                    "mean_rr": float(mean),
                }
            )
    chance = float(np.mean(1 / np.arange(1, EXPECTED_CANDIDATES + 1)))
    axis.axhline(chance, label="Chance", **CHANCE_LINE)
    axis.plot(
        np.log10(degrees + 1),
        np.full(len(values), 0.02),
        "|",
        color=GREY_MARK,
        alpha=0.3,
        markersize=4,
    )
    axis_max = min(max_degree, AXIS_MAX_DEGREE)
    axis.set(
        xlabel="Gold-tail training degree (count + 1; log scale)",
        ylim=(0, 1),
        xlim=(0, float(np.log10(axis_max + 1)) + 0.1),
    )
    panel_header(
        axis,
        "AB"[REGIMES.index(regime)],
        f"{REGIME_DISPLAY[regime]} candidates, n = {len(values)}",
    )
    ticks = np.arange(0, int(np.ceil(np.log10(axis_max + 1))))
    axis.set_xticks(ticks, [f"{10 ** int(tick):,}" for tick in ticks])
    axis.grid(axis="y")
    high_degree_count = int((degrees > HIGH_DEGREE_THRESHOLD).sum())
    axis.text(
        0.98,
        0.04,
        f"Max degree: {max_degree:,} (axis cut at {AXIS_MAX_DEGREE:,})\n"
        f"{high_degree_count} queries > 1,000",
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=TYPE_PT["value"],
        color=TEXT,
    )
    return correlations, curves


def relation_profile_figure(
    score_rows: list[dict[str, object]],
    *,
    window: int,
    labels: tuple[str, ...],
) -> Figure:
    """Create degree profiles split jointly by relation and candidate
    regime."""
    relations = ("Target_Disease", "Biomarker_Disease", "Suppression")
    figure, axes = plt.subplots(
        len(relations),
        len(REGIMES),
        figsize=(WIDTH_IN, 8.4),
        sharex=True,
        sharey=True,
    )
    max_degree = min(
        max(int(row["gold_train_degree"]) for row in score_rows), AXIS_MAX_DEGREE
    )
    for row_index, relation in enumerate(relations):
        for column_index, regime in enumerate(REGIMES):
            axis = axes[row_index, column_index]
            selected = [
                row
                for row in score_rows
                if row["relation"] == relation and row["regime"] == regime
            ]
            degrees = np.array(
                [int(row["gold_train_degree"]) for row in selected],
                dtype=float,
            )
            values = np.array(
                [[float(row[series]) for series in SERIES] for row in selected]
            )
            horizontal, vertical = rolling_profile(degrees, values, window)
            step = max(1, len(horizontal) // 4)
            for series_index, (series, label) in enumerate(
                zip(SERIES, labels, strict=True)
            ):
                kwargs = line_kwargs(series, linewidth=LINE_WIDTH)
                kwargs["label"] = label
                axis.plot(
                    horizontal,
                    vertical[:, series_index],
                    markevery=(series_index * step // len(SERIES), step),
                    **kwargs,
                )
            chance = float(np.mean(1 / np.arange(1, EXPECTED_CANDIDATES + 1)))
            axis.axhline(chance, label="Chance", **CHANCE_LINE)
            axis.plot(
                np.log10(degrees + 1),
                np.full(len(degrees), 0.02),
                "|",
                color=GREY_MARK,
                alpha=0.3,
                markersize=4,
            )
            axis.set(
                ylim=(0, 1),
                xlim=(0, float(np.log10(max_degree + 1)) + 0.1),
            )
            panel_header(
                axis,
                "ABCDEF"[row_index * len(REGIMES) + column_index],
                f"{RELATION_DISPLAY[relation]}, {REGIME_DISPLAY[regime]} "
                f"candidates, n = {len(selected)}",
            )
            axis.grid(axis="y")
            if row_index == len(relations) - 1:
                axis.set_xlabel("Gold-tail training degree (count + 1; log scale)")
            if column_index == 0:
                vertical_ylabel(axis, "Running mean MRR@20")
    ticks = np.arange(0, int(np.ceil(np.log10(max_degree + 1))))
    for axis in axes.flat:
        axis.set_xticks(ticks, [f"{10 ** int(tick):,}" for tick in ticks])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    figure.tight_layout(rect=(0, 0, 1, 1 - LEGEND_BAND_IN / 8.4))
    return figure


def parse_args() -> argparse.Namespace:
    """Parse the frozen input paths and deterministic plotting settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--window",
        type=int,
        default=50,
        help="Running-window size for the pooled degree profile (figure 3).",
    )
    parser.add_argument(
        "--relation-window",
        type=int,
        default=None,
        help=(
            "Running-window size for the per-relation panels. Defaults to "
            "--window. Each per-relation panel holds only about 100 queries, so "
            "a window sized for the pooled 300-query curve smooths away most of "
            "their range."
        ),
    )
    parser.add_argument("--bootstrap-seed", type=int, default=2301)
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    parser.add_argument("--primary-ultra-tag", default="ultra4g")
    parser.add_argument("--primary-ultra-run-template")
    parser.add_argument(
        "--flash-run-template",
        default="fresh_flash_seed{seed}_{regime}_slurm_20260915_01",
    )
    return parser.parse_args()


def main() -> None:
    """Generate immutable figures, plotted data and provenance without
    inference."""
    args = parse_args()
    relation_window = (
        args.relation_window if args.relation_window is not None else args.window
    )
    if args.output_dir.exists():
        message = f"Refusing existing output directory: {args.output_dir}"
        raise FileExistsError(message)
    if args.bootstrap_reps < 1:
        message = "Bootstrap replicates must be positive"
        raise ValueError(message)
    degrees, relations, candidate_paths = load_gold_metadata(args.bundle)
    flash, invalid, flash_paths = load_flash(
        args.revision_root,
        run_template=args.flash_run_template,
    )
    run_templates = (
        {args.primary_ultra_tag: args.primary_ultra_run_template}
        if args.primary_ultra_run_template
        else None
    )
    ultra, _, ultra_paths = load_ultra(
        args.revision_root,
        tags=(args.primary_ultra_tag,),
        run_templates=run_templates,
    )
    series_labels = (
        *LABELS,
        args.primary_ultra_tag.replace("ultra", "ULTRA-").replace("g", "g"),
    )
    validate_summary(flash, args.summary)
    configure_style()
    args.output_dir.mkdir(parents=True)
    square, square_axes = plt.subplots(
        1, 2, figsize=(WIDTH_IN, 3.6), layout="constrained"
    )
    profile, profile_axes = plt.subplots(
        1, 2, figsize=(WIDTH_IN, PROFILE_HEIGHT_IN), sharey=True
    )
    score_rows: list[dict[str, object]] = []
    effect_rows: list[dict[str, object]] = []
    correlation_rows: list[dict[str, object]] = []
    curve_rows: list[dict[str, object]] = []
    for panel, regime in enumerate(REGIMES):
        qids = sorted(
            qid
            for qid in degrees
            if all(
                (seed, regime, condition, qid) in flash
                for seed in SEEDS
                for condition in CONDITIONS
            )
        )
        values = np.array(
            [
                [
                    np.mean([flash[(seed, regime, condition, qid)] for seed in SEEDS])
                    for condition in CONDITIONS
                ]
                + [
                    np.mean(
                        [
                            ultra[(args.primary_ultra_tag, seed, regime, qid)]
                            for seed in SEEDS
                        ]
                    )
                ]
                for qid in qids
            ]
        )
        if not np.isfinite(values).all() or np.any(
            (values < 1 / EXPECTED_CANDIDATES) | (values > 1)
        ):
            message = f"Invalid reciprocal ranks for {regime}"
            raise ValueError(message)
        degree_values = np.array([degrees[qid] for qid in qids], dtype=float)
        relation_values = np.array([relations[qid] for qid in qids])
        effect_rows.extend(
            square_panel(
                square_axes[panel],
                values,
                regime,
                args.bootstrap_seed,
                args.bootstrap_reps,
            )
        )
        correlations, curves = profile_panel(
            profile_axes[panel],
            degree_values,
            values,
            relation_values,
            regime=regime,
            window=args.window,
            max_degree=max(degrees.values()),
            labels=series_labels,
        )
        correlation_rows.extend(correlations)
        curve_rows.extend(curves)
        for qid, scores in zip(qids, values, strict=True):
            score_rows.append(
                {
                    "regime": regime,
                    "qid": qid,
                    "relation": relations[qid],
                    "gold_train_degree": degrees[qid],
                    **{
                        series: float(value)
                        for series, value in zip(SERIES, scores, strict=True)
                    },
                }
            )
    vertical_ylabel(profile_axes[0], "Running mean MRR@20")
    handles, legend_labels = profile_axes[0].get_legend_handles_labels()
    profile.legend(
        handles,
        legend_labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 1.0),
    )
    profile.tight_layout(rect=(0, 0, 1, 1 - LEGEND_BAND_IN / PROFILE_HEIGHT_IN))
    save_figure(square, args.output_dir, "figure2_effects_square_rr")
    save_figure(
        profile, args.output_dir, "figure3_running_avg_tail_degree", tight=False
    )
    save_figure(
        relation_profile_figure(
            score_rows, window=relation_window, labels=series_labels
        ),
        args.output_dir,
        "figure3_alternate_by_relation",
        tight=False,
    )
    for name, rows in (
        ("query_scores", score_rows),
        ("square_effects", effect_rows),
        ("degree_correlations", correlation_rows),
        ("running_profiles", curve_rows),
    ):
        write_csv(args.output_dir / f"{name}.csv", rows)
    inputs = [
        *candidate_paths,
        *flash_paths.values(),
        *(
            path
            for (tag, _, _), path in ultra_paths.items()
            if tag == args.primary_ultra_tag
        ),
        args.summary / "cross_seed_summary.csv",
        args.bundle / "manifest.json",
    ]
    provenance = {
        "status": "complete",
        "model": "configured_llm_model",
        "graph_model": args.primary_ultra_tag,
        "candidate_seeds": SEEDS,
        "cohort": "all-four-condition intersection across both seeds",
        "counts": {
            regime: sum(row["regime"] == regime for row in score_rows)
            for regime in REGIMES
        },
        "invalid_flash_rows": {str(key): value for key, value in invalid.items()},
        "window": args.window,
        "relation_window": relation_window,
        "degree_ties": "expand window boundaries to include all equal degrees",
        "uncertainty": "square: paired qid percentile bootstrap; rolling profiles: descriptive, no confidence bands",
        "bootstrap_seed": args.bootstrap_seed,
        "bootstrap_reps": args.bootstrap_reps,
        "versions": {"numpy": np.__version__, "matplotlib": mpl.__version__},
        "inputs": {str(path): sha256(path) for path in inputs},
        "scripts": {
            str(path): sha256(path)
            for path in (
                Path(__file__),
                Path(__file__).with_name("summarize_fresh_matrix.py"),
            )
        },
        "outputs": {
            path.name: sha256(path) for path in sorted(args.output_dir.iterdir())
        },
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps({"output_dir": str(args.output_dir), "counts": provenance["counts"]})
    )


if __name__ == "__main__":
    main()
