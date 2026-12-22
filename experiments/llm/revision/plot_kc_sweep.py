"""Summarize and plot the shared-context candidate-budget sweep.

The script reads completed Gemini 3.8 Flash and ULTRA-3g outputs for the
original 300-query roster. Both model families must have consumed
prefixes of one frozen random ordering of training-only context edges.
Scores are averaged across shuffles and candidate seeds within qid
before qid-level bootstrap.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

from experiments.llm.revision.figure_style import (
    CHANCE_LINE,
    GREY_LIGHT,
    NAVY,
    ORANGE,
    REGIME_DISPLAY,
    STYLE,
    SUBSCRIPT_MIN_PT,
    TEXT,
    TYPE_PT,
    ULTRA,
    WIDTH_IN,
    ForestRow,
    configure_style,
    draw_forest,
    inches_rect,
    label_with_subscript,
    line_kwargs,
    panel_header,
    signed,
    vertical_ylabel,
)
from experiments.llm.revision.figure_style import (
    save_figure as save_audited,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

FLASH_KCS = (5, 20, 100)
ULTRA_KCS = (
    1,
    2,
    3,
    5,
    10,
    20,
    30,
    50,
    75,
    100,
    200,
    300,
    500,
    750,
    1000,
    2000,
    3000,
    5000,
    7500,
    10000,
)
SEEDS = (42, 43)
REGIMES = ("rand", "mixed")
CONDITIONS = ("PH_1HOPCTX", "NAME_1HOPCTX")
EXPECTED_QIDS = 300
EXPECTED_SHUFFLES = 3
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 2301
EXPECTED_CANDIDATES = 20
# Colours, markers and labels come from figure_style (figure_spec.md, sections
# 1-3). Internal regime keys stay "rand"/"mixed"; only displayed names change.
PRIMARY_KC = 5  # the compact common setting used in the main experiment
SWEEP_SERIES = (
    ("ULTRA-3g", "PH_1HOPCTX", "ULTRA"),
    ("Gemini 3.8 Flash", "PH_1HOPCTX", "PH_1HOPCTX"),
    ("Gemini 3.8 Flash", "NAME_1HOPCTX", "NAME_1HOPCTX"),
)
CONTRASTS_RELATIVE = Path(
    "phase2_contrasts_20260927_01_final_with_neutral/phase2_contrasts.json"
)
# Panel C rows: label, key in the contrasts file, edge, face (None = filled), marker.
# Every row is a paired difference whose positive direction means a higher MRR
# than ULTRA-3g with bounded evidence.
FOREST_ROWS = (
    (
        "ULTRA-3g, full training graph",
        "ULTRA-3g full graph - ULTRA-3g (bounded)",
        ULTRA,
        None,
        "D",
    ),
    (
        "Flash, masked, neighbours masked",
        "Flash PHALL - ULTRA-3g (bounded)",
        ORANGE,
        "white",
        "o",
    ),
    (
        "Flash, masked, context",
        "Flash PH_1HOPCTX - ULTRA-3g (bounded) [Table 2 check]",
        ORANGE,
        None,
        "o",
    ),
)
FOREST_XLIM = (-0.12, 0.12)
# Line plots need not start at zero. The data and their bands span 0.17-0.62.
SWEEP_YLIM = (0.10, 0.65)
FIG_HEIGHT_IN = 4.52  # about 115 mm
# The A/B panels were 1.55 in tall, which left the legend about 0.3 mm above the
# panel titles; 1.44 in opens that to about 3 mm at the same figure height.
AB_BOTTOM_IN, AB_HEIGHT_IN = 2.55, 1.44
LEGEND_ORDER = ("Names, context", "Masked, context", "ULTRA-3g", "Chance")


def load_jsonl(path: Path) -> list[dict[str, object]]:
    """Load non-empty JSONL records."""
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def sha256(path: Path) -> str:
    """Return a file SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bootstrap_mean(values: np.ndarray, *, seed: int) -> tuple[float, float]:
    """Return a percentile interval for a qid-level mean."""
    if values.ndim != 1 or values.size == 0:
        message = "Expected non-empty one-dimensional qid scores"
        raise ValueError(message)
    rng = np.random.default_rng(seed)
    means = rng.choice(
        values,
        size=(BOOTSTRAP_REPLICATES, values.size),
        replace=True,
    ).mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def collect_flash_file(
    path: Path,
    *,
    kc: int,
    seed: int,
    regime: str,
    grouped: dict[tuple[int, int, str, str, str], list[float]],
) -> None:
    """Collect valid context-condition scores from one Flash output file."""
    for row in load_jsonl(path):
        if "error" in row or "rr" not in row:
            continue
        condition = str(row["condition"])
        if condition in CONDITIONS:
            grouped[(kc, seed, regime, condition, str(row["qid"]))].append(
                float(row["rr"])
            )


def load_flash(root: Path) -> tuple[list[dict[str, object]], list[Path]]:
    """Load Flash outputs and average three shuffles then two seeds by qid."""
    grouped: dict[tuple[int, int, str, str, str], list[float]] = defaultdict(list)
    paths: list[Path] = []
    for kc in FLASH_KCS:
        for seed in SEEDS:
            for regime in REGIMES:
                path = (
                    root
                    / f"fresh_flash_randomprefix_kc{kc}_seed{seed}_{regime}_slurm_20260916_01_merged"
                    / "llm_trackb_results.jsonl"
                )
                paths.append(path)
                collect_flash_file(
                    path,
                    kc=kc,
                    seed=seed,
                    regime=regime,
                    grouped=grouped,
                )
    seed_scores: dict[tuple[int, str, str, str], list[float]] = defaultdict(list)
    for (kc, _seed, regime, condition, qid), values in grouped.items():
        if len(values) == EXPECTED_SHUFFLES:
            seed_scores[(kc, regime, condition, qid)].append(float(np.mean(values)))
    rows: list[dict[str, object]] = []
    for (kc, regime, condition, qid), values in seed_scores.items():
        if len(values) == len(SEEDS):
            rows.append(
                {
                    "model": "Gemini 3.8 Flash",
                    "condition": condition,
                    "regime": regime,
                    "kc": kc,
                    "qid": qid,
                    "rr": float(np.mean(values)),
                }
            )
    return rows, paths


def load_ultra(root: Path) -> tuple[list[dict[str, object]], list[Path]]:
    """Load ULTRA outputs and average two candidate seeds by qid."""
    grouped: dict[tuple[int, str, str], list[float]] = defaultdict(list)
    paths: list[Path] = []
    for kc in ULTRA_KCS:
        for seed in SEEDS:
            for regime in REGIMES:
                path = (
                    root
                    / f"fresh_ultra3g_randomprefix_kc{kc}_seed{seed}_{regime}_slurm_20260916_01"
                    / "results.jsonl"
                )
                paths.append(path)
                valid = [
                    row
                    for row in load_jsonl(path)
                    if not row.get("skipped", False) and "rr" in row
                ]
                if len(valid) != EXPECTED_QIDS:
                    message = f"Expected {EXPECTED_QIDS} ULTRA rows in {path}; got {len(valid)}"
                    raise ValueError(message)
                for row in valid:
                    grouped[(kc, regime, str(row["qid"]))].append(float(row["rr"]))
    rows: list[dict[str, object]] = []
    for (kc, regime, qid), values in grouped.items():
        if len(values) != len(SEEDS):
            message = f"Incomplete ULTRA seeds: Kc={kc}, {regime}, {qid}"
            raise ValueError(message)
        rows.append(
            {
                "model": "ULTRA-3g",
                "condition": "PH_1HOPCTX",
                "regime": regime,
                "kc": kc,
                "qid": qid,
                "rr": float(np.mean(values)),
            }
        )
    return rows, paths


def paired_complete_cases(
    rows: list[dict[str, object]],
) -> tuple[list[dict[str, object]], dict[str, list[str]]]:
    """Keep one fixed complete qid cohort within each candidate regime."""
    expected_series = {
        *(
            ("Gemini 3.8 Flash", condition, kc)
            for condition in CONDITIONS
            for kc in FLASH_KCS
        ),
        *(("ULTRA-3g", "PH_1HOPCTX", kc) for kc in ULTRA_KCS),
    }
    included: dict[str, set[str]] = {}
    excluded: dict[str, list[str]] = {}
    for regime in REGIMES:
        observed: dict[str, set[tuple[str, str, int]]] = defaultdict(set)
        for row in rows:
            if row["regime"] == regime:
                observed[str(row["qid"])].add(
                    (str(row["model"]), str(row["condition"]), int(row["kc"]))
                )
        included[regime] = {
            qid for qid, series in observed.items() if series == expected_series
        }
        excluded[regime] = sorted(set(observed) - included[regime])
        if not included[regime]:
            message = f"No complete qids for {regime}"
            raise ValueError(message)
    filtered = [row for row in rows if str(row["qid"]) in included[str(row["regime"])]]
    return filtered, excluded


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Summarize qid scores with paired-roster bootstrap intervals."""
    grouped: dict[tuple[str, str, str, int], list[float]] = defaultdict(list)
    grouped_qids: dict[tuple[str, str, str, int], set[str]] = defaultdict(set)
    cohort_qids = {
        regime: {str(row["qid"]) for row in rows if row["regime"] == regime}
        for regime in REGIMES
    }
    for row in rows:
        key = (
            str(row["model"]),
            str(row["condition"]),
            str(row["regime"]),
            int(row["kc"]),
        )
        grouped[key].append(float(row["rr"]))
        grouped_qids[key].add(str(row["qid"]))
    output: list[dict[str, object]] = []
    for index, (key, values) in enumerate(sorted(grouped.items())):
        scores = np.asarray(values, dtype=float)
        if grouped_qids[key] != cohort_qids[key[2]]:
            message = f"Inconsistent qid cohort for {key}"
            raise ValueError(message)
        lower, upper = bootstrap_mean(scores, seed=BOOTSTRAP_SEED + index)
        model, condition, regime, kc = key
        output.append(
            {
                "model": model,
                "condition": condition,
                "regime": regime,
                "kc": kc,
                "n_qids": scores.size,
                "mrr": float(scores.mean()),
                "ci_low": lower,
                "ci_high": upper,
            }
        )
    return output


def flash_budget_contrasts(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """Return paired Flash budget differences relative to ``Kc=5``."""
    indexed = {
        (
            str(row["regime"]),
            str(row["condition"]),
            int(row["kc"]),
            str(row["qid"]),
        ): float(row["rr"])
        for row in rows
        if row["model"] == "Gemini 3.8 Flash"
    }
    output: list[dict[str, object]] = []
    for index, (regime, condition, comparison_kc) in enumerate(
        (regime, condition, kc)
        for regime in REGIMES
        for condition in CONDITIONS
        for kc in FLASH_KCS
        if kc != FLASH_KCS[0]
    ):
        qids = sorted(
            str(row["qid"])
            for row in rows
            if row["model"] == "Gemini 3.8 Flash"
            and row["regime"] == regime
            and row["condition"] == condition
            and row["kc"] == FLASH_KCS[0]
        )
        differences = np.asarray(
            [
                indexed[(regime, condition, comparison_kc, qid)]
                - indexed[(regime, condition, FLASH_KCS[0], qid)]
                for qid in qids
            ]
        )
        lower, upper = bootstrap_mean(differences, seed=BOOTSTRAP_SEED + index)
        output.append(
            {
                "model": "Gemini 3.8 Flash",
                "condition": condition,
                "regime": regime,
                "reference_kc": FLASH_KCS[0],
                "comparison_kc": comparison_kc,
                "n_qids": differences.size,
                "delta_mrr": float(differences.mean()),
                "ci_low": lower,
                "ci_high": upper,
            }
        )
    return output


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write a non-empty list of dictionaries as CSV."""
    if not rows:
        message = f"Refusing empty output: {path}"
        raise ValueError(message)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_forest_contrasts(
    path: Path,
) -> dict[str, dict[str, tuple[float, float, float]]]:
    """Read unrounded paired contrasts (estimate, low, high) from the phase-2 file."""
    decomposition = json.loads(path.read_text(encoding="utf-8"))["decomposition"]
    contrasts: dict[str, dict[str, tuple[float, float, float]]] = {}
    for regime in REGIMES:
        contrasts[regime] = {}
        for _, key, *_rest in FOREST_ROWS:
            entry = decomposition[regime][key]
            if entry["n"] != EXPECTED_QIDS:
                message = f"{regime}/{key}: n={entry['n']}, expected {EXPECTED_QIDS}"
                raise ValueError(message)
            contrasts[regime][key] = (
                float(entry["est"]),
                float(entry["ci"][0]),
                float(entry["ci"][1]),
            )
    return contrasts


def plot_panel(
    ax: Axes, rows: list[dict[str, object]], regime: str, letter: str
) -> None:
    """Plot one candidate-regime panel of MRR against context size."""
    for model, condition, style_key in SWEEP_SERIES:
        selected = sorted(
            (
                row
                for row in rows
                if row["model"] == model
                and row["condition"] == condition
                and row["regime"] == regime
            ),
            key=lambda row: int(row["kc"]),
        )
        x = np.asarray([int(row["kc"]) for row in selected])
        y = np.asarray([float(row["mrr"]) for row in selected])
        lower = np.asarray([float(row["ci_low"]) for row in selected])
        upper = np.asarray([float(row["ci_high"]) for row in selected])
        # One marker per sampled K_c, so the ULTRA sampling grid stays visible.
        ax.plot(x, y, **line_kwargs(style_key))
        ax.fill_between(
            x, lower, upper, color=STYLE[style_key].line, alpha=0.12, linewidth=0
        )
    chance = float(np.mean(1 / np.arange(1, EXPECTED_CANDIDATES + 1)))
    ax.axhline(chance, label="Chance", **CHANCE_LINE)
    ax.axvline(PRIMARY_KC, color=GREY_LIGHT, linewidth=0.8, zorder=0)
    ax.text(
        PRIMARY_KC * 1.15,
        SWEEP_YLIM[0] + 0.008,
        "primary setting",
        ha="left",
        va="bottom",
        fontsize=TYPE_PT["value"],
        color=TEXT,
    )
    ax.set_xscale("log")
    ax.set_xlim(0.7, 14000)
    ax.set_ylim(*SWEEP_YLIM)
    ax.set_xticks([1, 10, 100, 1000, 10000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks(np.arange(0.1, 0.651, 0.1))
    ax.grid(axis="y")
    panel_header(ax, letter, f"{REGIME_DISPLAY[regime]} candidates")


def draw_forest_panel(figure: Figure, contrasts: dict) -> None:
    """Draw panel C: paired differences from ULTRA-3g (bounded evidence)."""
    left, width, gap = 2.55, 1.95, 0.42
    bottom, height = 0.62, 0.95
    ys = (2.0, 1.0, 0.0)
    # Taller than the plots so the panel title sits above the RAND / HARD headers.
    header = figure.add_axes(
        inches_rect(figure, 0.62, bottom, left + 2 * width + gap - 0.62, height + 0.25)
    )
    header.axis("off")
    panel_header(header, "C", "Difference from ULTRA-3g (bounded evidence)")
    for column, regime in enumerate(REGIMES):
        ax = figure.add_axes(
            inches_rect(
                figure, left + column * (width + gap), bottom, width, height
            )
        )
        rows = []
        for y, (_, key, edge, face, marker) in zip(ys, FOREST_ROWS, strict=True):
            est, low, high = contrasts[regime][key]
            rows.append(
                ForestRow(y, est, low, high, edge=edge, face=face, marker=marker)
            )
        draw_forest(ax, rows, xlim=FOREST_XLIM)
        ax.set_ylim(-0.6, 2.75)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ticks = [-0.1, -0.05, 0.0, 0.05, 0.1]
        ax.set_xticks(ticks)
        ax.set_xticklabels(
            ["0" if tick == 0 else signed(tick, 2).lstrip("+") for tick in ticks]
        )
        ax.grid(axis="x")
        ax.text(
            0.5,
            1.03,
            REGIME_DISPLAY[regime],
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=TYPE_PT["axis_label"],
            fontweight="bold",
            color=NAVY,
        )
        if column == 0:
            for y, (label, *_rest) in zip(ys, FOREST_ROWS, strict=True):
                ax.annotate(
                    label,
                    xy=(0, y),
                    xycoords=("axes fraction", "data"),
                    xytext=(-8, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    fontsize=TYPE_PT["value"],
                    color=TEXT,
                )
    centre = (left + left + 2 * width + gap) / 2
    fig_w, fig_h = figure.get_size_inches()
    figure.text(
        centre / fig_w,
        0.14 / fig_h,
        "Difference in MRR@20 (95% CI); positive: higher than ULTRA-3g (bounded)",
        ha="center",
        va="bottom",
        fontsize=TYPE_PT["axis_label"],
        color=TEXT,
    )


def render(
    summary: list[dict[str, object]], contrasts: dict, output_dir: Path
) -> None:
    """Render the sweep (panels A, B) and the ULTRA comparison (panel C)."""
    configure_style()
    fig_h = FIG_HEIGHT_IN
    figure = plt.figure(figsize=(WIDTH_IN, fig_h))
    axes: list[Axes] = []
    for index, regime in enumerate(REGIMES):
        ax = figure.add_axes(
            inches_rect(
                figure, 0.78 + index * 3.25, AB_BOTTOM_IN, 2.95, AB_HEIGHT_IN
            ),
            sharey=axes[0] if axes else None,
        )
        plot_panel(ax, summary, regime, "AB"[index])
        axes.append(ax)
    vertical_ylabel(axes[0], "MRR@20")
    axes[1].tick_params(labelleft=False)
    # mathtext draws a subscript at 70% of the text size; at 8 pt that is 5.6 pt.
    # Set K_c in its own piece at 10 pt so the subscript is 7 pt (spec: >= 6.5).
    label_with_subscript(
        figure,
        (0.78 + 6.98) / 2 / WIDTH_IN,
        (AB_BOTTOM_IN - 0.42) / fig_h,
        [
            ("Context size, ", TYPE_PT["axis_label"]),
            (r"$K_{\mathrm{c}}$", SUBSCRIPT_MIN_PT / 0.7 + 0.5),
            (" (edges per candidate)", TYPE_PT["axis_label"]),
        ],
    )
    by_label = dict(
        zip(*reversed(axes[0].get_legend_handles_labels()), strict=True)
    )
    figure.legend(
        [by_label[label] for label in LEGEND_ORDER],
        list(LEGEND_ORDER),
        loc="upper center",
        ncol=len(LEGEND_ORDER),
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
    )
    draw_forest_panel(figure, contrasts)
    save_audited(figure, output_dir / "kc_sweep_mrr")


def main() -> None:
    """Validate completed sweep outputs and create tables and figures."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--contrasts-json",
        type=Path,
        default=None,
        help=(
            "Phase-2 contrasts file for panel C (paired differences from "
            "ULTRA-3g with bounded evidence). Defaults to the final file under "
            "--revision-root."
        ),
    )
    args = parser.parse_args()
    if args.output_dir.exists():
        message = f"Refusing existing output directory: {args.output_dir}"
        raise FileExistsError(message)
    contrasts_path = args.contrasts_json or args.revision_root / CONTRASTS_RELATIVE
    forest_contrasts = load_forest_contrasts(contrasts_path)
    args.output_dir.mkdir(parents=True)

    flash_rows, flash_paths = load_flash(args.revision_root)
    ultra_rows, ultra_paths = load_ultra(args.revision_root)
    query_rows, excluded_qids = paired_complete_cases(flash_rows + ultra_rows)
    summary = summarize(query_rows)
    contrasts = flash_budget_contrasts(query_rows)
    write_csv(args.output_dir / "kc_sweep_query_scores.csv", query_rows)
    write_csv(args.output_dir / "kc_sweep_summary.csv", summary)
    write_csv(args.output_dir / "kc_sweep_flash_contrasts.csv", contrasts)
    render(summary, forest_contrasts, args.output_dir)
    paths = [*flash_paths, *ultra_paths, contrasts_path]
    artifacts = (
        args.output_dir / "kc_sweep_query_scores.csv",
        args.output_dir / "kc_sweep_summary.csv",
        args.output_dir / "kc_sweep_flash_contrasts.csv",
        args.output_dir / "kc_sweep_mrr.pdf",
        args.output_dir / "kc_sweep_mrr.png",
    )
    manifest = {
        "status": "ready",
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "flash_kc": FLASH_KCS,
        "ultra_kc": ULTRA_KCS,
        "context_selection": "shared_frozen_seeded_random_prefix",
        "cohort_policy": "within_regime_complete_cases_across_all_models_conditions_and_kc",
        "cohort_n_qids": {
            regime: len(
                {str(row["qid"]) for row in query_rows if row["regime"] == regime}
            )
            for regime in REGIMES
        },
        "excluded_qids": excluded_qids,
        "panel_c": {
            "source": str(contrasts_path),
            "cohort": (
                "full 300-query roster with candidate seeds 42 and 43 averaged, "
                "not the common complete-case cohort of panels A and B"
            ),
            "rows": [key for _, key, *_rest in FOREST_ROWS],
        },
        "input_sha256": {str(path): sha256(path) for path in paths},
        "output_sha256": {path.name: sha256(path) for path in artifacts},
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
