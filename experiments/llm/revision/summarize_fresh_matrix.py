"""Summarize the fresh two-seed Flash and ULTRA experiment matrix."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CHECKPOINT_TAGS = (
    "ultra3g",
    "ultra4g",
    "ultra50g",
    "finetuned_epoch10",
    "finetuned_epoch50",
    "finetuned_epoch100",
)
SEEDS = (42, 43)
REGIMES = ("rand", "mixed")
CONDITIONS = ("PH_NOCTX", "PH_1HOPCTX", "NAME_NOCTX", "NAME_1HOPCTX")
EXPECTED_QUERIES = 300
EXPECTED_CANDIDATES = 20
EXPECTED_SHUFFLES = 3
type JsonValue = (
    str | int | float | bool | None | list[JsonValue] | dict[str, JsonValue]
)
type JsonObject = dict[str, JsonValue]


def load_jsonl(path: Path) -> list[JsonObject]:
    """Load non-empty JSONL records from ``path``."""
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bootstrap_mean(
    values: np.ndarray, *, seed: int, replicates: int
) -> tuple[float, float]:
    """Bootstrap a percentile interval for a mean over independent qids."""
    if values.ndim != 1 or values.size == 0:
        message = "Bootstrap input must be a non-empty one-dimensional array"
        raise ValueError(message)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(replicates, values.size), replace=True).mean(
        axis=1
    )
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def expected_tie_rr(scores: list[int], gold_index: int) -> float:
    """Return expected reciprocal rank under uniform ordering within score
    ties."""
    gold_score = scores[gold_index]
    better = sum(score > gold_score for score in scores)
    tied = sum(score == gold_score for score in scores)
    return float(np.mean([1.0 / rank for rank in range(better + 1, better + tied + 1)]))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    """Write dictionaries to a CSV file with a stable header."""
    if not rows:
        message = f"Refusing to write empty table: {path}"
        raise ValueError(message)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_checkpoint(value: str) -> tuple[str, Path]:
    """Parse a ``TAG=PATH`` checkpoint declaration."""
    tag, separator, raw_path = value.partition("=")
    if not separator or tag not in CHECKPOINT_TAGS:
        message = f"Expected one of {CHECKPOINT_TAGS} as TAG=PATH"
        raise argparse.ArgumentTypeError(message)
    path = Path(raw_path).resolve()
    if not path.is_file():
        message = f"Checkpoint does not exist: {path}"
        raise argparse.ArgumentTypeError(message)
    return tag, path


def load_ultra(
    revision_root: Path,
    *,
    tags: tuple[str, ...] = CHECKPOINT_TAGS,
    run_templates: dict[str, str] | None = None,
) -> tuple[
    dict[tuple[str, int, str, str], float],
    dict[tuple[str, int, str, str], tuple[float, float, float]],
    dict[tuple[str, int, str], Path],
]:
    """Load and validate all ULTRA matrix records."""
    scores: dict[tuple[str, int, str, str], float] = {}
    hits: dict[tuple[str, int, str, str], tuple[float, float, float]] = {}
    paths: dict[tuple[str, int, str], Path] = {}
    templates = run_templates or {}
    for tag in tags:
        for seed in SEEDS:
            for regime in REGIMES:
                run_name = templates.get(
                    tag,
                    "fresh_ultra_{tag}_seed{seed}_{regime}_20260923_01",
                ).format(tag=tag, seed=seed, regime=regime)
                path = revision_root / run_name / "results.jsonl"
                paths[(tag, seed, regime)] = path
                rows = load_jsonl(path)
                valid = [
                    row for row in rows if not row.get("skipped", False) and "rr" in row
                ]
                if len(rows) != EXPECTED_QUERIES or len(valid) != EXPECTED_QUERIES:
                    message = f"Expected {EXPECTED_QUERIES} scored rows in {path}; got {len(valid)}/{len(rows)}"
                    raise ValueError(message)
                for row in valid:
                    if row["condition"] != "PH_1HOPCTX":
                        message = (
                            f"Unexpected ULTRA condition in {path}: {row['condition']}"
                        )
                        raise ValueError(message)
                    key = (tag, seed, regime, str(row["qid"]))
                    if key in scores:
                        message = f"Duplicate ULTRA key: {key}"
                        raise ValueError(message)
                    scores[key] = float(row["rr"])
                    hits[key] = (
                        float(row["hits@1"]),
                        float(row["hits@3"]),
                        float(row["hits@10"]),
                    )
    return scores, hits, paths


def load_flash(
    revision_root: Path,
    *,
    run_template: str = "fresh_flash_seed{seed}_{regime}_slurm_20260915_01",
) -> tuple[
    dict[tuple[int, str, str, str], float],
    dict[tuple[int, str], int],
    dict[tuple[int, str], Path],
]:
    """Load Flash rows and collapse complete three-shuffle groups."""
    scores: dict[tuple[int, str, str, str], float] = {}
    invalid_counts: dict[tuple[int, str], int] = {}
    paths: dict[tuple[int, str], Path] = {}
    for seed in SEEDS:
        for regime in REGIMES:
            run_name = run_template.format(seed=seed, regime=regime)
            path = revision_root / run_name / "llm_trackb_results.jsonl"
            paths[(seed, regime)] = path
            grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
            invalid = 0
            for row in load_jsonl(path):
                if "error" in row or "rr" not in row:
                    invalid += 1
                    continue
                grouped[(str(row["qid"]), str(row["condition"]))].append(
                    float(row["rr"])
                )
            invalid_counts[(seed, regime)] = invalid
            for (qid, condition), values in grouped.items():
                if len(values) == EXPECTED_SHUFFLES:
                    scores[(seed, regime, condition, qid)] = float(np.mean(values))
    return scores, invalid_counts, paths


def summarize_baselines(bundle: Path) -> list[dict[str, object]]:
    """Compute tie-aware candidate baselines for each seed and regime."""
    output: list[dict[str, object]] = []
    for seed in SEEDS:
        for regime in REGIMES:
            path = bundle / f"candidates_seed{seed}_{regime}.jsonl"
            rows = load_jsonl(path)
            if len(rows) != EXPECTED_QUERIES:
                message = f"Expected {EXPECTED_QUERIES} candidate rows in {path}; got {len(rows)}"
                raise ValueError(message)
            values: dict[str, list[float]] = defaultdict(list)
            for row in rows:
                candidates = row["candidates"]
                if not isinstance(candidates, list):
                    message = f"Candidates must be a list for qid={row['qid']}"
                    raise TypeError(message)
                gold_indices = [
                    index
                    for index, candidate in enumerate(candidates)
                    if isinstance(candidate, dict) and candidate["is_gold"]
                ]
                if len(candidates) != EXPECTED_CANDIDATES or len(gold_indices) != 1:
                    message = f"Invalid candidate contract for qid={row['qid']}"
                    raise ValueError(message)
                candidate_objects = [
                    candidate for candidate in candidates if isinstance(candidate, dict)
                ]
                score_sets = {
                    "uniform_random": [0] * EXPECTED_CANDIDATES,
                    "context_count": [
                        len(candidate["context_edges"])
                        for candidate in candidate_objects
                    ],
                    "training_degree": [
                        int(candidate["train_degree"])
                        for candidate in candidate_objects
                    ],
                }
                for name, scores in score_sets.items():
                    values[name].append(expected_tie_rr(scores, gold_indices[0]))
            output.extend(
                {
                    "seed": seed,
                    "regime": regime,
                    "baseline": name,
                    "n": len(values[name]),
                    "mrr": float(np.mean(values[name])),
                }
                for name in ("uniform_random", "context_count", "training_degree")
            )
    return output


def summarize_checkpoints(
    ultra: dict[tuple[str, int, str, str], float],
    hits: dict[tuple[str, int, str, str], tuple[float, float, float]],
    *,
    bootstrap_seed: int,
    bootstrap_reps: int,
) -> list[dict[str, object]]:
    """Compute checkpoint MRR and paired differences from zero-shot 4g."""
    output: list[dict[str, object]] = []
    for tag in CHECKPOINT_TAGS:
        for seed in SEEDS:
            for regime in REGIMES:
                qids = sorted(key[3] for key in ultra if key[:3] == (tag, seed, regime))
                values = np.array([ultra[(tag, seed, regime, qid)] for qid in qids])
                reference = np.array(
                    [ultra[("ultra4g", seed, regime, qid)] for qid in qids]
                )
                difference = values - reference
                low, high = bootstrap_mean(
                    difference, seed=bootstrap_seed, replicates=bootstrap_reps
                )
                hit_values = np.array([hits[(tag, seed, regime, qid)] for qid in qids])
                output.append(
                    {
                        "checkpoint": tag,
                        "seed": seed,
                        "regime": regime,
                        "n": len(qids),
                        "mrr": float(values.mean()),
                        "hits1": float(hit_values[:, 0].mean()),
                        "hits3": float(hit_values[:, 1].mean()),
                        "hits10": float(hit_values[:, 2].mean()),
                        "difference_vs_ultra4g": float(difference.mean()),
                        "ci_low": low,
                        "ci_high": high,
                        "status": "reference" if tag == "ultra4g" else "exploratory",
                    }
                )
    return output


def summarize_strata(
    bundle: Path,
    ultra: dict[tuple[str, int, str, str], float],
    flash: dict[tuple[int, str, str, str], float],
    *,
    primary_ultra_tag: str = "ultra4g",
) -> list[dict[str, object]]:
    """Report primary models within degree-zero and context-feasibility
    strata."""
    output: list[dict[str, object]] = []
    for seed in SEEDS:
        for regime in REGIMES:
            rows = load_jsonl(bundle / f"candidates_seed{seed}_{regime}.jsonl")
            strata: dict[str, list[str]] = defaultdict(list)
            for row in rows:
                candidates = row["candidates"]
                if not isinstance(candidates, list):
                    message = f"Candidates must be a list for qid={row['qid']}"
                    raise TypeError(message)
                distractor_degrees = [
                    int(candidate["train_degree"])
                    for candidate in candidates
                    if isinstance(candidate, dict) and not candidate["is_gold"]
                ]
                qid = str(row["qid"])
                strata["all"].append(qid)
                if any(degree == 0 for degree in distractor_degrees):
                    strata["zero_degree_distractor"].append(qid)
                if all(degree > 0 for degree in distractor_degrees):
                    strata["all_positive_distractors"].append(qid)
                if row.get("original_ctx_feasible"):
                    strata["context_feasible"].append(qid)
            for stratum, qids in strata.items():
                complete = [
                    qid for qid in qids if (seed, regime, "PH_1HOPCTX", qid) in flash
                ]
                ultra_values = np.array(
                    [ultra[(primary_ultra_tag, seed, regime, qid)] for qid in complete]
                )
                flash_values = np.array(
                    [flash[(seed, regime, "PH_1HOPCTX", qid)] for qid in complete]
                )
                output.append(
                    {
                        "seed": seed,
                        "regime": regime,
                        "stratum": stratum,
                        "n_eligible": len(qids),
                        "n_complete": len(complete),
                        "ultra_mrr": float(ultra_values.mean()),
                        "flash_ph_mrr": float(flash_values.mean()),
                        "ultra_minus_flash": float(
                            (ultra_values - flash_values).mean()
                        ),
                    }
                )
    return output


def format_checkpoint_latex(rows: list[dict[str, object]]) -> str:
    """Format per-seed exploratory checkpoint rows for LaTeX."""
    labels = {
        "ultra3g": "ULTRA-3g",
        "ultra4g": "ULTRA-4g",
        "ultra50g": "ULTRA-50g",
        "finetuned_epoch10": "Fine-tuned epoch 10",
        "finetuned_epoch50": "Fine-tuned epoch 50",
        "finetuned_epoch100": "Fine-tuned epoch 100",
    }
    output = ["% Exploratory checkpoint matrix; ULTRA-4g is the declared reference."]
    output.extend(
        f"{labels[str(row['checkpoint'])]} & {row['seed']} & {str(row['regime']).upper()} & {row['n']} & "
        f"{row['mrr']:.3f} & {row['hits1']:.3f} & {row['hits3']:.3f} & {row['hits10']:.3f} & "
        f"{row['difference_vs_ultra4g']:.3f} [{row['ci_low']:.3f}, {row['ci_high']:.3f}] \\\\"
        for row in rows
    )
    return "\n".join(output) + "\n"


def format_baseline_latex(rows: list[dict[str, object]]) -> str:
    """Format fresh tie-aware baseline rows for LaTeX."""
    labels = {
        "uniform_random": "Uniform random",
        "context_count": "Stored-context count",
        "training_degree": "Training degree",
    }
    output = ["% Fresh expected uniform-tie baseline metrics."]
    output.extend(
        f"{row['seed']} & {str(row['regime']).upper()} & {labels[str(row['baseline'])]} & "
        f"{row['n']} & {row['mrr']:.3f} \\\\"
        for row in rows
    )
    return "\n".join(output) + "\n"


def summarize_cross_seed(
    ultra: dict[tuple[str, int, str, str], float],
    flash: dict[tuple[int, str, str, str], float],
    *,
    primary_ultra_tag: str = "ultra4g",
    bootstrap_seed: int,
    bootstrap_reps: int,
) -> list[dict[str, object]]:
    """Average seeds within qid and bootstrap qids for family contrasts."""
    output: list[dict[str, object]] = []
    for regime in REGIMES:
        qids = sorted(
            {key[3] for key in ultra if key[:3] == (primary_ultra_tag, 42, regime)}
        )
        if len(qids) != EXPECTED_QUERIES:
            message = f"ULTRA qid cohort mismatch for {regime}: {len(qids)}"
            raise ValueError(message)
        for condition in CONDITIONS:
            complete = [
                qid
                for qid in qids
                if all((seed, regime, condition, qid) in flash for seed in SEEDS)
            ]
            ultra_values = np.array(
                [
                    np.mean(
                        [
                            ultra[(primary_ultra_tag, seed, regime, qid)]
                            for seed in SEEDS
                        ]
                    )
                    for qid in complete
                ]
            )
            flash_values = np.array(
                [
                    np.mean([flash[(seed, regime, condition, qid)] for seed in SEEDS])
                    for qid in complete
                ]
            )
            difference = ultra_values - flash_values
            low, high = bootstrap_mean(
                difference, seed=bootstrap_seed, replicates=bootstrap_reps
            )
            seed_differences = [
                float(
                    np.mean(
                        [
                            ultra[(primary_ultra_tag, seed, regime, qid)]
                            - flash[(seed, regime, condition, qid)]
                            for qid in complete
                        ]
                    )
                )
                for seed in SEEDS
            ]
            output.append(
                {
                    "regime": regime,
                    "condition": condition,
                    "n_qids": len(complete),
                    "ultra_mrr": float(ultra_values.mean()),
                    "flash_mrr": float(flash_values.mean()),
                    "ultra_minus_flash": float(difference.mean()),
                    "ci_low": low,
                    "ci_high": high,
                    "seed42_difference": seed_differences[0],
                    "seed43_difference": seed_differences[1],
                    "seed_to_seed_change": seed_differences[1] - seed_differences[0],
                }
            )
    return output


def summarize_flash_effects(
    flash: dict[tuple[int, str, str, str], float],
    *,
    bootstrap_seed: int,
    bootstrap_reps: int,
) -> list[dict[str, object]]:
    """Compute cross-seed paired effects for the four-condition Flash
    design."""
    definitions = {
        "name_no_context": {"NAME_NOCTX": 1.0, "PH_NOCTX": -1.0},
        "context_placeholder": {"PH_1HOPCTX": 1.0, "PH_NOCTX": -1.0},
        "context_name": {"NAME_1HOPCTX": 1.0, "NAME_NOCTX": -1.0},
        "interaction": {
            "NAME_1HOPCTX": 1.0,
            "NAME_NOCTX": -1.0,
            "PH_1HOPCTX": -1.0,
            "PH_NOCTX": 1.0,
        },
    }
    output: list[dict[str, object]] = []
    for regime in REGIMES:
        qids = sorted({key[3] for key in flash if key[:3] == (42, regime, "PH_NOCTX")})
        for effect, weights in definitions.items():
            complete = [
                qid
                for qid in qids
                if all(
                    (seed, regime, condition, qid) in flash
                    for seed in SEEDS
                    for condition in weights
                )
            ]
            values = np.array(
                [
                    np.mean(
                        [
                            sum(
                                weight * flash[(seed, regime, condition, qid)]
                                for condition, weight in weights.items()
                            )
                            for seed in SEEDS
                        ]
                    )
                    for qid in complete
                ]
            )
            low, high = bootstrap_mean(
                values, seed=bootstrap_seed, replicates=bootstrap_reps
            )
            output.append(
                {
                    "regime": regime,
                    "effect": effect,
                    "n_qids": len(complete),
                    "difference": float(values.mean()),
                    "ci_low": low,
                    "ci_high": high,
                }
            )
    return output


def format_flash_effect_latex(rows: list[dict[str, object]]) -> str:
    """Format fresh paired Flash effects for LaTeX."""
    by_regime_effect = {(row["regime"], row["effect"]): row for row in rows}
    output = [
        "% Fresh Gemini 3.8 Flash effects, averaged within qid across candidate seeds."
    ]
    for regime in REGIMES:
        regime_rows = [
            by_regime_effect[(regime, effect)]
            for effect in (
                "name_no_context",
                "context_name",
                "context_placeholder",
                "interaction",
            )
        ]
        cells = [
            f"{row['difference']:.3f} [{row['ci_low']:.3f}, {row['ci_high']:.3f}]"
            for row in regime_rows
        ]
        output.append(
            f"{regime.upper()} & "
            + " & ".join(cells)
            + f" & {regime_rows[-1]['n_qids']} "
            + r"\\"
        )
    return "\n".join(output) + "\n"


def main() -> None:
    """Create immutable manuscript-facing summaries from fresh experiment
    outputs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision-root", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", action="append", type=parse_checkpoint, required=True
    )
    parser.add_argument(
        "--primary-ultra-tag", choices=CHECKPOINT_TAGS, default="ultra4g"
    )
    parser.add_argument("--primary-ultra-run-template")
    parser.add_argument(
        "--checkpoint-run-template",
        default="fresh_ultra_{tag}_seed{seed}_{regime}_20260916_01",
        help="Run directory for every matrix checkpoint ({tag}, {seed}, {regime}); "
        "--primary-ultra-run-template still overrides it for the primary tag.",
    )
    parser.add_argument(
        "--flash-run-template",
        default="fresh_flash_seed{seed}_{regime}_slurm_20260915_01",
    )
    parser.add_argument("--primary-only", action="store_true")
    parser.add_argument("--bootstrap-seed", type=int, default=2301)
    parser.add_argument("--bootstrap-reps", type=int, default=10000)
    args = parser.parse_args()

    checkpoint_paths = dict(args.checkpoint)
    expected_tags = (
        {args.primary_ultra_tag} if args.primary_only else set(CHECKPOINT_TAGS)
    )
    if set(checkpoint_paths) != expected_tags:
        message = (
            f"Exactly one path is required for each checkpoint: {sorted(expected_tags)}"
        )
        raise ValueError(message)
    if args.output_dir.exists():
        message = f"Refusing existing output directory: {args.output_dir}"
        raise FileExistsError(message)

    tags = (args.primary_ultra_tag,) if args.primary_only else CHECKPOINT_TAGS
    run_templates = {tag: args.checkpoint_run_template for tag in tags}
    if args.primary_ultra_run_template:
        run_templates[args.primary_ultra_tag] = args.primary_ultra_run_template

    ultra, hits, result_paths = load_ultra(
        args.revision_root,
        tags=tags,
        run_templates=run_templates,
    )
    flash, flash_invalid, flash_paths = load_flash(
        args.revision_root,
        run_template=args.flash_run_template,
    )
    baseline_rows = summarize_baselines(args.bundle)
    contrast_rows = (
        []
        if args.primary_only
        else summarize_checkpoints(
            ultra,
            hits,
            bootstrap_seed=args.bootstrap_seed,
            bootstrap_reps=args.bootstrap_reps,
        )
    )
    cross_seed_rows = summarize_cross_seed(
        ultra,
        flash,
        primary_ultra_tag=args.primary_ultra_tag,
        bootstrap_seed=args.bootstrap_seed,
        bootstrap_reps=args.bootstrap_reps,
    )
    stratum_rows = summarize_strata(
        args.bundle,
        ultra,
        flash,
        primary_ultra_tag=args.primary_ultra_tag,
    )
    flash_effect_rows = summarize_flash_effects(
        flash,
        bootstrap_seed=args.bootstrap_seed,
        bootstrap_reps=args.bootstrap_reps,
    )

    args.output_dir.mkdir(parents=True)
    write_csv(args.output_dir / "baseline_summary.csv", baseline_rows)
    if contrast_rows:
        write_csv(args.output_dir / "checkpoint_paired_contrasts.csv", contrast_rows)
    write_csv(args.output_dir / "cross_seed_summary.csv", cross_seed_rows)
    write_csv(args.output_dir / "stratum_summary.csv", stratum_rows)
    write_csv(args.output_dir / "flash_effect_summary.csv", flash_effect_rows)

    provenance = {
        "status": "complete",
        "analysis_status": "checkpoint comparisons are exploratory; no test-based checkpoint selection",
        "primary_ultra_tag": args.primary_ultra_tag,
        "primary_only": args.primary_only,
        "bootstrap": {
            "unit": "qid",
            "seed": args.bootstrap_seed,
            "replicates": args.bootstrap_reps,
        },
        "flash_invalid_rows": {
            f"seed{seed}_{regime}": count
            for (seed, regime), count in flash_invalid.items()
        },
        "checkpoints": {
            tag: {"path": str(path), "sha256": sha256(path)}
            for tag, path in checkpoint_paths.items()
        },
        "inputs": {
            "bundle_manifest": sha256(args.bundle / "manifest.json"),
            "flash_results": {
                f"seed{seed}_{regime}": {"path": str(path), "sha256": sha256(path)}
                for (seed, regime), path in flash_paths.items()
            },
            "ultra_results": {
                f"{tag}_seed{seed}_{regime}": {
                    "path": str(path),
                    "sha256": sha256(path),
                }
                for (tag, seed, regime), path in result_paths.items()
            },
        },
        "script_sha256": sha256(Path(__file__)),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    primary = [row for row in cross_seed_rows if row["condition"] == "PH_1HOPCTX"]
    latex = [
        f"% Fresh two-seed qid-clustered {args.primary_ultra_tag} versus Gemini 3.8 Flash."
    ]
    latex.extend(
        (
            f"{str(row['regime']).upper()} & {row['n_qids']} & {row['ultra_mrr']:.3f} & "
            f"{row['flash_mrr']:.3f} & {row['ultra_minus_flash']:.3f} & "
            f"[{row['ci_low']:.3f}, {row['ci_high']:.3f}] \\\\"
        )
        for row in primary
    )
    (args.output_dir / "tab_fresh_family_paired_rows.tex").write_text(
        "\n".join(latex) + "\n",
        encoding="utf-8",
    )
    if contrast_rows:
        (args.output_dir / "tab_fresh_checkpoint_rows.tex").write_text(
            format_checkpoint_latex(contrast_rows),
            encoding="utf-8",
        )
    (args.output_dir / "tab_fresh_baseline_rows.tex").write_text(
        format_baseline_latex(baseline_rows),
        encoding="utf-8",
    )
    (args.output_dir / "tab_fresh_flash_effect_rows.tex").write_text(
        format_flash_effect_latex(flash_effect_rows),
        encoding="utf-8",
    )
    print(
        json.dumps({"output_dir": str(args.output_dir), "status": "complete"}, indent=2)
    )


if __name__ == "__main__":
    main()
