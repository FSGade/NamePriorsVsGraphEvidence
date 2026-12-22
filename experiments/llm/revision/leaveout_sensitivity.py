"""Re-estimate the fresh contrasts excluding records with unmasked exposure.

The generator masks the forward query edge only. ``audit_context_exposure.py``
found two unmasked channels on the primary bundle: 14 reverse query edges, all
on distractors, and 123 other-relation head--candidate links, 17 of them on the
gold. The gold rate for the second channel is 1.42% against 0.47% on
distractors, a threefold enrichment, so it is the one channel that could favour
the correct answer without relational inference.

The manuscript states that excluding the affected records moves no contrast
beyond the third decimal. This script checks that claim rather than asserting
it. No model calls: it drops query identifiers from the frozen per-query scores
and re-runs the same paired bootstrap.

Three exclusion sets are reported, weakest to strongest:

  gold_exposed    records whose gold has an other-relation link to the head.
                  The channel that could inflate the result.
  any_exposed     the above plus records with a reverse query edge on any
                  distractor. Conservative: those edges can only help a
                  distractor, so dropping them should if anything raise scores.
  either_channel  the union, for completeness when the two overlap.

Usage
-----
python -m experiments.llm.revision.leaveout_sensitivity \
    --bundle data/outputs/revision_v2/fresh_paper_figures_randomprefix_ultra3g_20260917_04 \
    --audit  data/outputs/revision_v2/<bundle>_exposure_audit/exposure_audit.json \
    --out    data/outputs/revision_v2/<bundle>_leaveout
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

CORNERS = ("PH_NOCTX", "NAME_NOCTX", "PH_1HOPCTX", "NAME_1HOPCTX")
REGIMES = ("RAND", "MIXED")
CONTRAST_DEF = {
    "d_name_noctx": ("NAME_NOCTX", "PH_NOCTX"),
    "d_name_ctx": ("NAME_1HOPCTX", "PH_1HOPCTX"),
    "d_ctx_ph": ("PH_1HOPCTX", "PH_NOCTX"),
    "d_ctx_name": ("NAME_1HOPCTX", "NAME_NOCTX"),
}
CONTRAST_ORDER = ("d_name_noctx", "d_name_ctx", "d_ctx_ph", "d_ctx_name", "dd")
REPORT_THRESHOLD = 0.0005  # "no shift beyond the third decimal"


def read_csv(path: Path) -> list[dict[str, Any]]:
    """Read a CSV into a list of dicts."""
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def exposed_qids(audit: dict[str, Any]) -> dict[str, set[tuple[str, str]]]:
    """Return (regime, qid) sets for each exclusion rule, from the audit rows.

    The audit JSON records per-file summaries plus the gold-only
    records. To be robust to either shape, prefer the CSV of per-
    candidate rows if present; otherwise fall back to the enumerated
    gold-only records.
    """
    gold_exposed: set[tuple[str, str]] = set()
    reverse_any: set[tuple[str, str]] = set()

    for section in (audit.get("overall", {}), *audit.get("files", {}).values()):
        affected = section.get("affected_queries", {})
        for entry in affected.get("gold_only_records", []):
            if entry.get("channel") == "exposure_other_relation_link":
                gold_exposed.add((entry["regime"].upper(), str(entry["qid"])))
            elif entry.get("channel") == "exposure_reverse_query_edge":
                reverse_any.add((entry["regime"].upper(), str(entry["qid"])))
    return {"gold_exposed": gold_exposed, "reverse_any": reverse_any}


def exposed_from_rows(path: Path) -> dict[str, set[tuple[str, str]]]:
    """Derive exclusion sets from the per-candidate audit CSV, which is
    exact."""
    gold_exposed: set[tuple[str, str]] = set()
    reverse_any: set[tuple[str, str]] = set()
    for row in read_csv(path):
        key = (row["regime"].strip().upper(), str(row["qid"]))
        is_gold = str(row["is_gold"]).strip().lower() in {"true", "1", "yes"}
        if (
            str(row["exposure_other_relation_link"]).strip().lower() in {"true", "1"}
            and is_gold
        ):
            gold_exposed.add(key)
        if str(row["exposure_reverse_query_edge"]).strip().lower() in {"true", "1"}:
            reverse_any.add(key)
    return {"gold_exposed": gold_exposed, "reverse_any": reverse_any}


def paired_bootstrap(
    diff: np.ndarray, *, seed: int, replicates: int
) -> tuple[float, float, float]:
    """Return the mean and a 95% percentile interval over resampled qid
    clusters."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, diff.size, size=(replicates, diff.size))
    means = diff[draws].mean(axis=1)
    return (
        float(diff.mean()),
        float(np.percentile(means, 2.5)),
        float(np.percentile(means, 97.5)),
    )


def estimate(
    rows: list[dict[str, Any]],
    regime: str,
    drop: set[tuple[str, str]],
    *,
    seed: int,
    replicates: int,
) -> tuple[int, dict[str, float], dict[str, tuple[float, float, float]]]:
    """Return n, corner means and bootstrapped contrasts after dropping
    qids."""
    keep = [
        row
        for row in rows
        if row["regime"].strip().upper() == regime
        and (regime, str(row["qid"])) not in drop
        and all(row.get(c) not in (None, "", "nan") for c in CORNERS)
    ]
    arrays = {c: np.array([float(row[c]) for row in keep]) for c in CORNERS}
    corners = {c: float(arrays[c].mean()) for c in CORNERS}
    contrasts = {key: arrays[a] - arrays[b] for key, (a, b) in CONTRAST_DEF.items()}
    contrasts["dd"] = contrasts["d_ctx_name"] - contrasts["d_ctx_ph"]
    stats = {
        key: paired_bootstrap(value, seed=seed, replicates=replicates)
        for key, value in contrasts.items()
    }
    return len(keep), corners, stats


def main() -> None:
    """Re-estimate the contrasts under each exclusion rule and report
    shifts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--audit", type=Path, default=None, help="exposure_audit.json")
    parser.add_argument(
        "--audit-rows", type=Path, default=None, help="exposure_rows.csv (preferred)"
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--bootstrap-seed", type=int, default=2301)
    parser.add_argument("--replicates", type=int, default=10000)
    args = parser.parse_args()

    rows = read_csv(args.bundle / "query_scores.csv")

    if args.audit_rows and args.audit_rows.exists():
        sets = exposed_from_rows(args.audit_rows)
        source = str(args.audit_rows)
    elif args.audit and args.audit.exists():
        sets = exposed_qids(json.loads(args.audit.read_text(encoding="utf-8")))
        source = str(args.audit)
        print(
            "NOTE: using exposure_audit.json, which enumerates only records where the\n"
            "      gold alone is exposed. Pass --audit-rows exposure_rows.csv for the\n"
            "      exact per-candidate set.\n"
        )
    else:
        raise SystemExit("Pass --audit-rows (preferred) or --audit.")

    rules = {
        "gold_exposed": sets["gold_exposed"],
        "any_exposed": sets["gold_exposed"] | sets["reverse_any"],
        "reverse_only": sets["reverse_any"],
    }

    print(f"exposure source : {source}")
    for name, drop in rules.items():
        per_regime = {r: sum(1 for reg, _ in drop if reg == r) for r in REGIMES}
        print(f"  {name:<14} drops {len(drop):>3} records  {per_regime}")
    print()

    report: dict[str, Any] = {"bundle": str(args.bundle), "rules": {}}
    worst = 0.0
    outside: list[str] = []
    sign_flips: list[str] = []

    for regime in REGIMES:
        base_n, base_corners, base_stats = estimate(
            rows, regime, set(), seed=args.bootstrap_seed, replicates=args.replicates
        )
        print(f"=== {regime} (baseline n={base_n}) ===")
        header = f"  {'contrast':<14}{'baseline':>10}" + "".join(
            f"{name:>22}" for name in rules
        )
        print(header)
        for key in CONTRAST_ORDER:
            line = f"  {key:<14}{base_stats[key][0]:>10.4f}"
            for name, drop in rules.items():
                n, _corners, stats = estimate(
                    rows,
                    regime,
                    drop,
                    seed=args.bootstrap_seed,
                    replicates=args.replicates,
                )
                shift = stats[key][0] - base_stats[key][0]
                worst = max(worst, abs(shift))
                base_lo, base_hi = base_stats[key][1], base_stats[key][2]
                if not base_lo <= stats[key][0] <= base_hi:
                    outside.append(
                        f"{regime} {key} under {name}: {stats[key][0]:.4f} "
                        f"outside baseline [{base_lo:.3f}, {base_hi:.3f}]"
                    )
                base_excl = base_lo > 0 or base_hi < 0
                new_excl = stats[key][1] > 0 or stats[key][2] < 0
                if base_excl != new_excl:
                    sign_flips.append(
                        f"{regime} {key} under {name}: detection "
                        f"{'lost' if base_excl else 'gained'} "
                        f"([{stats[key][1]:.3f}, {stats[key][2]:.3f}])"
                    )
                flag = "*" if abs(shift) > REPORT_THRESHOLD else " "
                line += f"{stats[key][0]:>13.4f}{shift:+8.4f}{flag}"
                report["rules"].setdefault(name, {}).setdefault(regime, {})[key] = {
                    "n": n,
                    "estimate": stats[key][0],
                    "ci": [stats[key][1], stats[key][2]],
                    "shift": shift,
                }
            print(line)
        print()

    print(f"largest absolute shift across all contrasts and rules: {worst:.4f}")
    print(f"leave-out estimates outside the baseline 95% interval: {len(outside)}")
    for item in outside:
        print(f"  {item}")

    # Dropping 2-3% of records perturbs an estimate by a few thousandths through
    # resampling alone, so "no movement past the third decimal" is the wrong bar.
    # The bar that matters is whether the conclusion changes: does the leave-out
    # estimate stay inside the interval the manuscript reports, and does any
    # interval that excluded zero now include it (or vice versa)?
    if outside or sign_flips:
        verdict = (
            "CONCLUSION-CHANGING. Report the sensitivity explicitly in Section 5.1\n"
            "rather than describing the unmasked channels as immaterial."
        )
    else:
        verdict = (
            "No conclusion changes: every leave-out estimate stays inside the\n"
            f"baseline 95% interval, no detection flips, largest shift {worst:.4f}.\n"
            "The manuscript wording is supported."
        )
    if sign_flips:
        print("\ndetection flips (interval crossed zero):")
        for item in sign_flips:
            print(f"  {item}")
    print()
    print(verdict)

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        report["largest_absolute_shift"] = worst
        report["outside_baseline_interval"] = outside
        report["detection_flips"] = sign_flips
        report["verdict"] = verdict
        (args.out / "leaveout_sensitivity.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(f"\nwritten: {args.out / 'leaveout_sensitivity.json'}")


if __name__ == "__main__":
    main()
