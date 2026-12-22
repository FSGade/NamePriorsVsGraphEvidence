#!/usr/bin/env python
"""Collate the current-cohort KGE rerank into the paper's two table fragments.

Reads, for each model and candidate seed,
    <out-base>/seed<S>/ikraph_2000_kge_rerank/<Model>/rerank/regular_rerank_metrics.json
    <out-base>/seed<S>/ikraph_2000_kge_rerank/<Model>/rerank/regular_rerank_output.jsonl

and writes tab_trackb_results_kge_rows_rand.tex / _mixed.tex in the format the
manuscript inputs:
    iKraph (random split) & RAND & TransE & <MRR> & <H@1> & <H@3> & <H@10> & <n rel.> & <n queries> \\\\

Seeds are averaged. Because both seeds score the same 300 queries, the mean of
the two seed-level means equals the mean over queries of the within-query seed
average, i.e. the convention used for every other table in the paper.

Nothing is written unless every check passes:
  * both regimes report num_queries == --expect-queries for every model and seed;
  * skipped_by_reason is empty or all zero;
  * no output record is flagged skipped;
  * where the output records carry a per-candidate list, every record has
    exactly --expect-candidates entries. The reranker drops unmappable
    candidates with a bare ``except Exception: continue``, so a shortfall here
    means the gold was ranked among fewer than 20 and MRR is inflated.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

MODELS = ("TransE", "RotatE", "ComplEx", "DistMult")
REGIMES = ("RAND", "MIXED")
SEEDS = (42, 43)
METRICS = ("MRR@20", "Hits@1@20", "Hits@3@20", "Hits@10@20")
PREFERRED_CANDIDATE_FIELDS = ("candidates_scored", "candidates_ranked")
LIST_HINTS = ("candidate", "rank", "score")


def candidate_list_lengths(path: Path) -> tuple[str | None, Counter]:
    """Find a per-candidate list field in the output records and count its
    lengths."""
    field: str | None = None
    lengths: Counter = Counter()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("skipped"):
                lengths["SKIPPED"] += 1
                continue
            if field is None:
                for pref in PREFERRED_CANDIDATE_FIELDS:
                    if pref in rec and isinstance(rec[pref], list):
                        field = pref
                        break
                if field is None:
                    for key, value in rec.items():
                        if key.startswith("gold_"):
                            continue
                        if (
                            isinstance(value, list)
                            and value
                            and any(h in key.lower() for h in LIST_HINTS)
                        ):
                            field = key
                            break
            if field is not None and isinstance(rec.get(field), list):
                lengths[len(rec[field])] += 1
    return field, lengths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-base", type=Path, required=True)
    ap.add_argument("--tables-dir", type=Path, required=True)
    ap.add_argument("--split-dir", default="ikraph_2000_kge_rerank")
    ap.add_argument("--kg-label", default="iKraph (random split)")
    ap.add_argument("--n-relations", type=int, default=3)
    ap.add_argument("--expect-queries", type=int, default=300)
    ap.add_argument("--expect-candidates", type=int, default=20)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    failures: list[str] = []
    values: dict[tuple[str, str], dict[str, list[float]]] = {}

    for model in MODELS:
        for seed in SEEDS:
            d = args.out_base / f"seed{seed}" / args.split_dir / model / "rerank"
            mpath, opath = (
                d / "regular_rerank_metrics.json",
                d / "regular_rerank_output.jsonl",
            )
            if not mpath.exists():
                failures.append(f"missing {mpath}")
                continue
            payload = json.loads(mpath.read_text(encoding="utf-8"))
            by_regime = payload.get("by_regime", {})

            skipped = payload.get("skipped_by_reason") or {}
            if any(v for v in skipped.values()):
                failures.append(f"{model} seed {seed}: skipped_by_reason={skipped}")

            for regime in REGIMES:
                block = by_regime.get(regime)
                if not block:
                    failures.append(f"{model} seed {seed}: no {regime} block")
                    continue
                n = block.get("num_queries")
                if n != args.expect_queries:
                    failures.append(
                        f"{model} seed {seed} {regime}: num_queries={n}, expected {args.expect_queries}"
                    )
                bucket = values.setdefault((regime, model), {m: [] for m in METRICS})
                for m in METRICS:
                    if block.get(m) is None:
                        failures.append(f"{model} seed {seed} {regime}: missing {m}")
                    else:
                        bucket[m].append(float(block[m]))

            if opath.exists():
                field, lengths = candidate_list_lengths(opath)
                if lengths.get("SKIPPED"):
                    failures.append(
                        f"{model} seed {seed}: {lengths['SKIPPED']} output records skipped"
                    )
                if field is None:
                    print(
                        f"  note: {model} seed {seed}: no per-candidate list found in output; "
                        f"candidate-count check not possible, inspect {opath.name} by hand"
                    )
                else:
                    bad = {
                        k: v
                        for k, v in lengths.items()
                        if k not in (args.expect_candidates, "SKIPPED")
                    }
                    if bad:
                        failures.append(
                            f"{model} seed {seed}: field '{field}' lengths {dict(lengths)} "
                            f"(expected all {args.expect_candidates})"
                        )
                    else:
                        print(
                            f"  ok: {model} seed {seed}: all records scored {args.expect_candidates} candidates"
                        )
            else:
                failures.append(f"missing {opath}")

    print(
        "\nregime  model      "
        + "  ".join(f"{m:>10}" for m in METRICS)
        + "   (mean of seeds 42/43)"
    )
    rows: dict[str, list[str]] = {r: [] for r in REGIMES}
    for regime in REGIMES:
        for model in MODELS:
            bucket = values.get((regime, model))
            if not bucket or any(len(bucket[m]) != len(SEEDS) for m in METRICS):
                continue
            means = [statistics.fmean(bucket[m]) for m in METRICS]
            print(f"{regime:6}  {model:9}  " + "  ".join(f"{v:10.3f}" for v in means))
            rows[regime].append(
                f"{args.kg_label} & {regime} & {model} & "
                + " & ".join(f"{v:.3f}" for v in means)
                + f" & {args.n_relations} & {args.expect_queries} \\\\"
            )

    if failures:
        print("\nCHECKS FAILED -- nothing written:")
        for f in failures:
            print("  " + f)
        sys.exit(1)

    print("\nAll checks passed.")
    if args.write:
        for regime in REGIMES:
            out = args.tables_dir / f"tab_trackb_results_kge_rows_{regime.lower()}.tex"
            out.write_text(
                f"% KGE operating points, current random-prefix cohort, seeds 42/43 averaged.\n"
                f"% Generated by collate_kge_current_cohort.py from {args.out_base}.\n"
                + "\n".join(rows[regime])
                + "\n",
                encoding="utf-8",
            )
            print(f"wrote {out}")


if __name__ == "__main__":
    main()
