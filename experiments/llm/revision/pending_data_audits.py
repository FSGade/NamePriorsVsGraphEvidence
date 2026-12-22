#!/usr/bin/env python
"""Audits requested in review that need only the frozen bundle and the KG
pickles.

No model calls. Five audits, each independent and individually skippable:

  hard      realised number of hard (2/3-hop) negatives per MIXED record, recomputed
            with the generator's own hop search (review item N2)
  heldout   distractors that are held-out positives: (h, r, c) in the validation or
            test split of the temporal-2000 pickle, and in each later snapshot given
            with --later-kg (review item N7)
  roster    realised availability-bin counts, zero-degree golds, recurring heads, and
            records whose gold block or head block is empty (review item N9)
  fullgraph Spearman correlation of per-query reciprocal rank with the gold tail's
            degree in the FULL iKraph graph, beside the training-degree correlation
            (review item N8); needs --later-kg full=<full pickle> and --query-scores
  budget    response validity, repairs and token usage per candidate-context budget
            (review item N10); needs --budget-run KC=<results template>

Usage
-----
python -m experiments.llm.revision.pending_data_audits \\
  --kg-path data/zenodo/split/ikraph_pubmed_random_split.pkl \\
  --bundle data/outputs/revision_v2/fresh_bundle_temporal2000_randomprefix_kc5_20260916_01 \\
  --later-kg t2010=data/inputs/ikraph_split_2010.pkl \\
  --later-kg t2020=data/inputs/ikraph_split_2020.pkl \\
  --later-kg full=data/inputs/ikraph_full.pkl \\
  --query-scores data/outputs/revision_v2/fresh_paper_figures_randomprefix_ultra3g_20260921_03/query_scores.csv \\
  --budget-run 5="data/outputs/revision_v2/fresh_flash_randomprefix_kc5_seed{seed}_{regime}_slurm_20260916_01_merged/llm_trackb_results.jsonl" \\
  --budget-run 20="data/outputs/revision_v2/fresh_flash_randomprefix_kc20_seed{seed}_{regime}_slurm_20260916_01/llm_trackb_results.jsonl" \\
  --budget-run 100="data/outputs/revision_v2/fresh_flash_randomprefix_kc100_seed{seed}_{regime}_slurm_20260916_01/llm_trackb_results.jsonl" \\
  --out-dir data/outputs/revision_v2/pending_audits_<DATE>_01

The full pickle is large (30M edges); run this on a node with enough memory, or
pass --skip fullgraph and omit --later-kg full to leave it out.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

REGIMES = ("rand", "mixed")
SEEDS = (42, 43)
HELDOUT_SPLITS = {"val", "valid", "validation", "test"}


def node_key(value: Any) -> tuple[str, str]:
    if isinstance(value, dict):
        raw = value.get("node_id") or [value["name"], value["type"]]
        return (str(raw[0]), str(raw[1]))
    return (str(value[0]), str(value[1]))


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_kg(path: Path):
    from knowledge_graph import KnowledgeGraph  # project package, HPC environment

    print(f"loading {path} ...", file=sys.stderr)
    return KnowledgeGraph.import_graph(str(path))


def bundle_records(bundle: Path) -> dict[tuple[int, str], list[dict]]:
    out = {}
    for seed in SEEDS:
        for regime in REGIMES:
            p = bundle / f"candidates_seed{seed}_{regime}.jsonl"
            if p.exists():
                out[(seed, regime)] = load_jsonl(p)
            else:
                print(f"  note: missing {p}", file=sys.stderr)
    return out


def tails_by_split(kg, head, relation) -> dict[str, set]:
    """Tails t of (head, relation, t) in the KG, grouped by the edge's split
    label."""
    out: dict[str, set] = defaultdict(set)
    for _u, v, _k, data in kg.out_edges(head, keys=True, data=True):
        if data.get("type") == relation:
            out[str(data.get("split", "unlabelled"))].add(v)
    return out


def degree(kg, node) -> int:
    try:
        return int(kg.degree(node))
    except Exception:  # noqa: BLE001
        return sum(1 for _ in kg.out_edges(node)) + sum(1 for _ in kg.in_edges(node))


def boot(values: dict, fn, B: int, seed: int):
    qids = sorted(values)
    X = np.array([values[q] for q in qids], dtype=float)
    rng = np.random.default_rng(seed)
    est = float(fn(X))
    idx = rng.integers(0, len(qids), size=(B, len(qids)))
    reps = np.array([fn(X[i]) for i in idx])
    return (
        est,
        float(np.quantile(reps, 0.025)),
        float(np.quantile(reps, 0.975)),
        len(qids),
    )


# ------------------------------------------------------------------ audits
def audit_hard(kg, records: dict, *, max_neighbors: int, max_visited: int) -> dict:
    """Recompute the generator's hard pool and count distractors that fall
    inside it."""
    from experiments.llm import (
        generate_availability_trackb_examples_uniform as legacy,
    )

    out: dict = {
        "caps": {"max_neighbors_per_node": max_neighbors, "max_visited": max_visited},
        "per_record": [],
        "summary": {},
    }
    cache: dict = {}
    for (seed, regime), recs in records.items():
        if regime != "mixed":
            continue
        counts = Counter()
        hops_used = Counter()
        for rec in recs:
            head = node_key(rec["head"])
            if head not in cache:
                set2 = legacy.nodes_within_k_hops_capped(
                    kg, head, "train", 2, max_neighbors, max_visited
                )
                set3 = None
                if len(set2) < 10:
                    set3 = legacy.nodes_within_k_hops_capped(
                        kg, head, "train", 3, max_neighbors, max_visited
                    )
                cache[head] = (set2, set3)
            set2, set3 = cache[head]
            pool, hops = (set2, 2) if len(set2) >= 10 else (set3, 3)
            n_hard = sum(
                1
                for c in rec["candidates"]
                if not c.get("is_gold") and node_key(c) in pool
            )
            n_two = sum(
                1
                for c in rec["candidates"]
                if not c.get("is_gold") and node_key(c) in set2
            )
            out["per_record"].append(
                {
                    "seed": seed,
                    "regime": regime,
                    "qid": rec["qid"],
                    "relation": rec["relation"],
                    "n_hard_in_pool": n_hard,
                    "n_within_2_hops": n_two,
                    "pool_hops": hops,
                    "pool_size": len(pool),
                }
            )
            counts[(rec["relation"], n_hard)] += 1
            hops_used[(rec["relation"], hops)] += 1
        out["summary"][f"seed{seed}"] = {
            "n_hard_distribution_by_relation": {
                f"{r}|{n}": v for (r, n), v in sorted(counts.items())
            },
            "pool_hops_by_relation": {
                f"{r}|{h}": v for (r, h), v in sorted(hops_used.items())
            },
            "records_with_10_hard": sum(v for (r, n), v in counts.items() if n >= 10),
            "records_total": sum(counts.values()),
        }
    return out


def audit_heldout(kg, later: dict, records: dict) -> dict:
    """Distractors that are positives in held-out splits or later snapshots."""
    out: dict = {"per_record": [], "summary": {}}
    later_cache: dict = {}
    summary: dict = defaultdict(Counter)
    for (seed, regime), recs in records.items():
        for rec in recs:
            head, rel = node_key(rec["head"]), rec["relation"]
            distractors = [
                node_key(c) for c in rec["candidates"] if not c.get("is_gold")
            ]
            by_split = tails_by_split(kg, head, rel)
            heldout = {
                t for s, ts in by_split.items() if s in HELDOUT_SPLITS for t in ts
            }
            row = {
                "seed": seed,
                "regime": regime,
                "qid": rec["qid"],
                "relation": rec["relation"],
                "n_distractors_heldout_positive": sum(
                    1 for c in distractors if c in heldout
                ),
                "heldout_positive_distractors": [
                    c[0] for c in distractors if c in heldout
                ],
            }
            summary[f"seed{seed}_{regime}"]["records"] += 1
            summary[f"seed{seed}_{regime}"][
                "records_with_heldout_positive_distractor"
            ] += int(row["n_distractors_heldout_positive"] > 0)
            summary[f"seed{seed}_{regime}"][
                "distractor_positions_heldout_positive"
            ] += row["n_distractors_heldout_positive"]
            for name, lkg in later.items():
                key = (name, head, rel)
                if key not in later_cache:
                    later_cache[key] = (
                        {
                            t
                            for ts in tails_by_split(lkg, head, rel).values()
                            for t in ts
                        }
                        if lkg.has_node(head)
                        else set()
                    )
                pos = later_cache[key]
                n = sum(1 for c in distractors if c in pos)
                row[f"n_distractors_positive_in_{name}"] = n
                row[f"gold_present_in_{name}"] = node_key(rec["gold_tail"]) in pos
                summary[f"seed{seed}_{regime}"][
                    f"records_with_distractor_positive_in_{name}"
                ] += int(n > 0)
                summary[f"seed{seed}_{regime}"][
                    f"distractor_positions_positive_in_{name}"
                ] += n
            out["per_record"].append(row)
    out["summary"] = {k: dict(v) for k, v in summary.items()}
    return out


def audit_roster(bundle: Path, records: dict) -> dict:
    roster = load_jsonl(bundle / "query_roster.jsonl")
    out: dict = {"n_queries": len(roster)}
    bins: dict = defaultdict(Counter)
    zero_deg = Counter()
    heads = Counter()
    deg_by_rel: dict = defaultdict(list)
    for row in roster:
        av = row.get("availability", {})
        rel = row["relation"]
        b = av.get("availability_bin_idx")
        if b is None and av.get("focus_score") is not None:
            b = min(9, max(0, int(float(av["focus_score"]) * 10)))
        bins[rel][str(b)] += 1
        d = av.get("tail_train_degree", av.get("focus_train_degree"))
        if d is not None:
            deg_by_rel[rel].append(int(d))
            zero_deg[rel] += int(int(d) == 0)
        heads[
            row["head"][0] if isinstance(row["head"], list) else str(row["head"])
        ] += 1
    out["bin_counts_by_relation"] = {
        r: dict(sorted(c.items())) for r, c in bins.items()
    }
    out["zero_degree_golds_by_relation"] = dict(zero_deg)
    out["distinct_heads"] = len(heads)
    out["recurring_heads"] = sum(1 for v in heads.values() if v > 1)
    out["max_head_recurrence"] = max(heads.values()) if heads else 0
    out["gold_train_degree_quantiles_by_relation"] = {
        r: {
            q: float(np.quantile(v, float(q)))
            for q in ("0", "0.25", "0.5", "0.75", "1")
        }
        for r, v in deg_by_rel.items()
    }
    empties: dict = {}
    for (seed, regime), recs in records.items():
        gold_empty = sum(
            1
            for rec in recs
            for c in rec["candidates"]
            if c.get("is_gold") and not c.get("context_edges")
        )
        head_empty = sum(1 for rec in recs if not rec.get("head_context_edges"))
        empties[f"seed{seed}_{regime}"] = {
            "records": len(recs),
            "gold_block_empty": gold_empty,
            "head_block_empty": head_empty,
        }
    out["empty_blocks"] = empties
    return out


def audit_fullgraph(full_kg, query_scores: Path, B: int, seed: int) -> dict:
    rows = defaultdict(dict)
    with query_scores.open() as f:
        for r in csv.DictReader(f):
            rows[r["regime"].lower()][r["qid"]] = r
    series = ("PH_NOCTX", "NAME_NOCTX", "PH_1HOPCTX", "NAME_1HOPCTX", "ULTRA")
    out: dict = {}
    deg_cache: dict = {}
    for regime, qs in rows.items():
        out[regime] = {}
        full_deg = {}
        for q in qs:
            gold_name = q.split("|")[-1]
            gold_type = None
            # qid is head|relation|gold; the node type is not in the id, so resolve by name.
            if gold_name not in deg_cache:
                matches = [n for n in full_kg.nodes if n[0] == gold_name]
                deg_cache[gold_name] = degree(full_kg, matches[0]) if matches else None
            if deg_cache[gold_name] is not None:
                full_deg[q] = deg_cache[gold_name]

        def sp(X):
            return stats.spearmanr(X[:, 0], X[:, 1]).correlation

        for s in series:
            v = {
                q: np.array([full_deg[q], float(r[s])])
                for q, r in qs.items()
                if q in full_deg and r.get(s) not in (None, "")
            }
            t = {
                q: np.array([float(r["gold_train_degree"]), float(r[s])])
                for q, r in qs.items()
                if r.get(s) not in (None, "")
            }
            if len(v) > 3:
                e, lo, hi, n = boot(v, sp, B, seed)
                et, lot, hit, nt = boot(t, sp, B, seed)
                out[regime][s] = {
                    "rho_full_degree": {"est": e, "ci": [lo, hi], "n": n},
                    "rho_train_degree": {"est": et, "ci": [lot, hit], "n": nt},
                }
        both = {
            q: np.array([full_deg[q], float(r["gold_train_degree"])])
            for q, r in qs.items()
            if q in full_deg
        }
        if len(both) > 3:
            e, lo, hi, n = boot(both, sp, B, seed)
            out[regime]["rho_full_vs_train_degree"] = {"est": e, "ci": [lo, hi], "n": n}
        out[regime]["golds_resolved_in_full_graph"] = len(full_deg)
    return out


def _usage_numbers(usage: Any) -> dict[str, int]:
    tok = usage.get("token_usage", usage) if isinstance(usage, dict) else {}
    if not isinstance(tok, dict):
        return {}
    out = {}
    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
        if isinstance(tok.get(k), int):
            out[k] = tok[k]
    det = tok.get("completion_tokens_details", {})
    if isinstance(det, dict) and isinstance(det.get("reasoning_tokens"), int):
        out["reasoning_tokens"] = det["reasoning_tokens"]
    return out


def audit_budget(budget_runs: dict[str, str]) -> dict:
    out: dict = {}
    qids_by_budget: dict = defaultdict(lambda: defaultdict(set))
    for kc, template in sorted(budget_runs.items(), key=lambda kv: int(kv[0])):
        out[kc] = {}
        for regime in REGIMES:
            agg: dict = defaultdict(
                lambda: {
                    "rows": 0,
                    "errors": 0,
                    "invalid_json": 0,
                    "repaired": 0,
                    "prompt_tokens": [],
                    "completion_tokens": [],
                    "reasoning_tokens": [],
                }
            )
            for seed in SEEDS:
                p = Path(template.format(seed=seed, regime=regime))
                if not p.exists():
                    print(f"  note: missing {p}", file=sys.stderr)
                    continue
                for r in load_jsonl(p):
                    cond = r.get("condition", "?")
                    a = agg[cond]
                    a["rows"] += 1
                    if "error" in r:
                        a["errors"] += 1
                        a["invalid_json"] += int(r.get("error") == "invalid_json")
                        continue
                    a["repaired"] += int(bool(r.get("repaired")))
                    qids_by_budget[regime][cond].add(r["qid"])
                    for k, v in _usage_numbers(r.get("usage")).items():
                        if k in a:
                            a[k].append(v)
            out[kc][regime] = {
                cond: {
                    "rows": a["rows"],
                    "errors": a["errors"],
                    "invalid_json": a["invalid_json"],
                    "repaired": a["repaired"],
                    **{
                        f"mean_{k}": (float(np.mean(a[k])) if a[k] else None)
                        for k in (
                            "prompt_tokens",
                            "completion_tokens",
                            "reasoning_tokens",
                        )
                    },
                    **{
                        f"max_{k}": (int(np.max(a[k])) if a[k] else None)
                        for k in ("prompt_tokens", "completion_tokens")
                    },
                }
                for cond, a in agg.items()
            }
    # complete-case cohort across budgets, per regime and condition
    cohort: dict = {}
    for regime, by_cond in qids_by_budget.items():
        cohort[regime] = {}
        for cond, qs in by_cond.items():
            cohort[regime][cond] = len(qs)
    out["_qids_scored_per_regime_condition_any_budget"] = cohort
    return out


# ------------------------------------------------------------------ main
def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--kg-path", type=Path, required=True)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument(
        "--later-kg",
        action="append",
        default=[],
        help="NAME=PATH, repeatable; NAME 'full' enables the fullgraph audit",
    )
    ap.add_argument("--query-scores", type=Path, default=None)
    ap.add_argument(
        "--budget-run",
        action="append",
        default=[],
        help="KC=results-template with {seed} and {regime}, repeatable",
    )
    ap.add_argument(
        "--skip",
        default="",
        help="comma-separated subset of hard,heldout,roster,fullgraph,budget",
    )
    ap.add_argument("--max-neighbors-per-node", type=int, default=500)
    ap.add_argument("--max-visited", type=int, default=20000)
    ap.add_argument("--bootstrap-reps", type=int, default=10000)
    ap.add_argument("--bootstrap-seed", type=int, default=2301)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    if a.out_dir.exists():
        sys.exit(f"Refusing existing output directory: {a.out_dir}")
    a.out_dir.mkdir(parents=True)
    skip = {s.strip() for s in a.skip.split(",") if s.strip()}
    later_paths = dict(kv.split("=", 1) for kv in a.later_kg)
    budget_runs = dict(kv.split("=", 1) for kv in a.budget_run)

    records = bundle_records(a.bundle)
    results: dict = {
        "inputs": {
            "kg_path": str(a.kg_path),
            "bundle": str(a.bundle),
            "later_kg": later_paths,
            "budget_runs": budget_runs,
            "skip": sorted(skip),
        }
    }
    kg = load_kg(a.kg_path) if ({"hard", "heldout"} - skip) else None

    def run(name, fn):
        if name in skip:
            results[name] = "skipped"
            return
        try:
            results[name] = fn()
            print(f"  {name}: done", file=sys.stderr)
        except Exception as err:  # noqa: BLE001
            results[name] = {"error": f"{type(err).__name__}: {err}"}
            print(f"  {name}: FAILED {err}", file=sys.stderr)

    run("roster", lambda: audit_roster(a.bundle, records))
    run(
        "hard",
        lambda: audit_hard(
            kg,
            records,
            max_neighbors=a.max_neighbors_per_node,
            max_visited=a.max_visited,
        ),
    )
    later = {}
    if "heldout" not in skip or ("fullgraph" not in skip and "full" in later_paths):
        for name, path in later_paths.items():
            if name == "full" and "fullgraph" in skip and "heldout" in skip:
                continue
            later[name] = load_kg(Path(path))
    run("heldout", lambda: audit_heldout(kg, {k: v for k, v in later.items()}, records))
    if a.query_scores is not None and "full" in later:
        run(
            "fullgraph",
            lambda: audit_fullgraph(
                later["full"], a.query_scores, a.bootstrap_reps, a.bootstrap_seed
            ),
        )
    else:
        results["fullgraph"] = "skipped (needs --query-scores and --later-kg full=...)"
    if budget_runs:
        run("budget", lambda: audit_budget(budget_runs))
    else:
        results["budget"] = "skipped (no --budget-run given)"

    (a.out_dir / "pending_audits.json").write_text(
        json.dumps(results, indent=2, default=str), encoding="utf-8"
    )
    # compact per-record CSVs for the two record-level audits
    for name in ("hard", "heldout"):
        rows = (
            results.get(name, {}).get("per_record")
            if isinstance(results.get(name), dict)
            else None
        )
        if rows:
            keys = sorted({k for r in rows for k in r})
            with (a.out_dir / f"{name}_per_record.csv").open(
                "w", newline="", encoding="utf-8"
            ) as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
    print(f"wrote {a.out_dir}/pending_audits.json")


if __name__ == "__main__":
    main()
