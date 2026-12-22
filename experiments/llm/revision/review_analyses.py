#!/usr/bin/env python
"""Analyses requested by the review panel, computed from existing outputs.

No model calls. Reads
  * query_scores.csv from the figure bundle (per-query RR, seeds and shuffles
    already averaged, plus gold_train_degree), and
  * the four Flash llm_trackb_results.jsonl files (per-shuffle rows: gold_letter,
    pred_letter, obj.ranking, gold_rank, hits@k), and optionally
  * the ULTRA-3g results.jsonl files (candidates_scored, gold_candidate_idx).

Aggregation follows the paper: shuffles are averaged within seed, then seeds
within query; intervals are percentile bootstraps over query identifiers.

Writes review_analyses.md (human-readable) and review_analyses.json (numbers).

Usage (from the directory above ):
  python review_analyses.py \
    --query-scores data/outputs/revision_v2/fresh_paper_figures_randomprefix_ultra3g_20260921_03/query_scores.csv \
    --flash-template "data/outputs/revision_v2/fresh_flash_randomprefix_kc5_seed{seed}_{regime}_slurm_20260916_01_merged/llm_trackb_results.jsonl" \
    --ultra-template "data/outputs/revision_v2/fresh_ultra3g_randomprefix_kc5_seed{seed}_{regime}_slurm_20260916_01/results.jsonl" \
    --out-dir data/outputs/revision_v2/review_analyses_$(date +%Y%m%d)_01
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

CONDS = ("PH_NOCTX", "PH_1HOPCTX", "NAME_NOCTX", "NAME_1HOPCTX")
REGIMES = ("rand", "mixed")
SEEDS = (42, 43)
N_CAND = 20
CHANCE = sum(1.0 / k for k in range(1, N_CAND + 1)) / N_CAND  # H_20 / 20 = 0.17989…


# ---------------------------------------------------------------- bootstrap
def boot(
    values_by_q: dict[str, float] | dict[str, np.ndarray],
    fn,
    B: int,
    seed: int,
    level: float = 0.95,
):
    """Percentile bootstrap over query ids.

    values_by_q maps qid -> value or vector.
    """
    qids = sorted(values_by_q)
    if len(qids) < 2:
        return float("nan"), float("nan"), float("nan")
    X = np.array([values_by_q[q] for q in qids], dtype=float)
    rng = np.random.default_rng(seed)
    est = fn(X)
    idx = rng.integers(0, len(qids), size=(B, len(qids)))
    reps = np.array([fn(X[i]) for i in idx])
    a = (1 - level) / 2
    return float(est), float(np.quantile(reps, a)), float(np.quantile(reps, 1 - a))


def fmt(e, lo, hi, d=3):
    return f"{e:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"


# ---------------------------------------------------------------- loading
def load_query_scores(path: Path):
    by = defaultdict(dict)  # regime -> qid -> row
    with path.open() as f:
        for r in csv.DictReader(f):
            by[r["regime"].lower()][r["qid"]] = r
    return by


def load_flash(template: str):
    rows = {}
    for seed in SEEDS:
        for regime in REGIMES:
            p = Path(template.format(seed=seed, regime=regime))
            if not p.exists():
                print(f"  note: missing {p}; that cell is skipped", file=sys.stderr)
                continue
            with p.open() as f:
                rows[(seed, regime)] = [json.loads(l) for l in f if l.strip()]
    return rows


def per_query(rows_by_cell, regime, cond, field):
    """Mean of `field` over shuffles within seed, then over seeds, per qid."""
    by_seed = defaultdict(lambda: defaultdict(list))
    for (seed, reg), rows in rows_by_cell.items():
        if reg != regime:
            continue
        for r in rows:
            if r.get("condition") == cond and field in r and r[field] is not None:
                by_seed[r["qid"]][seed].append(float(r[field]))
    out = {}
    for q, seeds in by_seed.items():
        out[q] = float(np.mean([np.mean(v) for v in seeds.values()]))
    return out


# ---------------------------------------------------------------- analyses
def a_floor(qs, B, seed):
    """Corner means with intervals, and each corner's difference from
    chance."""
    out = {}
    for reg in REGIMES:
        out[reg] = {}
        for c in CONDS:
            v = {
                q: float(r[c]) for q, r in qs[reg].items() if r.get(c) not in (None, "")
            }
            if not v:
                continue
            e, lo, hi = boot(v, np.mean, B, seed)
            out[reg][c] = {
                "mrr": e,
                "ci": [lo, hi],
                "minus_chance": e - CHANCE,
                "minus_chance_ci": [lo - CHANCE, hi - CHANCE],
                "n": len(v),
            }
    return out


def a_position(flash):
    """Where the top choice lands, and whether rankings follow list order."""
    out = {}
    for (seed, reg), rows in sorted(flash.items()):
        for c in CONDS:
            rs = [r for r in rows if r.get("condition") == c]
            if not rs:
                continue
            top = Counter(r.get("pred_letter") for r in rs)
            letters = [chr(65 + i) for i in range(N_CAND)]
            obs = np.array([top.get(L, 0) for L in letters])
            chi2, p = (
                stats.chisquare(obs) if obs.sum() else (float("nan"), float("nan"))
            )
            alpha = sum(1 for r in rs if (r.get("obj") or r.get("parsed_response") or {}).get("ranking") == letters)
            gpos = [
                letters.index(r["gold_letter"]) + 1
                for r in rs
                if r.get("gold_letter") in letters
            ]
            grank = [r["gold_rank"] for r in rs if r.get("gold_letter") in letters]
            rho = (
                stats.spearmanr(gpos, grank).correlation
                if len(set(gpos)) > 1
                else float("nan")
            )
            model_mrr = float(np.mean([float(r["rr"]) for r in rs]))
            list_order_mrr = (
                float(np.mean([1.0 / p for p in gpos])) if gpos else float("nan")
            )
            out[f"seed{seed}_{reg}_{c}"] = {
                "n": len(rs),
                "share_top_A": top.get("A", 0) / len(rs),
                "model_mrr": model_mrr,
                "list_order_mrr_of_this_draw": list_order_mrr,  # what returning the list in order would score
                "top_letters": top.most_common(5),
                "chi2_uniform": float(chi2),
                "p_uniform": float(p),
                "share_rankings_in_list_order": alpha / len(rs),
                "spearman_gold_position_vs_rank": float(rho),
                "repaired": sum(1 for r in rs if r.get("repaired")),
            }
    return out


def a_hits(flash, B, seed):
    out = {}
    for reg in REGIMES:
        out[reg] = {}
        for c in CONDS:
            out[reg][c] = {}
            for k in (1, 3, 10):
                v = per_query(flash, reg, c, f"hits@{k}")
                if v:
                    e, lo, hi = boot(v, np.mean, B, seed)
                    out[reg][c][f"H@{k}"] = {"est": e, "ci": [lo, hi], "n": len(v)}
    return out


def _dd(X):  # columns PH_NOCTX, PH_1HOPCTX, NAME_NOCTX, NAME_1HOPCTX
    return float(np.mean((X[:, 3] - X[:, 2]) - (X[:, 1] - X[:, 0])))


def a_interaction_scales(flash, qs, B, seed):
    """The interaction on RR, H@1, H@10 and log mean rank; ceiling share."""
    out = {}
    for reg in REGIMES:
        out[reg] = {}
        scales = {
            "RR": {c: {q: float(r[c]) for q, r in qs[reg].items()} for c in CONDS},
            "H@1": {c: per_query(flash, reg, c, "hits@1") for c in CONDS},
            "H@10": {c: per_query(flash, reg, c, "hits@10") for c in CONDS},
            "log_rank": {
                c: {
                    q: math.log(v)
                    for q, v in per_query(flash, reg, c, "gold_rank").items()
                }
                for c in CONDS
            },
        }
        for name, d in scales.items():
            common = (
                set.intersection(*[set(d[c]) for c in CONDS])
                if all(d[c] for c in CONDS)
                else set()
            )
            if not common:
                continue
            V = {q: np.array([d[c][q] for c in CONDS]) for q in common}
            e, lo, hi = boot(V, _dd, B, seed)
            if (
                name == "log_rank"
            ):  # lower rank is better; report on the "higher is better" sign
                e, lo, hi = -e, -hi, -lo
            out[reg][name] = {"dd": e, "ci": [lo, hi], "n": len(common)}
        nn = {q: float(r["NAME_NOCTX"]) for q, r in qs[reg].items()}
        out[reg]["share_NAME_NOCTX_at_ceiling"] = (
            float(np.mean([v >= 0.999 for v in nn.values()])) if nn else None
        )
    return out


def a_equivalence(qs, margin, B, seed):
    """TOST for Delta_ctx,name: equivalent if the 90% interval lies inside +/-
    margin."""
    out = {}
    for reg in REGIMES:
        v = {
            q: float(r["NAME_1HOPCTX"]) - float(r["NAME_NOCTX"])
            for q, r in qs[reg].items()
        }
        if not v:
            continue
        e, lo, hi = boot(v, np.mean, B, seed, level=0.90)
        out[reg] = {
            "estimate": e,
            "ci90": [lo, hi],
            "margin": margin,
            "equivalent": bool(lo > -margin and hi < margin),
        }
    return out


def a_coverage(qs, B, seed):
    """Spearman of per-query RR against gold-tail training degree, with
    intervals."""

    def sp(X):
        return stats.spearmanr(X[:, 0], X[:, 1]).correlation

    out = {}
    for reg in REGIMES:
        out[reg] = {}
        rows = qs[reg]
        for c in CONDS + ("ULTRA",):
            v = {
                q: np.array([float(r["gold_train_degree"]), float(r[c])])
                for q, r in rows.items()
                if r.get(c) not in (None, "")
            }
            if len(v) > 3:
                e, lo, hi = boot(v, sp, B, seed)
                out[reg][c] = {"rho": e, "ci": [lo, hi], "n": len(v)}
        v = {
            q: np.array(
                [
                    float(r["gold_train_degree"]),
                    float(r["PH_1HOPCTX"]),
                    float(r["NAME_NOCTX"]),
                ]
            )
            for q, r in rows.items()
        }

        def diff(X):
            return (
                stats.spearmanr(X[:, 0], X[:, 1]).correlation
                - stats.spearmanr(X[:, 0], X[:, 2]).correlation
            )

        if len(v) > 3:
            e, lo, hi = boot(v, diff, B, seed)
            out[reg]["rho_PH_1HOPCTX_minus_NAME_NOCTX"] = {"diff": e, "ci": [lo, hi]}
    return out


def a_variance(flash):
    """Between-shuffle spread of RR within query, and between-seed corner
    differences."""
    out = {}
    for reg in REGIMES:
        out[reg] = {}
        for c in CONDS:
            sds, seed_means = [], {}
            for seed in SEEDS:
                rows = flash.get((seed, reg), [])
                by_q = defaultdict(list)
                for r in rows:
                    if r.get("condition") == c:
                        by_q[r["qid"]].append(float(r["rr"]))
                sds += [float(np.std(v, ddof=1)) for v in by_q.values() if len(v) > 1]
                if by_q:
                    seed_means[seed] = float(
                        np.mean([np.mean(v) for v in by_q.values()])
                    )
            out[reg][c] = {
                "mean_between_shuffle_sd": float(np.mean(sds)) if sds else None,
                "seed_means": seed_means,
                "seed_difference": (
                    seed_means.get(43, float("nan")) - seed_means.get(42, float("nan"))
                )
                if len(seed_means) == 2
                else None,
            }
    return out


def a_head_clustered(qs, B, seed):
    """The five contrasts with intervals that resample heads, not queries.

    31 heads recur across the 300 queries; a query-level bootstrap
    treats their queries as independent. Resampling whole heads shows
    how much that matters.
    """
    contrasts = {
        "d_name_noctx": lambda r: float(r["NAME_NOCTX"]) - float(r["PH_NOCTX"]),
        "d_name_ctx": lambda r: float(r["NAME_1HOPCTX"]) - float(r["PH_1HOPCTX"]),
        "d_ctx_ph": lambda r: float(r["PH_1HOPCTX"]) - float(r["PH_NOCTX"]),
        "d_ctx_name": lambda r: float(r["NAME_1HOPCTX"]) - float(r["NAME_NOCTX"]),
        "dd": lambda r: (
            (float(r["NAME_1HOPCTX"]) - float(r["NAME_NOCTX"]))
            - (float(r["PH_1HOPCTX"]) - float(r["PH_NOCTX"]))
        ),
    }
    out = {}
    rng = np.random.default_rng(seed)
    for reg in REGIMES:
        rows = qs[reg]
        if not rows:
            continue
        heads = defaultdict(list)
        for q in rows:
            heads[q.split("|")[0].strip()].append(q)
        H = sorted(heads)
        out[reg] = {"n_heads": len(H), "n_queries": len(rows)}
        for name, f in contrasts.items():
            per_head = [np.array([f(rows[q]) for q in heads[h]]) for h in H]
            est = float(np.mean(np.concatenate(per_head)))
            reps = []
            for _ in range(B):
                pick = rng.integers(0, len(H), size=len(H))
                reps.append(float(np.mean(np.concatenate([per_head[i] for i in pick]))))
            qv = {q: f(r) for q, r in rows.items()}
            _, qlo, qhi = boot(qv, np.mean, B, seed)
            lo, hi = np.quantile(reps, [0.025, 0.975])
            out[reg][name] = {
                "est": est,
                "ci_head": [float(lo), float(hi)],
                "ci_query": [qlo, qhi],
                "width_ratio": float((hi - lo) / (qhi - qlo)) if qhi > qlo else None,
            }
    return out


def a_ultra_ties(template: str | None):
    """Exact ties among ULTRA candidate scores, and where the gold sits in
    stored order."""
    if not template:
        return None
    out = {}
    for seed in SEEDS:
        for reg in REGIMES:
            p = Path(template.format(seed=seed, regime=reg))
            if not p.exists():
                continue
            gold_idx, tie_recs, rr_stored, rr_tie = Counter(), 0, [], []
            unknown = None
            with p.open() as f:
                for line in f:
                    r = json.loads(line)
                    cs = r.get("candidates_scored") or []
                    gi = r.get("gold_candidate_idx")
                    if gi is None or not cs:
                        continue
                    gold_idx[gi] += 1
                    key = next(
                        (
                            k
                            for k in (
                                "score",
                                "logit",
                                "raw_score",
                                "prob",
                                "probability",
                            )
                            if isinstance(cs[0], dict) and k in cs[0]
                        ),
                        None,
                    )
                    if key is None:
                        unknown = (
                            list(cs[0].keys())
                            if isinstance(cs[0], dict)
                            else type(cs[0]).__name__
                        )
                        continue
                    s = np.array([float(c[key]) for c in cs])
                    g = s[gi]
                    ahead, tied = int((s > g).sum()), int((s == g).sum()) - 1
                    tie_recs += tied > 0
                    rr_stored.append(
                        1.0 / (1 + int(r["gold_rank"]) - 1)
                        if r.get("gold_rank")
                        else float("nan")
                    )
                    rr_tie.append(
                        float(np.mean([1.0 / (ahead + j) for j in range(1, tied + 2)]))
                    )
            out[f"seed{seed}_{reg}"] = {
                "records": sum(gold_idx.values()),
                "gold_index_distribution": gold_idx.most_common(5),
                "records_with_gold_tied": tie_recs,
                "mrr_stored": float(np.nanmean(rr_stored)) if rr_stored else None,
                "mrr_tie_aware": float(np.mean(rr_tie)) if rr_tie else None,
                "score_field_unknown": unknown,
            }
    return out


# ---------------------------------------------------------------- report
def write_report(res, path: Path):
    L = [
        "# Review analyses",
        "",
        f"Chance MRR@20 = {CHANCE:.5f}. Intervals are 95% query bootstraps unless stated.",
        "",
    ]
    L += [
        "## Floor: corners against chance",
        "",
        "| Regime | Condition | MRR [95% CI] | minus chance [95% CI] |",
        "|---|---|---|---|",
    ]
    for reg, d in res["floor"].items():
        for c, v in d.items():
            L.append(
                f"| {reg} | {c} | {fmt(v['mrr'], *v['ci'])} | {fmt(v['minus_chance'], *v['minus_chance_ci'])} |"
            )
    L += [
        "",
        "## Position bias",
        "",
        "| Cell | share top = A | rankings in list order | ρ(gold position, rank) | χ² p (uniform top) | repaired | model MRR | list-order MRR of this draw |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k, v in res["position"].items():
        L.append(
            f"| {k} | {v['share_top_A']:.3f} | {v['share_rankings_in_list_order']:.3f} | {v['spearman_gold_position_vs_rank']:.3f} | {v['p_uniform']:.2g} | {v['repaired']} | {v['model_mrr']:.4f} | {v['list_order_mrr_of_this_draw']:.4f} |"
        )
    L += [
        "",
        "## Flash Hits@k",
        "",
        "| Regime | Condition | H@1 | H@3 | H@10 |",
        "|---|---|---|---|---|",
    ]
    for reg, d in res["hits"].items():
        for c, v in d.items():
            cells = [
                fmt(v[k]["est"], *v[k]["ci"]) if k in v else "—"
                for k in ("H@1", "H@3", "H@10")
            ]
            L.append(f"| {reg} | {c} | " + " | ".join(cells) + " |")
    L += [
        "",
        "## Interaction on other scales (ΔΔ; negative = sub-additive)",
        "",
        "| Regime | Scale | ΔΔ [95% CI] | n |",
        "|---|---|---|---|",
    ]
    for reg, d in res["interaction"].items():
        for s, v in d.items():
            if isinstance(v, dict):
                L.append(f"| {reg} | {s} | {fmt(v['dd'], *v['ci'])} | {v['n']} |")
        L.append(
            f"| {reg} | share of NAME_NOCTX queries at RR = 1 | {d.get('share_NAME_NOCTX_at_ceiling')} | |"
        )
    L += [
        "",
        "## Equivalence of Δ_ctx,name (TOST, 90% interval)",
        "",
        "| Regime | estimate | 90% CI | margin | equivalent |",
        "|---|---|---|---|---|",
    ]
    for reg, v in res["equivalence"].items():
        L.append(
            f"| {reg} | {v['estimate']:.3f} | [{v['ci90'][0]:.3f}, {v['ci90'][1]:.3f}] | ±{v['margin']} | {v['equivalent']} |"
        )
    L += [
        "",
        "## Coverage: Spearman ρ with gold-tail training degree",
        "",
        "| Regime | Series | ρ [95% CI] |",
        "|---|---|---|",
    ]
    for reg, d in res["coverage"].items():
        for c, v in d.items():
            if "rho" in v:
                L.append(f"| {reg} | {c} | {fmt(v['rho'], *v['ci'])} |")
            else:
                L.append(
                    f"| {reg} | ρ(PH_1HOPCTX) − ρ(NAME_NOCTX) | {fmt(v['diff'], *v['ci'])} |"
                )
    L += [
        "",
        "## Variance",
        "",
        "| Regime | Condition | mean between-shuffle SD of RR | seed 43 − seed 42 |",
        "|---|---|---|---|",
    ]
    for reg, d in res["variance"].items():
        for c, v in d.items():
            sd = (
                f"{v['mean_between_shuffle_sd']:.3f}"
                if v["mean_between_shuffle_sd"] is not None
                else "—"
            )
            dd = (
                f"{v['seed_difference']:+.3f}"
                if v["seed_difference"] is not None
                else "—"
            )
            L.append(f"| {reg} | {c} | {sd} | {dd} |")
    if res.get("head_clustered"):
        L += [
            "",
            "## Head-clustered intervals (31 heads recur)",
            "",
            "| Regime | Contrast | estimate | query-level 95% CI | head-level 95% CI | width ratio |",
            "|---|---|---|---|---|---|",
        ]
        for reg, d in res["head_clustered"].items():
            for k, v in d.items():
                if isinstance(v, dict):
                    L.append(
                        f"| {reg} | {k} | {v['est']:.3f} | [{v['ci_query'][0]:.3f}, {v['ci_query'][1]:.3f}] | [{v['ci_head'][0]:.3f}, {v['ci_head'][1]:.3f}] | {v['width_ratio']:.2f} |"
                    )
    if res.get("ultra_ties"):
        L += [
            "",
            "## ULTRA-3g ties",
            "",
            "| Cell | records | gold tied | stored MRR | tie-aware MRR | gold index (top 5) |",
            "|---|---|---|---|---|---|",
        ]
        for k, v in res["ultra_ties"].items():
            if v.get("score_field_unknown"):
                L.append(
                    f"| {k} | {v['records']} | score field not found: {v['score_field_unknown']} | | | {v['gold_index_distribution']} |"
                )
            else:
                L.append(
                    f"| {k} | {v['records']} | {v['records_with_gold_tied']} | {v['mrr_stored']:.4f} | {v['mrr_tie_aware']:.4f} | {v['gold_index_distribution']} |"
                )
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--query-scores", type=Path, required=True)
    ap.add_argument("--flash-template", required=True)
    ap.add_argument("--ultra-template", default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--margin",
        type=float,
        default=0.05,
        help="Equivalence margin (revision_config.yaml)",
    )
    ap.add_argument("--bootstrap-reps", type=int, default=10000)
    ap.add_argument("--bootstrap-seed", type=int, default=2301)
    a = ap.parse_args()
    if a.out_dir.exists():
        sys.exit(f"Refusing existing output directory: {a.out_dir}")
    a.out_dir.mkdir(parents=True)
    qs = load_query_scores(a.query_scores)
    fl = load_flash(a.flash_template)
    B, s = a.bootstrap_reps, a.bootstrap_seed
    res = {
        "chance": CHANCE,
        "floor": a_floor(qs, B, s),
        "position": a_position(fl),
        "hits": a_hits(fl, B, s),
        "interaction": a_interaction_scales(fl, qs, B, s),
        "equivalence": a_equivalence(qs, a.margin, B, s),
        "coverage": a_coverage(qs, B, s),
        "variance": a_variance(fl),
        "head_clustered": a_head_clustered(qs, B, s),
        "ultra_ties": a_ultra_ties(a.ultra_template),
        "inputs": {
            "query_scores": str(a.query_scores),
            "flash_template": a.flash_template,
            "ultra_template": a.ultra_template,
            "bootstrap": [B, s],
            "margin": a.margin,
        },
    }
    (a.out_dir / "review_analyses.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8"
    )
    write_report(res, a.out_dir / "review_analyses.md")
    print(f"wrote {a.out_dir}/review_analyses.md and .json")


if __name__ == "__main__":
    main()
