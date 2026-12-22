#!/usr/bin/env python
"""Phase-2 contrasts: fully masked context, block-shuffle control, prompt variants,
and the ULTRA full-graph reference.

No model calls. Reads the per-shuffle Flash result files (``llm_trackb_results.jsonl``)
of the primary runs and of each new arm, plus ULTRA ``results.jsonl`` files, and
computes paired contrasts with percentile bootstraps over query identifiers.
Aggregation follows the paper: shuffles are averaged within candidate seed, seeds
within query, then the 300 query identifiers are resampled.

Templates take ``{seed}`` and ``{regime}`` (lowercase); the block-shuffle template
also takes ``{cond}`` (the condition name exactly as the launcher writes it).

Usage
-----
python -m experiments.llm.revision.phase2_contrasts \\
  --primary-template  "data/outputs/revision_v2/fresh_flash_randomprefix_kc5_seed{seed}_{regime}_slurm_20260916_01_merged/llm_trackb_results.jsonl" \\
  --phall-template    "data/outputs/revision_v2/fresh_flash_randomprefix_kc5_seed{seed}_{regime}_phall_slurm_<RUN_TAG>/llm_trackb_results.jsonl" \\
  --blockshuffle-template "data/outputs/revision_v2/fresh_flash_randomprefix_kc5_seed{seed}_{regime}_blockshuffle_{cond}_slurm_<RUN_TAG>/llm_trackb_results.jsonl" \\
  --prompt-variant-template "data/outputs/revision_v2/fresh_flash_randomprefix_kc5_seed{seed}_{regime}_prompt_neutral_slurm_<RUN_TAG>/llm_trackb_results.jsonl" \\
  --prompt-variant-name neutral \\
  --ultra-template    "data/outputs/revision_v2/fresh_ultra3g_randomprefix_kc5_seed{seed}_{regime}_slurm_20260916_01/results.jsonl" \\
  --ultra-regular-template "data/outputs/revision_v2/fresh_ultra3g_regular_seed{seed}_{regime}_slurm_<RUN_TAG>/results.jsonl" \\
  --out-dir data/outputs/revision_v2/phase2_contrasts_<RUN_TAG>

Every arm except --primary-template is optional; contrasts that need a missing arm
are skipped and listed under "skipped" in the JSON output.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


def spearman(x, y) -> float:
    """Spearman correlation from mid-ranks with an explicit Pearson formula.

    Avoids BLAS calls (``np.corrcoef``), which deadlock in some local numpy
    builds; numerically identical to scipy's spearmanr for our sizes.
    """
    rx, ry = rankdata(np.asarray(x, dtype=float)), rankdata(np.asarray(y, dtype=float))
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / den) if den > 0 else float("nan")


PRIMARY_CONDS = ("PH_NOCTX", "PH_1HOPCTX", "NAME_NOCTX", "NAME_1HOPCTX")
PHALL = "PHALL_1HOPCTX"
REGIMES = ("rand", "mixed")
SEEDS = (42, 43)
N_CAND = 20
CHANCE = sum(1.0 / k for k in range(1, N_CAND + 1)) / N_CAND
LETTERS = [chr(65 + i) for i in range(N_CAND)]


# ------------------------------------------------------------------ loading
def load_arm(template: str, *, cond_names: tuple[str, ...] | None = None) -> dict:
    """Load result rows for every (seed, regime[, cond]) cell a template
    covers."""
    rows: dict[tuple, list[dict]] = {}
    for seed in SEEDS:
        for regime in REGIMES:
            keys = (
                [(seed, regime)]
                if "{cond}" not in template
                else [(seed, regime, c) for c in (cond_names or ())]
            )
            for key in keys:
                fmt = {"seed": seed, "regime": regime}
                if len(key) == 3:
                    fmt["cond"] = key[2]
                p = Path(template.format(**fmt))
                if not p.exists():
                    print(f"  note: missing {p}; cell skipped", file=sys.stderr)
                    continue
                with p.open() as f:
                    rows[key] = [json.loads(line) for line in f if line.strip()]
    return rows


def per_query(
    rows_by_cell: dict,
    regime: str,
    cond: str,
    field: str,
    shuffles: set[int] | None = None,
) -> dict[str, float]:
    """Mean of ``field`` over shuffles within seed, then over seeds, per
    qid."""
    by_seed: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for key, rows in rows_by_cell.items():
        seed, reg = key[0], key[1]
        if reg != regime or (len(key) == 3 and key[2] != cond):
            continue
        for r in rows:
            if "error" in r or r.get("condition") != cond:
                continue
            if shuffles is not None and int(r.get("shuffle", -1)) not in shuffles:
                continue
            v = r.get(field)
            if v is None:
                continue
            by_seed[r["qid"]][seed].append(float(v))
    return {
        q: float(np.mean([np.mean(v) for v in seeds.values()]))
        for q, seeds in by_seed.items()
    }


def shuffles_present(rows_by_cell: dict, regime: str, cond: str) -> set[int]:
    out: set[int] = set()
    for key, rows in rows_by_cell.items():
        if key[1] != regime or (len(key) == 3 and key[2] != cond):
            continue
        out.update(
            int(r["shuffle"])
            for r in rows
            if r.get("condition") == cond and "shuffle" in r
        )
    return out


def load_ultra(template: str) -> dict:
    """Per-query ULTRA reciprocal rank, seeds averaged within qid, per
    regime."""
    out: dict[str, dict[str, float]] = {}
    for regime in REGIMES:
        by_q: dict[str, list[float]] = defaultdict(list)
        for seed in SEEDS:
            p = Path(template.format(seed=seed, regime=regime))
            if not p.exists():
                print(f"  note: missing {p}; cell skipped", file=sys.stderr)
                continue
            with p.open() as f:
                for line in f:
                    r = json.loads(line)
                    if (
                        r.get("record_type") not in (None, "candidate_set")
                        or "skip_reason" in r
                    ):
                        continue
                    rr = r.get("reciprocal_rank", r.get("rr_macro"))
                    if rr is None and r.get("gold_rank"):
                        rr = 1.0 / float(r["gold_rank"])
                    if rr is None:
                        continue
                    by_q[str(r["qid"])].append(float(rr))
        out[regime] = {q: float(np.mean(v)) for q, v in by_q.items()}
    return out


# ------------------------------------------------------------------ statistics
def boot(
    values: dict[str, np.ndarray | float], fn, B: int, seed: int, level: float = 0.95
):
    qids = sorted(values)
    if len(qids) < 2:
        return float("nan"), float("nan"), float("nan"), 0
    X = np.array([values[q] for q in qids], dtype=float)
    rng = np.random.default_rng(seed)
    est = float(fn(X))
    idx = rng.integers(0, len(qids), size=(B, len(qids)))
    reps = np.array([fn(X[i]) for i in idx])
    a = (1 - level) / 2
    return est, float(np.quantile(reps, a)), float(np.quantile(reps, 1 - a)), len(qids)


def paired(a: dict[str, float], b: dict[str, float], B: int, seed: int):
    """Mean of a-b over the common qids with a percentile bootstrap."""
    common = sorted(set(a) & set(b))
    return boot({q: a[q] - b[q] for q in common}, np.mean, B, seed)


def fmt(e, lo, hi, n=None, d=3):
    s = f"{e:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"
    return s if n is None else f"{s} (n={n})"


# ------------------------------------------------------------------ analyses
def corners(arms: dict, B: int, seed: int) -> dict:
    out: dict = {}
    for regime in REGIMES:
        out[regime] = {}
        cells = [("primary", c) for c in PRIMARY_CONDS] + [("phall", PHALL)]
        for arm_name, cond in cells:
            arm = arms.get(arm_name)
            if not arm:
                continue
            for field, label in (
                ("rr", "MRR"),
                ("hits@1", "H@1"),
                ("hits@3", "H@3"),
                ("hits@10", "H@10"),
            ):
                v = per_query(arm, regime, cond, field)
                if v:
                    e, lo, hi, n = boot(v, np.mean, B, seed)
                    out[regime].setdefault(cond, {})[label] = {
                        "est": e,
                        "ci": [lo, hi],
                        "n": n,
                    }
    return out


def decomposition(
    arms: dict, ultra: dict, ultra_reg: dict, B: int, seed: int
) -> tuple[dict, list[str]]:
    """Structure / neighbour-name / query-name decomposition and family
    contrasts."""
    out: dict = {}
    skipped: list[str] = []
    for regime in REGIMES:
        out[regime] = {}
        P = lambda c: per_query(arms["primary"], regime, c, "rr")  # noqa: E731
        ph_no, ph_ctx, nm_no, nm_ctx = (
            P("PH_NOCTX"),
            P("PH_1HOPCTX"),
            P("NAME_NOCTX"),
            P("NAME_1HOPCTX"),
        )
        phall = (
            per_query(arms["phall"], regime, PHALL, "rr") if arms.get("phall") else {}
        )
        defs = {
            "structure: PHALL - PH_NOCTX": (phall, ph_no),
            "neighbour names: PH_1HOPCTX - PHALL": (ph_ctx, phall),
            "all names given context: NAME_1HOPCTX - PHALL": (nm_ctx, phall),
            "context under full masking vs under names: (PHALL - PH_NOCTX) - (NAME_1HOPCTX - NAME_NOCTX)": None,
            "reference: Dctx,ph (PH_1HOPCTX - PH_NOCTX)": (ph_ctx, ph_no),
            "reference: Dname|ctx (NAME_1HOPCTX - PH_1HOPCTX)": (nm_ctx, ph_ctx),
        }
        for name, pair in defs.items():
            if pair is None:
                if not phall:
                    skipped.append(f"{regime}: {name}")
                    continue
                common = sorted(set(phall) & set(ph_no) & set(nm_ctx) & set(nm_no))
                v = {q: (phall[q] - ph_no[q]) - (nm_ctx[q] - nm_no[q]) for q in common}
                e, lo, hi, n = boot(v, np.mean, B, seed)
            else:
                a, b = pair
                if not a or not b:
                    skipped.append(f"{regime}: {name}")
                    continue
                e, lo, hi, n = paired(a, b, B, seed)
            out[regime][name] = {"est": e, "ci": [lo, hi], "n": n}
        # cross-family
        u = ultra.get(regime, {}) if ultra else {}
        ur = ultra_reg.get(regime, {}) if ultra_reg else {}
        fam = {
            "Flash PHALL - ULTRA-3g (bounded)": (phall, u),
            "Flash PH_1HOPCTX - ULTRA-3g (bounded) [Table 2 check]": (ph_ctx, u),
            "ULTRA-3g full graph - ULTRA-3g (bounded)": (ur, u),
            "Flash PHALL - ULTRA-3g full graph": (phall, ur),
            "Flash PH_1HOPCTX - ULTRA-3g full graph": (ph_ctx, ur),
        }
        for name, (a, b) in fam.items():
            if not a or not b:
                skipped.append(f"{regime}: {name}")
                continue
            e, lo, hi, n = paired(a, b, B, seed)
            out[regime][name] = {"est": e, "ci": [lo, hi], "n": n}
    return out, skipped


def block_shuffle(arms: dict, B: int, seed: int) -> tuple[dict, list[str]]:
    out: dict = {}
    skipped: list[str] = []
    ctrl = arms.get("blockshuffle")
    for regime in REGIMES:
        out[regime] = {}
        if not ctrl:
            skipped.append(f"{regime}: block-shuffle arm missing")
            continue
        ph_no = per_query(arms["primary"], regime, "PH_NOCTX", "rr")
        ph_ctx = per_query(arms["primary"], regime, "PH_1HOPCTX", "rr")
        phall = (
            per_query(arms["phall"], regime, PHALL, "rr") if arms.get("phall") else {}
        )
        sh_ph = per_query(ctrl, regime, "PH_1HOPCTX", "rr")
        sh_phall = per_query(ctrl, regime, PHALL, "rr")
        defs = {
            "shuffled PH_1HOPCTX - PH_1HOPCTX": (sh_ph, ph_ctx),
            "shuffled PH_1HOPCTX - PH_NOCTX": (sh_ph, ph_no),
            "shuffled PHALL - PHALL": (sh_phall, phall),
            "shuffled PHALL - PH_NOCTX": (sh_phall, ph_no),
        }
        for name, (a, b) in defs.items():
            if not a or not b:
                skipped.append(f"{regime}: {name}")
                continue
            e, lo, hi, n = paired(a, b, B, seed)
            out[regime][name] = {"est": e, "ci": [lo, hi], "n": n}
        for cond, v in (("PH_1HOPCTX", sh_ph), (PHALL, sh_phall)):
            if v:
                e, lo, hi, n = boot(v, np.mean, B, seed)
                out[regime][f"corner: shuffled {cond}"] = {
                    "est": e,
                    "ci": [lo, hi],
                    "n": n,
                    "minus_chance": e - CHANCE,
                }
    return out, skipped


def prompt_variant(arms: dict, name: str, B: int, seed: int) -> tuple[dict, list[str]]:
    out: dict = {}
    skipped: list[str] = []
    var = arms.get("variant")
    for regime in REGIMES:
        out[regime] = {}
        if not var:
            skipped.append(f"{regime}: prompt-variant arm missing")
            continue
        for cond in (*PRIMARY_CONDS, PHALL):
            sh = shuffles_present(var, regime, cond)
            if not sh:
                continue
            v = per_query(var, regime, cond, "rr")
            strict_arm = arms["phall"] if cond == PHALL else arms["primary"]
            s = per_query(strict_arm, regime, cond, "rr", shuffles=sh)
            if not v or not s:
                skipped.append(f"{regime}: {name} - strict for {cond}")
                continue
            e, lo, hi, n = paired(v, s, B, seed)
            ev, lov, hiv, nv = boot(v, np.mean, B, seed)
            out[regime][cond] = {
                "variant_minus_strict": {"est": e, "ci": [lo, hi], "n": n},
                "variant_corner": {"est": ev, "ci": [lov, hiv], "n": nv},
                "shuffles_matched": sorted(sh),
            }
        # the name effect under the variant, when both no-context corners exist
        nm = per_query(var, regime, "NAME_NOCTX", "rr")
        ph = per_query(var, regime, "PH_NOCTX", "rr")
        if nm and ph:
            e, lo, hi, n = paired(nm, ph, B, seed)
            out[regime]["Dname|noctx under variant"] = {
                "est": e,
                "ci": [lo, hi],
                "n": n,
            }
        nm2 = per_query(var, regime, "NAME_1HOPCTX", "rr")
        ph2 = per_query(var, regime, "PH_1HOPCTX", "rr")
        if nm2 and ph2:
            e, lo, hi, n = paired(nm2, ph2, B, seed)
            out[regime]["Dname|ctx under variant"] = {"est": e, "ci": [lo, hi], "n": n}
    return out, skipped


def position_behaviour(arms: dict) -> dict:
    """List-order behaviour for the new arms (as Table S6 does for the
    primary)."""
    out: dict = {}
    for arm_name in ("phall", "blockshuffle", "variant"):
        arm = arms.get(arm_name)
        if not arm:
            continue
        for key, rows in sorted(arm.items(), key=str):
            for cond in sorted(
                {r.get("condition") for r in rows if r.get("condition")}
            ):
                rs = [
                    r for r in rows if r.get("condition") == cond and "error" not in r
                ]
                if not rs:
                    continue
                top = Counter(r.get("pred_letter") for r in rs)
                in_order = sum(
                    1 for r in rs if (r.get("obj") or r.get("parsed_response") or {}).get("ranking") == LETTERS
                )
                gpos = [
                    LETTERS.index(r["gold_letter"]) + 1
                    for r in rs
                    if r.get("gold_letter") in LETTERS
                ]
                grank = [
                    r["gold_rank"]
                    for r in rs
                    if r.get("gold_letter") in LETTERS and "gold_rank" in r
                ]
                rho = (
                    spearman(gpos, grank)
                    if len(set(gpos)) > 1 and len(gpos) == len(grank)
                    else float("nan")
                )
                out[f"{arm_name}:{'_'.join(str(k) for k in key)}:{cond}"] = {
                    "n": len(rs),
                    "share_top_A": top.get("A", 0) / len(rs),
                    "share_rankings_in_list_order": in_order / len(rs),
                    "spearman_gold_position_vs_rank": float(rho),
                    "repaired": sum(1 for r in rs if r.get("repaired")),
                    "errors": sum(
                        1 for r in rows if r.get("condition") == cond and "error" in r
                    ),
                }
    return out


# ------------------------------------------------------------------ output
def write_outputs(res: dict, out_dir: Path) -> None:
    (out_dir / "phase2_contrasts.json").write_text(
        json.dumps(res, indent=2), encoding="utf-8"
    )
    L = [
        "# Phase-2 contrasts",
        "",
        f"Chance MRR@20 = {CHANCE:.4f}. Intervals: 95% percentile bootstrap over qids.",
        "",
    ]
    L += [
        "## Corners",
        "",
        "| Regime | Condition | MRR | H@1 | H@10 |",
        "|---|---|---|---|---|",
    ]
    for regime, d in res["corners"].items():
        for cond, m in d.items():
            cells = [
                fmt(m[k]["est"], *m[k]["ci"]) if k in m else "—"
                for k in ("MRR", "H@1", "H@10")
            ]
            L.append(f"| {regime} | {cond} | " + " | ".join(cells) + " |")
    for title, key in (
        ("Decomposition and family contrasts", "decomposition"),
        ("Block-shuffle control", "block_shuffle"),
    ):
        L += [
            "",
            f"## {title}",
            "",
            "| Regime | Contrast | Estimate [95% CI] | n |",
            "|---|---|---|---|",
        ]
        for regime, d in res[key].items():
            for name, m in d.items():
                L.append(
                    f"| {regime} | {name} | {fmt(m['est'], *m['ci'])} | {m['n']} |"
                )
    if res.get("prompt_variant"):
        L += [
            "",
            f"## Prompt variant: {res['prompt_variant_name']}",
            "",
            "| Regime | Condition | Variant corner | Variant − strict | shuffles |",
            "|---|---|---|---|---|",
        ]
        for regime, d in res["prompt_variant"].items():
            for cond, m in d.items():
                if "variant_minus_strict" in m:
                    L.append(
                        f"| {regime} | {cond} | {fmt(m['variant_corner']['est'], *m['variant_corner']['ci'])} | {fmt(m['variant_minus_strict']['est'], *m['variant_minus_strict']['ci'])} | {m['shuffles_matched']} |"
                    )
                else:
                    L.append(f"| {regime} | {cond} | {fmt(m['est'], *m['ci'])} | | |")
    L += [
        "",
        "## Position behaviour of the new arms",
        "",
        "| Cell | n | top=A | list order | ρ(pos, rank) | repaired | errors |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, v in res["position"].items():
        L.append(
            f"| {k} | {v['n']} | {v['share_top_A']:.3f} | {v['share_rankings_in_list_order']:.3f} | {v['spearman_gold_position_vs_rank']:.3f} | {v['repaired']} | {v['errors']} |"
        )
    if res["skipped"]:
        L += ["", "## Skipped (arm missing)", ""] + [f"- {s}" for s in res["skipped"]]
    (out_dir / "phase2_contrasts.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    # LaTeX rows: regime & contrast & estimate [CI] & n
    rows = [
        "% Phase-2 contrasts; generated by phase2_contrasts.py. Regime & contrast & MRR difference [95% CI] & n."
    ]
    for key in ("decomposition", "block_shuffle"):
        for regime, d in res[key].items():
            for name, m in d.items():
                if name.startswith("corner:"):
                    continue
                rows.append(
                    f"\\textsc{{{regime}}} & {name.replace('_', chr(92) + '_').replace('&', 'and')} & {m['est']:.3f} [{m['ci'][0]:.3f}, {m['ci'][1]:.3f}] & {m['n']} \\\\"
                )
    (out_dir / "tab_phase2_contrast_rows.tex").write_text(
        "\n".join(rows) + "\n", encoding="utf-8"
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--primary-template", required=True)
    ap.add_argument("--phall-template", default=None)
    ap.add_argument("--blockshuffle-template", default=None, help="may contain {cond}")
    ap.add_argument("--prompt-variant-template", default=None)
    ap.add_argument("--prompt-variant-name", default="neutral")
    ap.add_argument("--ultra-template", default=None)
    ap.add_argument("--ultra-regular-template", default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--bootstrap-reps", type=int, default=10000)
    ap.add_argument("--bootstrap-seed", type=int, default=2301)
    a = ap.parse_args()
    if a.out_dir.exists():
        sys.exit(f"Refusing existing output directory: {a.out_dir}")
    a.out_dir.mkdir(parents=True)

    arms: dict = {"primary": load_arm(a.primary_template)}
    if a.phall_template:
        arms["phall"] = load_arm(a.phall_template)
    if a.blockshuffle_template:
        arms["blockshuffle"] = load_arm(
            a.blockshuffle_template, cond_names=("PH_1HOPCTX", PHALL)
        )
    if a.prompt_variant_template:
        arms["variant"] = load_arm(a.prompt_variant_template)
    ultra = load_ultra(a.ultra_template) if a.ultra_template else {}
    ultra_reg = load_ultra(a.ultra_regular_template) if a.ultra_regular_template else {}

    B, s = a.bootstrap_reps, a.bootstrap_seed
    dec, sk1 = decomposition(arms, ultra, ultra_reg, B, s)
    bs, sk2 = block_shuffle(arms, B, s)
    pv, sk3 = (
        prompt_variant(arms, a.prompt_variant_name, B, s)
        if a.prompt_variant_template
        else ({}, [])
    )
    res = {
        "chance": CHANCE,
        "corners": corners(arms, B, s),
        "decomposition": dec,
        "block_shuffle": bs,
        "prompt_variant": pv,
        "prompt_variant_name": a.prompt_variant_name,
        "position": position_behaviour(arms),
        "skipped": sk1 + sk2 + sk3,
        "inputs": vars(a) | {"out_dir": str(a.out_dir)},
    }
    write_outputs(res, a.out_dir)
    print(
        f"wrote {a.out_dir}/phase2_contrasts.md, .json and tab_phase2_contrast_rows.tex"
    )


if __name__ == "__main__":
    main()
