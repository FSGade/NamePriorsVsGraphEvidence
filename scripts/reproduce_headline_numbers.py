#!/usr/bin/env python3
"""Reproduce all manuscript headline numbers, contrasts, TOST P values and ratios from the Zenodo archive."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SEEDS = (42, 43)
REGIMES = ("rand", "mixed")
REGIME_LABELS = {"rand": "RAND", "mixed": "HARD"}
CONDS = ("PH_NOCTX", "PH_1HOPCTX", "NAME_NOCTX", "NAME_1HOPCTX")


def load_flash(zenodo_dir: Path, subdir: str, prefix: str, conds: tuple[str, ...], seeds: tuple[int, ...] = SEEDS) -> dict[tuple[str, str, str], float]:
    by_seed: dict[tuple[str, str, str, int], list[float]] = defaultdict(list)
    for s in seeds:
        for reg in REGIMES:
            p = zenodo_dir / "flash_parsed_responses" / subdir / f"{prefix}seed{s}_{reg}.jsonl"
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if "error" in r or r.get("condition") not in conds:
                        continue
                    by_seed[(reg, str(r["condition"]), str(r["qid"]), s)].append(float(r["rr"]))
    q_map: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    for (reg, c, q, _s), vals in by_seed.items():
        if len(vals) == 3:
            q_map[(reg, c, q)].append(float(np.mean(vals)))
    return {k: float(np.mean(v)) for k, v in q_map.items() if len(v) == len(seeds)}


def load_ultra(zenodo_dir: Path, subdir: str, prefix: str = "") -> dict[tuple[str, str], float]:
    q_map: dict[tuple[str, str], list[float]] = defaultdict(list)
    for s in SEEDS:
        for reg in REGIMES:
            p = zenodo_dir / "graph_and_kge_outputs" / subdir / f"{prefix}seed{s}_{reg}.jsonl"
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if not r.get("skipped") and "rr" in r:
                        q_map[(reg, str(r["qid"]))].append(float(r["rr"]))
    return {k: float(np.mean(v)) for k, v in q_map.items() if len(v) == len(SEEDS)}


def boot_ci(vec: np.ndarray, *, seed: int = 2301, replicates: int = 10000) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vec), size=(replicates, len(vec)))
    reps = vec[idx].mean(axis=1)
    return float(vec.mean()), float(np.quantile(reps, 0.025)), float(np.quantile(reps, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zenodo-dir", type=Path, required=True, help="Path to unpacked Zenodo derived-data archive")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=2301)
    ap.add_argument("--replicates", type=int, default=10000)
    args = ap.parse_args()

    prim = load_flash(args.zenodo_dir, "primary_kc5", "", CONDS)
    phall = load_flash(args.zenodo_dir, "controls", "phall_kc5_", ("PHALL_1HOPCTX",))
    ultra5 = load_ultra(args.zenodo_dir, "ultra3g_kc_sweep", "kc5_")

    out: dict[str, object] = {"bootstrap_seed": args.seed, "replicates": args.replicates, "regimes": {}}
    for reg in REGIMES:
        lbl = REGIME_LABELS[reg]
        qids = sorted(q for (r, c, q) in prim if r == reg and c == "PH_NOCTX")
        ph_no = np.array([prim[(reg, "PH_NOCTX", q)] for q in qids])
        ph_ctx = np.array([prim[(reg, "PH_1HOPCTX", q)] for q in qids])
        nm_no = np.array([prim[(reg, "NAME_NOCTX", q)] for q in qids])
        nm_ctx = np.array([prim[(reg, "NAME_1HOPCTX", q)] for q in qids])
        pa_ctx = np.array([phall[(reg, "PHALL_1HOPCTX", q)] for q in qids])
        u5 = np.array([ultra5[(reg, q)] for q in qids])

        # TOST on Delta_ctx,name
        d_ctx_name = nm_ctx - nm_no
        rng = np.random.default_rng(args.seed)
        idx = rng.integers(0, len(qids), size=(args.replicates, len(qids)))
        reps_dcn = d_ctx_name[idx].mean(axis=1)
        p_lo = (1 + int(np.sum(reps_dcn <= -0.05))) / (args.replicates + 1)
        p_hi = (1 + int(np.sum(reps_dcn >= 0.05))) / (args.replicates + 1)
        p_tost = max(p_lo, p_hi)

        # Ratios inside each replicate
        X = np.column_stack([ph_no, ph_ctx, nm_no, nm_ctx, pa_ctx])
        rng_r = np.random.default_rng(args.seed)
        idx_r = rng_r.integers(0, len(qids), size=(args.replicates, len(qids)))
        rm = X[idx_r].mean(axis=1)
        dn_r = rm[:, 2] - rm[:, 0]
        dnc_r = rm[:, 3] - rm[:, 1]
        dcp_r = rm[:, 1] - rm[:, 0]
        dpa_r = rm[:, 4] - rm[:, 0]

        absorb_pt = 1.0 - float((nm_ctx - ph_ctx).mean() / (nm_no - ph_no).mean())
        absorb_ci = [float(x) for x in np.quantile(1.0 - dnc_r / dn_r, [0.025, 0.975])]
        factor_pt = float((nm_no - ph_no).mean() / (nm_ctx - ph_ctx).mean())
        factor_ci = [float(x) for x in np.quantile(dn_r / dnc_r, [0.025, 0.975])]
        retain_pt = float((pa_ctx - ph_no).mean() / (ph_ctx - ph_no).mean())
        retain_ci = [float(x) for x in np.quantile(dpa_r / dcp_r, [0.025, 0.975])]

        block = {
            "n_queries": len(qids),
            "corners": {
                "PH_NOCTX": round(float(ph_no.mean()), 3),
                "PH_CTX": round(float(ph_ctx.mean()), 3),
                "PHALL_CTX": round(float(pa_ctx.mean()), 3),
                "NAME_NOCTX": round(float(nm_no.mean()), 3),
                "NAME_CTX": round(float(nm_ctx.mean()), 3),
                "ULTRA_3g": round(float(u5.mean()), 3),
            },
            "contrasts": {
                k: {"point": round(pt, 3), "ci95": [round(lo, 3), round(hi, 3)]}
                for k, (pt, lo, hi) in {
                    "Delta_name": boot_ci(nm_no - ph_no, seed=args.seed, replicates=args.replicates),
                    "Delta_name_ctx": boot_ci(nm_ctx - ph_ctx, seed=args.seed, replicates=args.replicates),
                    "Delta_ctx_ph": boot_ci(ph_ctx - ph_no, seed=args.seed, replicates=args.replicates),
                    "Delta_ctx_name": boot_ci(nm_ctx - nm_no, seed=args.seed, replicates=args.replicates),
                    "Interaction_DD": boot_ci((nm_ctx - nm_no) - (ph_ctx - ph_no), seed=args.seed, replicates=args.replicates),
                    "Flash_PH_CTX_minus_ULTRA_3g": boot_ci(ph_ctx - u5, seed=args.seed, replicates=args.replicates),
                    "Flash_PHALL_CTX_minus_ULTRA_3g": boot_ci(pa_ctx - u5, seed=args.seed, replicates=args.replicates),
                }.items()
            },
            "tost_p_value": round(p_tost, 3),
            "ratios": {
                "absorb_pct": {"point": round(100 * absorb_pt), "ci95": [round(100 * absorb_ci[0]), round(100 * absorb_ci[1])]},
                "understatement_factor": {"point": round(factor_pt, 1), "ci95": [round(factor_ci[0], 1), round(factor_ci[1], 1)]},
                "retain_pct": {"point": round(100 * retain_pt), "ci95": [round(100 * retain_ci[0]), round(100 * retain_ci[1])]},
            },
        }
        out["regimes"][lbl] = block
        print(f"=== {lbl} (n={len(qids)}) ===")
        print("  Corners:", block["corners"])
        for k, v in block["contrasts"].items():
            print(f"  {k:32s}: {v['point']:+.3f} {v['ci95']}")
        print(f"  TOST P-value: {block['tost_p_value']:.3f}")
        print("  Ratios:", block["ratios"])

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
