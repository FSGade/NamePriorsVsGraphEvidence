#!/usr/bin/env python3
"""Run the standalone offline demo on the 30-query demo dataset (10 queries per relation).

Requires no language model access and no GPU: starts from the frozen candidate sets
and sanitized parsed model responses, computes heuristic baselines, the 2x2 Flash
information-access decomposition, PHALL decomposition, and the matched Flash vs ULTRA-3g
contrast with paired query-bootstrap intervals (B = 2,000 for fast desktop execution).
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np

SEEDS = (42, 43)
REGIMES = ("rand", "mixed")
REGIME_LABELS = {"rand": "RAND", "mixed": "HARD"}
CONDS = ("PH_NOCTX", "PH_1HOPCTX", "NAME_NOCTX", "NAME_1HOPCTX")


def expected_tie_rr(scores: list[float], gold_idx: int) -> float:
    gold = scores[gold_idx]
    ahead = sum(1 for s in scores if s > gold)
    tied = sum(1 for s in scores if s == gold)
    return fmean(1.0 / r for r in range(ahead + 1, ahead + tied + 1))


def load_flash_demo(data_dir: Path, prefix: str, conds: tuple[str, ...]) -> dict[str, dict[str, dict[str, float]]]:
    by_seed: dict[str, dict[str, dict[tuple[str, int], list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    for s in SEEDS:
        for reg in REGIMES:
            p = data_dir / f"{prefix}_seed{s}_{reg}.jsonl"
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if "error" in r or r.get("condition") not in conds:
                        continue
                    by_seed[reg][str(r["condition"])][(str(r["qid"]), s)].append(float(r["rr"]))
    out: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    for reg in REGIMES:
        for c in conds:
            q_map: dict[str, list[float]] = defaultdict(list)
            for (q, _s), vals in by_seed[reg][c].items():
                q_map[q].append(float(np.mean(vals)))
            for q, svals in q_map.items():
                out[reg][c][q] = float(np.mean(svals))
    return out


def load_ultra_demo(data_dir: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for reg in REGIMES:
        q_map: dict[str, list[float]] = defaultdict(list)
        for s in SEEDS:
            p = data_dir / f"ultra3g_kc5_seed{s}_{reg}.jsonl"
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    q_map[str(r["qid"])].append(float(r["rr"]))
        out[reg] = {q: float(np.mean(v)) for q, v in q_map.items()}
    return out


def compute_baselines_demo(data_dir: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for reg in REGIMES:
        vals_cnt: list[float] = []
        vals_deg: list[float] = []
        for s in SEEDS:
            p = data_dir / f"candidates_seed{s}_{reg}.jsonl"
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    cands = rec["candidates"]
                    gi = next(i for i, c in enumerate(cands) if c["is_gold"])
                    vals_cnt.append(expected_tie_rr([float(len(c["context_edges"])) for c in cands], gi))
                    vals_deg.append(expected_tie_rr([float(c["train_degree"]) for c in cands], gi))
        out[reg] = {
            "chance": sum(1.0 / k for k in range(1, 21)) / 20.0,
            "context_count": float(np.mean(vals_cnt)),
            "training_degree": float(np.mean(vals_deg)),
        }
    return out


def boot_mean(vec: np.ndarray, replicates: int, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vec), size=(replicates, len(vec)))
    reps = vec[idx].mean(axis=1)
    return float(vec.mean()), float(np.quantile(reps, 0.025)), float(np.quantile(reps, 0.975))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--replicates", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=2301)
    args = ap.parse_args()

    primary = load_flash_demo(args.data_dir, "flash_primary", CONDS)
    phall = load_flash_demo(args.data_dir, "flash_phall", ("PHALL_1HOPCTX",))
    ultra = load_ultra_demo(args.data_dir)
    baselines = compute_baselines_demo(args.data_dir)

    summary: dict[str, object] = {"n_queries_per_regime": 30, "bootstrap_seed": args.seed, "replicates": args.replicates, "regimes": {}}
    for reg in REGIMES:
        qids = sorted(primary[reg]["PH_NOCTX"])
        ph_no = np.array([primary[reg]["PH_NOCTX"][q] for q in qids])
        ph_ctx = np.array([primary[reg]["PH_1HOPCTX"][q] for q in qids])
        nm_no = np.array([primary[reg]["NAME_NOCTX"][q] for q in qids])
        nm_ctx = np.array([primary[reg]["NAME_1HOPCTX"][q] for q in qids])
        pa_ctx = np.array([phall[reg]["PHALL_1HOPCTX"][q] for q in qids])
        u_ctx = np.array([ultra[reg][q] for q in qids])

        reg_block = {
            "baselines": baselines[reg],
            "levels": {
                "PH_NOCTX": float(ph_no.mean()),
                "PH_CTX": float(ph_ctx.mean()),
                "PHALL_CTX": float(pa_ctx.mean()),
                "NAME_NOCTX": float(nm_no.mean()),
                "NAME_CTX": float(nm_ctx.mean()),
                "ULTRA_3g": float(u_ctx.mean()),
            },
            "contrasts": {},
        }
        for cname, vec in (
            ("Delta_name", nm_no - ph_no),
            ("Delta_name_ctx", nm_ctx - ph_ctx),
            ("Delta_ctx_ph", ph_ctx - ph_no),
            ("Delta_ctx_name", nm_ctx - nm_no),
            ("Interaction_DD", (nm_ctx - nm_no) - (ph_ctx - ph_no)),
            ("PHALL_minus_PH_NOCTX", pa_ctx - ph_no),
            ("Flash_PH_CTX_minus_ULTRA_3g", ph_ctx - u_ctx),
        ):
            pt, lo, hi = boot_mean(vec, args.replicates, args.seed)
            reg_block["contrasts"][cname] = {"point": round(pt, 4), "ci95": [round(lo, 4), round(hi, 4)]}
        summary["regimes"][REGIME_LABELS[reg]] = reg_block

        lbl = REGIME_LABELS[reg]
        print(f"=== {lbl} (n={len(qids)}) ===")
        for k, v in reg_block["levels"].items():
            print(f"  {k:12s}: {v:.3f}")
        for k, d in reg_block["contrasts"].items():
            print(f"  {k:28s}: {d['point']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
