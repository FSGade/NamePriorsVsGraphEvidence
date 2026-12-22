#!/usr/bin/env python3
"""Export the source-data Excel workbook (Figs 2-4, Supp. Fig. 1) from the Zenodo archive."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from openpyxl import Workbook

SEEDS = (42, 43)
REGIMES = ("rand", "mixed")
REGIME_LABELS = {"rand": "RAND", "mixed": "HARD"}
CONDS = ("PH_NOCTX", "PH_1HOPCTX", "NAME_NOCTX", "NAME_1HOPCTX")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zenodo-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path("outputs/source_data.xlsx"))
    args = ap.parse_args()

    # Reuse DataBundle loaders from make_nature_figures
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import make_nature_figures as mnf

    db = mnf.DataBundle(zenodo_dir=args.zenodo_dir, revision_root=None)
    rows = mnf._build_query_score_rows(db)
    wb = Workbook()
    ws = wb.active
    ws.title = "PerQueryScores"
    ws.append(["Regime", "Query_ID", "Relation", "Gold_train_degree", "PH_NOCTX", "PH_CTX", "NAME_NOCTX", "NAME_CTX", "ULTRA-3g"])
    for r in rows:
        ws.append([REGIME_LABELS[str(r["regime"])], r["qid"], r["relation"], r["gold_train_degree"], r["PH_NOCTX"], r["PH_1HOPCTX"], r["NAME_NOCTX"], r["NAME_1HOPCTX"], r["ULTRA"]])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    wb.save(args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
