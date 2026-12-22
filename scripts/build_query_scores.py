#!/usr/bin/env python3
"""Write query_scores.csv (one row per query and regime) from the derived-data deposit."""
import argparse, csv, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures"))
import make_nature_figures as mnf

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--zenodo-dir", type=Path, required=True)
ap.add_argument("--output", type=Path, default=Path("outputs/query_scores.csv"))
a = ap.parse_args()
rows = mnf._build_query_score_rows(mnf.DataBundle(zenodo_dir=a.zenodo_dir, revision_root=None))
a.output.parent.mkdir(parents=True, exist_ok=True)
with a.output.open("w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"Wrote {a.output} ({len(rows)} rows)")
