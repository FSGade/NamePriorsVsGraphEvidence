#!/usr/bin/env python
r"""Generate the iKraph KG overview and schema LaTeX table fragments.

Reads the stats CSV and schema JSON produced by ``extract_kg_stats.py`` and
emits two ready-to-``\\input`` ``tabular`` body fragments for the paper:

* ``tab_kg_overview_rows.tex`` -- one row per evaluated iKraph snapshot
  (nodes, relation types, triples, sources, benchmark role); and
* ``tab_kg_schema_rows.tex`` -- the iKraph entity- and relation-type schema
  (shared across all iKraph snapshots), with the three evaluated relations
  emphasised.

Following the repository convention, each fragment ends with ``\\botrule`` so
the enclosing ``table*`` environment goes straight from ``\\input`` to
``\\end{tabular}``.

Run from the repository root::

    python experiments/kg_stats/generate_kg_tables.py \
        --stats-csv data/kg_stats/kg_stats.csv \
        --schema-json data/kg_stats/kg_schema.json \
        --out-dir outputs/tables
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import cast

# Evaluated iKraph snapshots, in display order: rel_path -> (label, snapshot,
# sources, benchmark role). Numbers are filled from the stats CSV; the three
# descriptive columns are curated.
IKRAPH_ROWS: list[tuple[str, str, str, str, str]] = [
    (
        "ikraph/ikraph_human_granular_with_data.pkl",
        "iKraph (full)",
        "all years",
        "PubMed-derived (BioKDE)",
        "Full transductive graph",
    ),
    (
        "ikraph/ikraph_human_granular_with_data_temporal-2000.pkl",
        "iKraph temporal-2000",
        "cutoff 2000",
        "PubMed-derived (BioKDE)",
        "Temporal transductive benchmark (primary)",
    ),
    (
        "ikraph/ikraph_human_granular_with_data_temporal-2010.pkl",
        "iKraph temporal-2010",
        "cutoff 2010",
        "PubMed-derived (BioKDE)",
        "Temporal transductive benchmark",
    ),
    (
        "ikraph/ikraph_human_granular_with_data_temporal-2020.pkl",
        "iKraph temporal-2020",
        "cutoff 2020",
        "PubMed-derived (BioKDE)",
        "Temporal transductive benchmark",
    ),
    (
        "ikraph/ikraph_human_granular_with_data_random.pkl",
        "iKraph random",
        "random split",
        "PubMed-derived (BioKDE)",
        "Random-split baseline",
    ),
]

# Snapshot whose schema represents all iKraph variants (shared schema).
SCHEMA_KEY = "ikraph/ikraph_human_granular_with_data_temporal-2000.pkl"

# Relations evaluated in Track A / Track B (emphasised in the schema table).
EVALUATED_RELATIONS = {"Biomarker_Disease", "Suppression", "Target_Disease"}


def latex_escape(text: str) -> str:
    """Escape LaTeX-special characters in a type/identifier string."""
    return text.replace("\\", r"\textbackslash{}").replace("_", r"\_")


def fmt_int(value: int) -> str:
    """Format an integer with comma thousands separators."""
    return f"{value:,}"


def load_stats(stats_csv: Path) -> dict[str, dict[str, str]]:
    """Return ``rel_path -> row`` mapping from the stats CSV."""
    with stats_csv.open(newline="", encoding="utf-8") as handle:
        return {row["rel_path"]: row for row in csv.DictReader(handle)}


def build_overview_rows(stats: dict[str, dict[str, str]]) -> list[str]:
    """Build the overview ``tabular`` body rows for the iKraph snapshots."""
    rows: list[str] = []
    for rel_path, label, snapshot, sources, role in IKRAPH_ROWS:
        if rel_path not in stats:
            msg = f"missing stats for {rel_path}; run extract_kg_stats.py first"
            raise SystemExit(msg)
        rec = stats[rel_path]
        nodes = fmt_int(int(rec["n_nodes"]))
        relations = rec["n_edge_types"]
        triples = fmt_int(int(rec["n_edges"]))
        rows.append(
            f"{label} & {snapshot} & {nodes} & {relations} & {triples} & "
            f"{sources} & {role} \\\\",
        )
    rows.append(r"\botrule")
    return rows


def build_schema_rows(schema: dict[str, dict[str, object]]) -> list[str]:
    """Build the schema ``tabular`` body rows for the iKraph type system."""
    if SCHEMA_KEY not in schema:
        msg = f"missing schema for {SCHEMA_KEY}; run extract_kg_stats.py first"
        raise SystemExit(msg)
    entry = schema[SCHEMA_KEY]
    node_types = list(cast("dict[str, int]", entry["node_types"]).keys())
    edge_types = list(cast("dict[str, int]", entry["edge_types"]).keys())

    entity_members = ", ".join(latex_escape(t) for t in node_types)
    relation_members = ", ".join(
        rf"\textbf{{{latex_escape(t)}}}"
        if t in EVALUATED_RELATIONS
        else latex_escape(t)
        for t in edge_types
    )
    return [
        f"Entity types & {len(node_types)} & {entity_members} \\\\",
        r"\midrule",
        f"Relation types & {len(edge_types)} & {relation_members} \\\\",
        r"\botrule",
    ]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stats-csv",
        type=Path,
        default=Path("data/kg_stats/kg_stats.csv"),
    )
    parser.add_argument(
        "--schema-json",
        type=Path,
        default=Path("data/kg_stats/kg_schema.json"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/tables"),
    )
    return parser.parse_args()


def main() -> int:
    """Generate and write both LaTeX fragments."""
    args = parse_args()
    stats = load_stats(args.stats_csv)
    with args.schema_json.open(encoding="utf-8") as handle:
        schema: dict[str, dict[str, object]] = json.load(handle)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    overview = build_overview_rows(stats)
    schema_rows = build_schema_rows(schema)

    overview_path = args.out_dir / "tab_kg_overview_rows.tex"
    schema_path = args.out_dir / "tab_kg_schema_rows.tex"
    overview_path.write_text("\n".join(overview) + "\n", encoding="utf-8")
    schema_path.write_text("\n".join(schema_rows) + "\n", encoding="utf-8")

    print(f"Wrote {overview_path}")
    print("\n".join(overview))
    print(f"\nWrote {schema_path}")
    print("\n".join(schema_rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
