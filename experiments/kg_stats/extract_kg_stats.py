#!/usr/bin/env python
"""Extract summary statistics for BioMedKGs pickle knowledge graphs.

For each ``*.pkl`` knowledge graph under the BioMedKGs root, this script loads
the graph via :meth:`KnowledgeGraph.import_graph` and records the node/edge
counts together with the node-type and relation-type schemas (mirroring the
information printed by :func:`knowledge_graph.utils.stats.print_kg_stats`).

Two artefacts are produced:

* a tidy CSV with one row per KG (counts only), and
* a JSON sidecar holding the full node-type and edge-type distributions per KG
  (used to build the schema table).

The run is *resumable*: pickles already present in the output CSV are skipped,
and results are flushed after every graph so that a long run over the large
(multi-GB) iKraph pickles can be interrupted and restarted safely. Pickles are
processed smallest-first so the cheap graphs are available quickly.

Run from the repository root, e.g.::

    python experiments/kg_stats/extract_kg_stats.py \
        --root data/inputs/BioMedKGs \
        --out-csv data/kg_stats/kg_stats.csv \
        --out-schema-json data/kg_stats/kg_schema.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

from knowledge_graph.core.graph import KnowledgeGraph

CSV_FIELDS = [
    "kg_family",
    "kg_name",
    "rel_path",
    "size_mb",
    "n_nodes",
    "n_edges",
    "n_node_types",
    "n_edge_types",
    "load_seconds",
]


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("data/inputs/BioMedKGs"),
        help="Directory containing the BioMedKGs pickle files.",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("data/kg_stats/kg_stats.csv"),
        help="Output CSV path (one row per KG, counts only).",
    )
    parser.add_argument(
        "--out-schema-json",
        type=Path,
        default=Path("data/kg_stats/kg_schema.json"),
        help="Output JSON path holding per-KG node/edge type distributions.",
    )
    parser.add_argument(
        "--glob",
        default="**/*.pkl",
        help="Glob (relative to --root) selecting which pickles to process.",
    )
    parser.add_argument(
        "--max-size-mb",
        type=float,
        default=None,
        help="Skip pickles larger than this size (MB). Default: no limit.",
    )
    return parser.parse_args()


def load_done(out_csv: Path) -> set[str]:
    """Return the set of ``rel_path`` values already present in ``out_csv``."""
    if not out_csv.exists():
        return set()
    with out_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return {row["rel_path"] for row in reader}


def load_schema(out_json: Path) -> dict[str, dict[str, object]]:
    """Load the existing schema JSON, or return an empty mapping."""
    if not out_json.exists():
        return {}
    with out_json.open(encoding="utf-8") as handle:
        data: dict[str, dict[str, object]] = json.load(handle)
    return data


def compute_stats(graph: KnowledgeGraph) -> tuple[dict[str, int], dict[str, int]]:
    """Return (node_type_counts, edge_type_counts) for ``graph``.

    The counts are ordered most-common first to ease downstream table
    building.
    """
    node_types: Counter[str] = Counter(node.type for node in graph.nodes())
    edge_types: Counter[str] = Counter(
        str(data.get("type")) for _, _, data in graph.edges(data=True)
    )
    return dict(node_types.most_common()), dict(edge_types.most_common())


def main() -> int:
    """Process all matching pickles and write the stats CSV + schema JSON."""
    args = parse_args()
    root: Path = args.root
    if not root.is_dir():
        print(f"error: root does not exist: {root}", file=sys.stderr)
        return 1

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    args.out_schema_json.parent.mkdir(parents=True, exist_ok=True)

    pickles = sorted(root.glob(args.glob), key=lambda p: p.stat().st_size)
    if args.max_size_mb is not None:
        limit = args.max_size_mb * 1024 * 1024
        pickles = [p for p in pickles if p.stat().st_size <= limit]

    done = load_done(args.out_csv)
    schema = load_schema(args.out_schema_json)

    write_header = not args.out_csv.exists()
    csv_handle = args.out_csv.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_handle, fieldnames=CSV_FIELDS)
    if write_header:
        writer.writeheader()
        csv_handle.flush()

    total = len(pickles)
    for idx, path in enumerate(pickles, start=1):
        rel_path = str(path.relative_to(root))
        size_mb = path.stat().st_size / (1024 * 1024)
        if rel_path in done:
            print(f"[{idx}/{total}] skip (done): {rel_path}")
            continue

        print(f"[{idx}/{total}] loading {rel_path} ({size_mb:.1f} MB) ...", flush=True)
        start = time.perf_counter()
        try:
            graph = KnowledgeGraph.import_graph(str(path))
        except (OSError, ValueError, EOFError) as err:
            print(f"  FAILED to load {rel_path}: {err}", file=sys.stderr)
            continue
        node_types, edge_types = compute_stats(graph)
        elapsed = time.perf_counter() - start

        family = path.relative_to(root).parts[0]
        kg_name = path.stem
        row = {
            "kg_family": family,
            "kg_name": kg_name,
            "rel_path": rel_path,
            "size_mb": round(size_mb, 1),
            "n_nodes": graph.number_of_nodes(),
            "n_edges": graph.number_of_edges(),
            "n_node_types": len(node_types),
            "n_edge_types": len(edge_types),
            "load_seconds": round(elapsed, 1),
        }
        writer.writerow(row)
        csv_handle.flush()

        schema[rel_path] = {
            "kg_family": family,
            "kg_name": kg_name,
            "node_types": node_types,
            "edge_types": edge_types,
        }
        with args.out_schema_json.open("w", encoding="utf-8") as handle:
            json.dump(schema, handle, indent=2, sort_keys=True)

        # Release memory before the next (possibly multi-GB) graph.
        del graph
        print(
            f"  done: {row['n_nodes']:,} nodes, {row['n_edges']:,} edges, "
            f"{row['n_node_types']} node types, {row['n_edge_types']} edge types "
            f"({elapsed:.1f}s)",
            flush=True,
        )

    csv_handle.close()
    print(f"\nWrote {args.out_csv} and {args.out_schema_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
