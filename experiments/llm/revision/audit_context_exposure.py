"""Audit residual head-candidate exposure in frozen fresh candidate bundles.

The bundle generator masks exactly one edge family: the forward query edge
``(h, r, c)`` for every candidate ``c``. It does not mask

  * the reverse edge ``(c, r, h)`` under the same relation,
  * edges between ``h`` and ``c`` under any other relation, in either direction,
  * the appearance of ``c`` as an endpoint anywhere in the head's own block.

Each of those is a channel through which a candidate's context block, or the
head block, can identify the gold without any relational inference. This script
counts them, separately for gold and non-gold candidates, so the asymmetry that
would constitute leakage is visible.

Read-only. Writes a JSON report and a CSV summary to --output-dir; never
modifies the bundle.

Usage
-----
python -m experiments.llm.revision.audit_context_exposure \
    --bundle data/outputs/revision_v2/<bundle-id> \
    --output-dir data/outputs/revision_v2/<bundle-id>_exposure_audit
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

Node = tuple[str, str]
Triple = tuple[Node, str, Node]


def node_key(value: Any) -> Node:
    """Return a canonical (name, type) key for a serialized node or raw
    pair."""
    if isinstance(value, dict):
        if "node_id" in value:
            raw = value["node_id"]
            return (str(raw[0]), str(raw[1]))
        return (str(value["name"]), str(value["type"]))
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (str(value[0]), str(value[1]))
    message = f"Cannot derive a node key from {value!r}"
    raise TypeError(message)


def edge_triple(edge: dict[str, Any]) -> Triple:
    """Return the directed (source, relation, target) triple of a context
    edge."""
    return (node_key(edge["source"]), str(edge["relation"]), node_key(edge["target"]))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a JSONL file into a list of records."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def classify_record(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one exposure row per candidate in the record."""
    head = node_key(record["head"])
    relation = str(record["relation"])
    head_edges = [edge_triple(edge) for edge in record["head_context_edges"]]
    head_endpoints: set[Node] = set()
    for source, _rel, target in head_edges:
        head_endpoints.add(source)
        head_endpoints.add(target)

    rows: list[dict[str, Any]] = []
    for candidate in record["candidates"]:
        node = node_key(candidate)
        block = [edge_triple(edge) for edge in candidate.get("context_edges", [])]
        combined = block + head_edges

        forward = any(s == head and r == relation and t == node for s, r, t in combined)
        reverse = any(s == node and r == relation and t == head for s, r, t in combined)
        other_rel = any(
            r != relation and {s, t} == {head, node} for s, r, t in combined
        )
        in_head_block = node in head_endpoints

        rows.append(
            {
                "qid": str(record["qid"]),
                "regime": str(record["regime"]),
                "relation": relation,
                "candidate": "|".join(node),
                "is_gold": bool(candidate.get("is_gold", False)),
                "block_size": len(block),
                "train_degree": int(candidate.get("train_degree", -1)),
                # Should be zero everywhere: the generator masks this family.
                "exposure_forward_query_edge": forward,
                # Not masked by the generator.
                "exposure_reverse_query_edge": reverse,
                "exposure_other_relation_link": other_rel,
                # Not an exposure by itself, but the cue a head-adjacency
                # baseline exploits; reported so its prevalence is on record.
                "appears_in_head_block": in_head_block,
            }
        )
    return rows


EXPOSURE_FIELDS = (
    "exposure_forward_query_edge",
    "exposure_reverse_query_edge",
    "exposure_other_relation_link",
    "appears_in_head_block",
)


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate exposure rates by regime, relation and gold status."""
    buckets: dict[tuple[str, str, bool], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[(row["regime"], row["relation"], row["is_gold"])].append(row)
        buckets[(row["regime"], "ALL", row["is_gold"])].append(row)

    output: list[dict[str, Any]] = []
    for (regime, relation, is_gold), group in sorted(
        buckets.items(), key=lambda item: (item[0][0], item[0][1], not item[0][2])
    ):
        entry: dict[str, Any] = {
            "regime": regime,
            "relation": relation,
            "role": "gold" if is_gold else "distractor",
            "n_candidates": len(group),
        }
        for field in EXPOSURE_FIELDS:
            hits = sum(bool(row[field]) for row in group)
            entry[f"{field}_n"] = hits
            entry[f"{field}_rate"] = hits / len(group) if group else 0.0
        output.append(entry)
    return output


def affected_queries(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Count queries in which the gold, and only the gold, is exposed."""
    by_query: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_query[(row["regime"], row["qid"])].append(row)

    counts: Counter[str] = Counter()
    gold_only: list[dict[str, str]] = []
    for (regime, qid), group in by_query.items():
        gold = [row for row in group if row["is_gold"]]
        others = [row for row in group if not row["is_gold"]]
        for field in ("exposure_reverse_query_edge", "exposure_other_relation_link"):
            gold_hit = any(row[field] for row in gold)
            other_hits = sum(bool(row[field]) for row in others)
            if gold_hit:
                counts[f"{field}__gold_exposed"] += 1
            if gold_hit and other_hits == 0:
                counts[f"{field}__gold_only"] += 1
                gold_only.append({"regime": regime, "qid": qid, "channel": field})
    return {"counts": dict(counts), "gold_only_records": gold_only}


def main() -> None:
    """Audit every candidate JSONL in a bundle and write the report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--glob", default="candidates_seed*_*.jsonl", help="Candidate file pattern."
    )
    args = parser.parse_args()

    paths = sorted(args.bundle.glob(args.glob))
    if not paths:
        message = f"No candidate files matching {args.glob!r} under {args.bundle}"
        raise SystemExit(message)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"bundle": str(args.bundle), "files": {}}
    all_rows: list[dict[str, Any]] = []

    for path in paths:
        rows: list[dict[str, Any]] = []
        for record in load_jsonl(path):
            rows.extend(classify_record(record))
        for row in rows:
            row["source_file"] = path.name
        all_rows.extend(rows)
        report["files"][path.name] = {
            "n_records": len({row["qid"] for row in rows}),
            "n_candidates": len(rows),
            "summary": summarize(rows),
            "affected_queries": affected_queries(rows),
        }

    report["overall"] = {
        "n_candidates": len(all_rows),
        "summary": summarize(all_rows),
        "affected_queries": affected_queries(all_rows),
    }

    (args.output_dir / "exposure_audit.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    fieldnames = list(all_rows[0].keys())
    with (args.output_dir / "exposure_rows.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    forward = sum(bool(row["exposure_forward_query_edge"]) for row in all_rows)
    reverse = sum(bool(row["exposure_reverse_query_edge"]) for row in all_rows)
    other = sum(bool(row["exposure_other_relation_link"]) for row in all_rows)
    print(f"candidates audited      : {len(all_rows)}")
    print(f"forward query edge      : {forward}  (expected 0)")
    print(f"reverse query edge      : {reverse}")
    print(f"other-relation h--c link: {other}")
    print(f"report                  : {args.output_dir / 'exposure_audit.json'}")
    if forward:
        print(
            "WARNING: forward query edges present; the masking invariant is violated."
        )


if __name__ == "__main__":
    main()
