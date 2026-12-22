"""Compute extended tie-aware cue baselines on frozen fresh candidate bundles.

``summarize_fresh_matrix.py`` reports three baselines: uniform random, stored
context count and full training degree. None of them captures head-candidate
adjacency, which is the cheapest non-relational route to the gold in a listwise
prompt: a placeholder that appears both in the head block and as a candidate can
be selected without reading any edge semantics.

This script recomputes the three published baselines as a regression check and
adds four adjacency cues:

  head_neighbor            candidate appears as an endpoint in the head block
  one_hop_overlap          size of the shared-neighbour set between the head
                           block and the candidate's own block
  two_hop_shared_neighbor  indicator form of one_hop_overlap
  head_neighbor_then_count head_neighbor, with context_count as a tiebreak

All metrics use expected reciprocal rank under uniform ordering within ties,
matching ``protocol.expected_rank_metrics``, and retain degree-zero candidates.

Read-only with respect to the bundle.

Usage
-----
python -m experiments.llm.revision.extend_fresh_baselines \
    --bundle data/outputs/revision_v2/<bundle-id> \
    --output-dir data/outputs/revision_v2/<bundle-id>_extended_baselines \
    --latex-out tables/tab_fresh_baseline_rows.tex
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from typing import Any

Node = tuple[str, str]

BASELINE_LABELS = {
    "uniform_random": "Uniform random",
    "context_count": "Stored-context count",
    "training_degree": "Training degree",
    "head_neighbor": "Head-block adjacency",
    "one_hop_overlap": "One-hop neighbour overlap",
    "two_hop_shared_neighbor": "Shared-neighbour indicator",
    "head_neighbor_then_count": "Head adjacency + count",
}

PUBLISHED = {"uniform_random", "context_count", "training_degree"}


def node_key(value: Any) -> Node:
    """Return a canonical (name, type) key for a serialized node."""
    if isinstance(value, dict):
        if "node_id" in value:
            raw = value["node_id"]
            return (str(raw[0]), str(raw[1]))
        return (str(value["name"]), str(value["type"]))
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (str(value[0]), str(value[1]))
    message = f"Cannot derive a node key from {value!r}"
    raise TypeError(message)


def endpoints(edges: list[dict[str, Any]], centre: Node) -> set[Node]:
    """Return the neighbours of ``centre`` implied by a serialized edge
    block."""
    found: set[Node] = set()
    for edge in edges:
        source = node_key(edge["source"])
        target = node_key(edge["target"])
        if source == centre:
            found.add(target)
        if target == centre:
            found.add(source)
    return found


def expected_tie_rr(scores: list[float], gold_index: int) -> float:
    """Expected reciprocal rank of the gold under uniform ordering within ties.

    For a gold with ``a`` candidates strictly ahead and ``m`` candidates tied
    with it (including itself), this is ``m**-1 * sum(1/(a+j) for j in 1..m)``,
    which is not the reciprocal of the mean tied rank.
    """
    gold = scores[gold_index]
    ahead = sum(1 for score in scores if score > gold)
    tied = sum(1 for score in scores if score == gold)
    return fmean(1.0 / rank for rank in range(ahead + 1, ahead + tied + 1))


def score_record(
    record: dict[str, Any], *, seed: int
) -> tuple[dict[str, list[float]], int]:
    """Return per-baseline candidate scores and the gold index for one
    record."""
    head = node_key(record["head"])
    head_edges = record["head_context_edges"]
    head_neighbors = endpoints(head_edges, head)
    candidates = record["candidates"]

    gold_indices = [
        index for index, candidate in enumerate(candidates) if candidate.get("is_gold")
    ]
    if len(gold_indices) != 1:
        message = f"Expected exactly one designated gold for qid={record['qid']}"
        raise ValueError(message)

    nodes = [node_key(candidate) for candidate in candidates]
    blocks = [candidate.get("context_edges", []) for candidate in candidates]
    counts = [float(len(block)) for block in blocks]
    degrees = [float(int(candidate["train_degree"])) for candidate in candidates]

    overlaps: list[float] = []
    for node, block in zip(nodes, blocks, strict=True):
        overlaps.append(float(len(head_neighbors & endpoints(block, node))))

    adjacency = [float(node in head_neighbors) for node in nodes]

    def stable_random(node: Node) -> float:
        payload = f"{seed}|{record['qid']}|{node[0]}|{node[1]}".encode()
        return float(int(hashlib.sha256(payload).hexdigest()[:12], 16))

    scores: dict[str, list[float]] = {
        # A constant score makes every candidate tied, so expected_tie_rr
        # returns the exact uniform-random expectation H_20/20.
        "uniform_random": [0.0] * len(candidates),
        "context_count": counts,
        "training_degree": degrees,
        "head_neighbor": adjacency,
        "one_hop_overlap": overlaps,
        "two_hop_shared_neighbor": [float(value > 0) for value in overlaps],
        # Lexicographic composite: adjacency dominates, count breaks ties.
        # 21 is a strict upper bound on a K_c block length in these bundles
        # only if K_c <= 20; the normaliser below keeps it general.
        "head_neighbor_then_count": [
            adj * (max(counts) + 1.0) + count
            for adj, count in zip(adjacency, counts, strict=True)
        ],
    }
    _ = stable_random  # retained for reference; uniform_random uses exact ties
    return scores, gold_indices[0]


def main() -> None:
    """Score every candidate file in a bundle and write summaries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--glob", default="candidates_seed*_*.jsonl")
    parser.add_argument("--seed", type=int, default=2301)
    parser.add_argument(
        "--latex-out",
        type=Path,
        default=None,
        help="Optional path for regenerated LaTeX baseline rows.",
    )
    args = parser.parse_args()

    paths = sorted(args.bundle.glob(args.glob))
    if not paths:
        raise SystemExit(
            f"No candidate files matching {args.glob!r} under {args.bundle}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_query: list[dict[str, Any]] = []
    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)

    for path in paths:
        # candidates_seed42_RAND.jsonl -> ("42", "RAND")
        stem = path.stem.split("_")
        seed_tag = stem[1].replace("seed", "")
        regime = stem[2].upper()
        with path.open(encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
        for record in records:
            scores, gold_index = score_record(record, seed=args.seed)
            row: dict[str, Any] = {
                "seed": seed_tag,
                "regime": regime,
                "qid": str(record["qid"]),
                "relation": str(record["relation"]),
            }
            for name, values in scores.items():
                value = expected_tie_rr(values, gold_index)
                row[name] = value
                grouped[(seed_tag, regime, name)].append(value)
            per_query.append(row)

    summary = [
        {
            "seed": seed_tag,
            "regime": regime,
            "baseline_key": name,
            "baseline": BASELINE_LABELS.get(name, name),
            "published": name in PUBLISHED,
            "n": len(values),
            "mrr": fmean(values),
        }
        for (seed_tag, regime, name), values in sorted(grouped.items())
    ]

    with (args.output_dir / "baseline_per_query.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_query[0].keys()))
        writer.writeheader()
        writer.writerows(per_query)

    (args.output_dir / "baseline_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    if args.latex_out is not None:
        order = list(BASELINE_LABELS)
        lines = ["% Tie-aware cue baselines; regenerated by extend_fresh_baselines.py."]
        for seed_tag in sorted({entry["seed"] for entry in summary}):
            for regime in ("RAND", "MIXED"):
                for name in order:
                    match = [
                        entry
                        for entry in summary
                        if entry["seed"] == seed_tag
                        and entry["regime"] == regime
                        and entry["baseline_key"] == name
                    ]
                    if not match:
                        continue
                    entry = match[0]
                    lines.append(
                        f"{seed_tag} & {regime} & {entry['baseline']} & "
                        f"{entry['n']} & {entry['mrr']:.3f} \\\\"
                    )
        args.latex_out.parent.mkdir(parents=True, exist_ok=True)
        args.latex_out.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"{'seed':>5} {'regime':>6} {'baseline':<28} {'n':>5} {'MRR':>7}")
    for entry in summary:
        flag = " " if entry["published"] else "*"
        print(
            f"{entry['seed']:>5} {entry['regime']:>6} "
            f"{entry['baseline']:<28} {entry['n']:>5} {entry['mrr']:>7.4f}{flag}"
        )
    print("\n* new baseline. Published rows should reproduce the values in Table 4:")
    print("  seed 42 RAND context_count 0.271, training_degree 0.307;")
    print("  seed 42 MIXED context_count 0.158, training_degree 0.187.")
    print("  Any mismatch means the bundle differs from the one used for the table.")


if __name__ == "__main__":
    main()
