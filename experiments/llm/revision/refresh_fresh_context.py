"""Refresh context budgets while preserving frozen query and candidate sets."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from knowledge_graph import KnowledgeGraph

from experiments.llm.revision.prepare_fresh_bundle import (
    context_edges,
    hash_file,
    stable_key,
    training_edges,
    validate_record,
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load JSON objects from a JSONL file."""
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def refresh_record(
    kg: KnowledgeGraph,
    record: dict[str, Any],
    *,
    kh: int,
    kc: int,
) -> dict[str, Any]:
    """Return a copy with deterministic training-only context at new
    budgets."""
    refreshed = dict(record)
    head = tuple(record["head"]["node_id"])
    relation = str(record["relation"])
    candidate_nodes = [
        tuple(candidate["node_id"]) for candidate in record["candidates"]
    ]
    blocked = {(head, relation, candidate) for candidate in candidate_nodes}
    selection_seed = int(
        hashlib.sha256(
            f"{record['context_seed']}|{record['qid']}|{record['regime']}".encode()
        ).hexdigest()[:8],
        16,
    )
    head_context = context_edges(
        kg,
        head,
        split="train",
        cap=kh,
        blocked=blocked,
        selection_seed=selection_seed,
    )
    candidate_context = {
        candidate: context_edges(
            kg,
            candidate,
            split="train",
            cap=kc,
            blocked=blocked,
            selection_seed=selection_seed,
        )
        for candidate in candidate_nodes
    }
    candidates = []
    for candidate, node in zip(record["candidates"], candidate_nodes, strict=True):
        updated_candidate = dict(candidate)
        updated_candidate["context_edges"] = candidate_context[node]
        candidates.append(updated_candidate)
    evidence_for_hash = [
        [str(node[0]), str(node[1]), candidate_context[node]]
        for node in sorted(
            candidate_context, key=lambda item: (str(item[0]), str(item[1]))
        )
    ]
    refreshed["head_context_edges"] = head_context
    refreshed["candidates"] = candidates
    refreshed["original_ctx_feasible"] = bool(
        head_context and all(candidate_context[node] for node in candidate_nodes)
    )
    refreshed["evidence_edge_hash"] = hashlib.sha256(
        stable_key([head_context, evidence_for_hash]).encode()
    ).hexdigest()
    return refreshed


def main() -> None:
    """Create an immutable context-budget variant of a fresh bundle."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--kg-path", type=Path, required=True)
    parser.add_argument("--source-bundle", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--kh", type=int, default=30)
    parser.add_argument("--kc", type=int, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing existing output directory: {args.output_dir}")
    if args.kh < 0 or args.kc < 0:
        raise ValueError("Context budgets must be non-negative")
    source_manifest_path = args.source_bundle / "manifest.json"
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if source_manifest.get("status") != "ready":
        raise ValueError("Source bundle manifest is not ready")

    args.output_dir.mkdir(parents=True)
    kg = KnowledgeGraph.import_graph(str(args.kg_path))
    train_set = set(training_edges(kg, "train"))
    source_files = sorted(args.source_bundle.glob("candidates_seed*_*.jsonl"))
    if not source_files:
        raise ValueError("Source bundle has no candidate files")

    record_counts: dict[str, int] = {}
    for source_path in source_files:
        records = load_jsonl(source_path)
        output_path = args.output_dir / source_path.name
        with output_path.open("w", encoding="utf-8") as handle:
            for record in records:
                refreshed = refresh_record(kg, record, kh=args.kh, kc=args.kc)
                validate_record(refreshed, train_set)
                handle.write(json.dumps(refreshed, sort_keys=True) + "\n")
        record_counts[output_path.name] = len(records)

    roster_source = args.source_bundle / "query_roster.jsonl"
    roster_output = args.output_dir / roster_source.name
    roster_output.write_bytes(roster_source.read_bytes())
    output_paths = sorted(args.output_dir.glob("*.jsonl"))
    manifest = {
        "status": "ready",
        "python": sys.version,
        "generator": Path(__file__).name,
        "generator_sha256": hash_file(Path(__file__)),
        "kg_path": str(args.kg_path),
        "kg_sha256": hash_file(args.kg_path),
        "source_bundle": str(args.source_bundle),
        "source_manifest_sha256": hash_file(source_manifest_path),
        "kh": args.kh,
        "kc": args.kc,
        "record_counts": record_counts,
        "query_roster_sha256": hash_file(roster_output),
        "output_sha256": {path.name: hash_file(path) for path in output_paths},
        "query_and_candidate_identity_preserved": True,
        "context_split": "train",
        "context_selection": "seeded_random_prefix",
        "context_selection_seed": "sha256(context_seed|qid|regime)[:8]",
        "context_rank_key": (
            "sha256(selection_seed|stable_edge_signature), stable_edge_signature"
        ),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
