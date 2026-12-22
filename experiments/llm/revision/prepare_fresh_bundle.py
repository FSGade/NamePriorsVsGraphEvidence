"""Prepare validated fresh Track B candidate and context bundles."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from knowledge_graph import KnowledgeGraph

from experiments.llm import (
    generate_availability_trackb_examples_uniform as legacy,
)


def stable_key(value: object) -> str:
    """Return a stable JSON representation for hashing and ordering."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def edge_signature(edge: tuple[Any, str, Any]) -> str:
    """Return a stable edge signature."""
    src, relation, dst = edge
    return stable_key([str(src[0]), str(src[1]), relation, str(dst[0]), str(dst[1])])


def random_prefix_key(selection_seed: int, edge: tuple[Any, str, Any]) -> str:
    """Return a reproducible pseudorandom rank key for one context edge."""
    return hashlib.sha256(
        f"{selection_seed}|{edge_signature(edge)}".encode()
    ).hexdigest()


def training_edges(kg: KnowledgeGraph, split: str) -> list[tuple[Any, str, Any]]:
    """Return sorted unique directed training triples."""
    edges = {
        (src, data["type"], dst)
        for src, dst, _key, data in kg.edges(keys=True, data=True)
        if data.get("split") == split and isinstance(data.get("type"), str)
    }
    return sorted(edges, key=edge_signature)


def context_edges(
    kg: KnowledgeGraph,
    center: Any,
    *,
    split: str,
    cap: int,
    blocked: set[tuple[Any, str, Any]],
    selection_seed: int | None = None,
) -> list[dict[str, Any]]:
    """Build a deterministic, masked incident context block.

    A selection seed orders eligible edges by a pseudorandom hash.
    Taking a prefix of that order makes context sets unbiased and nested
    across budgets.
    """
    edges: set[tuple[Any, str, Any]] = set()
    for src, dst, _key, data in kg.out_edges(center, keys=True, data=True):
        if data.get("split") == split and isinstance(data.get("type"), str):
            edges.add((src, data["type"], dst))
    for src, dst, _key, data in kg.in_edges(center, keys=True, data=True):
        if data.get("split") == split and isinstance(data.get("type"), str):
            edges.add((src, data["type"], dst))
    selected = [edge for edge in edges if edge not in blocked]
    if selection_seed is None:
        selected.sort(key=edge_signature)
    else:
        selected.sort(
            key=lambda edge: (
                random_prefix_key(selection_seed, edge),
                edge_signature(edge),
            )
        )
    return [
        legacy.serialize_context_edge(
            kg,
            center=center,
            src=src,
            rel=relation,
            dst=dst,
            extname_attr=None,
        )
        for src, relation, dst in selected[:cap]
    ]


def hash_file(path: Path) -> str:
    """Hash a file with SHA-256."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_record(
    record: dict[str, Any], train_edges: set[tuple[Any, str, Any]]
) -> None:
    """Validate one serialized candidate/context record."""
    candidates = record["candidates"]
    if (
        len(candidates) != 20
        or len({candidate["id"] for candidate in candidates}) != 20
    ):
        raise ValueError(
            f"Invalid candidate count or duplicate candidate: {record['qid']}"
        )
    if sum(bool(candidate["is_gold"]) for candidate in candidates) != 1:
        raise ValueError(f"Expected one designated gold: {record['qid']}")
    gold = record["gold_tail"]["id"]
    if not any(
        candidate["id"] == gold and candidate["is_gold"] for candidate in candidates
    ):
        raise ValueError(f"Gold is absent from candidates: {record['qid']}")
    candidate_types = {candidate["type"] for candidate in candidates}
    if (
        len(candidate_types) != 1
        or next(iter(candidate_types)) != record["gold_tail"]["type"]
    ):
        raise ValueError(f"Candidate type mismatch: {record['qid']}")
    head_node = tuple(record["head"]["node_id"])
    blocked = {
        (head_node, record["relation"], tuple(candidate["node_id"]))
        for candidate in candidates
    }
    for edge in record["head_context_edges"]:
        triple = (
            tuple(edge["source"]["node_id"]),
            edge["relation"],
            tuple(edge["target"]["node_id"]),
        )
        if triple in train_edges and triple in blocked:
            raise ValueError(f"Exact head query edge exposed: {record['qid']}")
    for candidate in candidates:
        for edge in candidate["context_edges"]:
            triple = (
                tuple(edge["source"]["node_id"]),
                edge["relation"],
                tuple(edge["target"]["node_id"]),
            )
            if triple in train_edges and triple in blocked:
                raise ValueError(f"Exact candidate query edge exposed: {record['qid']}")


def roster(
    kg: KnowledgeGraph,
    relations: Sequence[str],
    *,
    n_per_relation: int,
    seed: int,
    availability_bins: int,
    excluded_qids: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Freeze a test-query roster before candidate construction."""
    rows: list[dict[str, Any]] = []
    features = legacy.compute_node_availability_features(
        kg, split_value="train", score_kind="degree_percentile"
    )
    scores = features["score"]
    for relation_index, relation in enumerate(relations):
        scored = legacy.score_relation_triples_by_availability(
            kg,
            relation,
            scores,
            focus_role="tail",
            node_features=features,
        )
        scored = [
            row
            for row in scored
            if f"{row['triple'][0]}|{row['triple'][1]}|{row['triple'][2]}"
            not in excluded_qids
        ]
        selected = legacy.sample_records_uniform_by_availability(
            scored,
            n_examples=n_per_relation,
            seed=seed + relation_index,
            num_bins=availability_bins,
        )
        if len(selected) != n_per_relation:
            message = (
                f"Relation {relation} supports only {len(selected)} of "
                f"{n_per_relation} requested non-excluded queries"
            )
            raise ValueError(message)
        for row in selected:
            head, rel, gold = row["triple"]
            rows.append(
                {
                    "qid": f"{head}|{rel}|{gold}",
                    "head": [str(head[0]), str(head[1])],
                    "relation": rel,
                    "gold": [str(gold[0]), str(gold[1])],
                    "availability": row,
                }
            )
    if len({row["qid"] for row in rows}) != len(rows):
        raise ValueError("Roster contains duplicate query identifiers")
    return rows


def build_record(
    kg: KnowledgeGraph,
    row: dict[str, Any],
    *,
    regime: str,
    candidate_seed: int,
    context_seed: int,
    kh: int,
    kc: int,
    candidates_total: int,
    train_edges_set: set[tuple[Any, str, Any]],
    context_degrees: dict[Any, int],
    nodes_by_type: dict[str, list[Any]],
    node_features: dict[str, Any],
    node_score: dict[Any, float],
    pos_cache: legacy.PositiveTailCache,
) -> dict[str, Any]:
    """Construct one masked candidate/context record."""
    head = tuple(row["head"])
    gold = tuple(row["gold"])
    relation = str(row["relation"])
    query_seed = int(
        hashlib.sha256(f"{candidate_seed}|{row['qid']}|{regime}".encode()).hexdigest()[
            :8
        ],
        16,
    )
    candidates = legacy.sample_candidates(
        kg,
        (head, relation, gold),
        nodes_by_type=nodes_by_type,
        pos_cache=pos_cache,
        regime=regime,
        rng=random.Random(query_seed),
        ctx_deg=context_degrees,
        node_score=node_score,
        match_availability=False,
        split_for_hardness="train",
        num_hard=min(10, candidates_total - 1),
        num_total=candidates_total,
        require_candidate_context=False,
    )
    blocked = {(head, relation, candidate) for candidate in candidates}
    if blocked & train_edges_set:
        raise ValueError(f"Training query edge exposed for {row['qid']}")
    evidence_seed = int(
        hashlib.sha256(f"{context_seed}|{row['qid']}|{regime}".encode()).hexdigest()[
            :8
        ],
        16,
    )
    order = list(candidates)
    random.Random(evidence_seed).shuffle(order)
    head_edges = context_edges(
        kg,
        head,
        split="train",
        cap=kh,
        blocked=blocked,
        selection_seed=evidence_seed,
    )
    candidate_edges = {
        candidate: context_edges(
            kg,
            candidate,
            split="train",
            cap=kc,
            blocked=blocked,
            selection_seed=evidence_seed,
        )
        for candidate in candidates
    }
    records = [
        {
            **legacy.serialize_node(kg, candidate),
            **legacy.node_availability_record(candidate, node_features),
            "context_edges": candidate_edges[candidate],
        }
        for candidate in order
    ]
    gold_index = next(
        index for index, candidate in enumerate(order) if candidate == gold
    )
    evidence_for_hash = [
        [str(candidate[0]), str(candidate[1]), candidate_edges[candidate]]
        for candidate in sorted(
            candidate_edges, key=lambda node: (str(node[0]), str(node[1]))
        )
    ]
    return {
        "record_type": "candidate_set",
        "qid": row["qid"],
        "relation": relation,
        "regime": regime,
        "condition": "NAME_1HOPCTX",
        "condition_use_context": True,
        "condition_use_placeholders": False,
        "shuffle": 0,
        "source_seed": context_seed,
        "candidate_seed": candidate_seed,
        "context_split": "train",
        "query_selection": "all_queries",
        "missing_context_policy": "explicit_sentinel:(no training context)",
        "known_positive_splits": ["train"],
        "known_positive_snapshot": "train-only",
        "original_ctx_feasible": bool(
            head_edges and all(candidate_edges[candidate] for candidate in candidates)
        ),
        "head": {
            **legacy.serialize_node(kg, head),
            **legacy.node_availability_record(head, node_features),
        },
        "head_context_edges": head_edges,
        "gold_tail": {
            **legacy.serialize_node(kg, gold),
            **legacy.node_availability_record(gold, node_features),
        },
        "gold_letter": legacy.LETTERS[gold_index],
        "candidate_count": len(records),
        "candidates": [
            {"letter": legacy.LETTERS[index], "is_gold": candidate == gold, **record}
            for index, (candidate, record) in enumerate(
                zip(order, records, strict=True)
            )
        ],
        "context_seed": context_seed,
        "evidence_edge_hash": hashlib.sha256(
            stable_key([head_edges, evidence_for_hash]).encode()
        ).hexdigest(),
    }


def main() -> None:
    """Generate and validate an immutable fresh candidate bundle."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--kg-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--relations", nargs="+", required=True)
    parser.add_argument("--n-per-relation", type=int, required=True)
    parser.add_argument("--roster-seed", type=int, default=1700)
    parser.add_argument("--candidate-seeds", nargs="+", type=int, default=[42, 43])
    parser.add_argument("--context-seed", type=int, default=1703)
    parser.add_argument("--kh", type=int, default=30)
    parser.add_argument("--kc", type=int, default=5)
    parser.add_argument("--candidates-total", type=int, default=20)
    parser.add_argument(
        "--exclude-roster",
        type=Path,
        help="Existing query_roster.jsonl whose qids must not be sampled.",
    )
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing existing output directory: {args.output_dir}")
    if args.candidates_total != 20:
        raise ValueError("Fresh primary bundle currently requires 20 candidates")
    args.output_dir.mkdir(parents=True)
    kg = KnowledgeGraph.import_graph(str(args.kg_path))
    train_edges = training_edges(kg, "train")
    train_set = set(train_edges)
    context_degrees = dict.fromkeys(kg.nodes, 0)
    for src, dst, _key, data in kg.edges(keys=True, data=True):
        if data.get("split") == "train":
            context_degrees[src] += 1
            context_degrees[dst] += 1
    features = legacy.compute_node_availability_features(
        kg, split_value="train", score_kind="degree_percentile"
    )
    node_score = features["score"]
    nodes_by_type = legacy.build_nodes_by_type(kg)
    pos_cache = legacy.PositiveTailCache(kg, frozenset({"train"}))
    excluded_qids: frozenset[str] = frozenset()
    if args.exclude_roster is not None:
        excluded_qids = frozenset(
            str(json.loads(line)["qid"])
            for line in args.exclude_roster.open(encoding="utf-8")
            if line.strip()
        )
        if not excluded_qids:
            raise ValueError(f"Excluded roster is empty: {args.exclude_roster}")
    query_roster = roster(
        kg,
        args.relations,
        n_per_relation=args.n_per_relation,
        seed=args.roster_seed,
        availability_bins=10,
        excluded_qids=excluded_qids,
    )
    roster_path = args.output_dir / "query_roster.jsonl"
    with roster_path.open("w", encoding="utf-8") as handle:
        for row in query_roster:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    record_counts: dict[str, int] = {}
    failures: list[dict[str, str]] = []
    for candidate_seed in args.candidate_seeds:
        for regime in ("RAND", "MIXED"):
            path = (
                args.output_dir
                / f"candidates_seed{candidate_seed}_{regime.lower()}.jsonl"
            )
            count = 0
            with path.open("w", encoding="utf-8") as handle:
                for row in query_roster:
                    try:
                        record = build_record(
                            kg,
                            row,
                            regime=regime,
                            candidate_seed=candidate_seed,
                            context_seed=args.context_seed,
                            kh=args.kh,
                            kc=args.kc,
                            candidates_total=args.candidates_total,
                            train_edges_set=train_set,
                            context_degrees=context_degrees,
                            nodes_by_type=nodes_by_type,
                            node_features=features,
                            node_score=node_score,
                            pos_cache=pos_cache,
                        )
                    except (RuntimeError, ValueError) as error:
                        failures.append(
                            {
                                "qid": row["qid"],
                                "regime": regime,
                                "candidate_seed": str(candidate_seed),
                                "reason": str(error),
                            }
                        )
                        continue
                    validate_record(record, train_set)
                    handle.write(json.dumps(record, sort_keys=True) + "\n")
                    count += 1
            record_counts[path.name] = count
    (args.output_dir / "construction_failures.jsonl").write_text(
        "".join(json.dumps(failure, sort_keys=True) + "\n" for failure in failures),
        encoding="utf-8",
    )
    output_paths = sorted(args.output_dir.glob("*.jsonl"))
    manifest = {
        "status": "ready",
        "python": sys.version,
        "generator": "prepare_fresh_bundle.py",
        "generator_sha256": hash_file(Path(__file__)),
        "kg_path": str(args.kg_path),
        "kg_sha256": hash_file(args.kg_path),
        "roster_seed": args.roster_seed,
        "context_seed": args.context_seed,
        "candidate_seeds": args.candidate_seeds,
        "relations": args.relations,
        "n_per_relation": args.n_per_relation,
        "excluded_roster": (
            {
                "path": str(args.exclude_roster),
                "sha256": hash_file(args.exclude_roster),
                "qid_count": len(excluded_qids),
            }
            if args.exclude_roster is not None
            else None
        ),
        "kh": args.kh,
        "kc": args.kc,
        "candidates_total": args.candidates_total,
        "roster_records": len(query_roster),
        "record_counts": record_counts,
        "output_sha256": {path.name: hash_file(path) for path in output_paths},
        "construction_failures": len(failures),
        "train_unique_triples": len(train_edges),
        "future_edges_not_used_for_sampling": True,
        "context_selection": "seeded_random_prefix",
        "context_selection_seed": "sha256(context_seed|qid|regime)[:8]",
        "context_rank_key": (
            "sha256(selection_seed|stable_edge_signature), stable_edge_signature"
        ),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
