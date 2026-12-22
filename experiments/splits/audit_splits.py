import argparse
import json
import pickle
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm

try:
    from knowledge_graph import KnowledgeGraph
except ImportError:
    KnowledgeGraph = object


CANONICAL_SPLITS = ("train", "valid", "test")
Triple = tuple[str, str, str, str, str]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--kg_pickle", required=True, help="Pickled KnowledgeGraph object")
    p.add_argument(
        "--report_json", required=True, help="Where to save the audit report"
    )
    p.add_argument("--max_examples", type=int, default=10)
    p.add_argument("--split_attr", default="split")
    p.add_argument("--relation_attr", default="type")
    return p.parse_args()


def normalize_split(split_value: Any) -> str | None:
    if split_value is None:
        return None
    s = str(split_value).strip().lower()
    aliases = {
        "train": "train",
        "tr": "train",
        "valid": "valid",
        "val": "valid",
        "validation": "valid",
        "dev": "valid",
        "test": "test",
        "te": "test",
    }
    return aliases.get(s, s)


def get_edge_iter(kg: Any) -> Any:
    # Works for custom KG wrappers exposing .edges(data=True),
    # or directly for NetworkX-like graph objects.
    if hasattr(kg, "edges"):
        return kg.edges(data=True)
    if hasattr(kg, "graph") and hasattr(kg.graph, "edges"):
        return kg.graph.edges(data=True)
    raise TypeError("Could not find an .edges(data=True) iterator on the KG object.")


def get_node_name_type(node: Any) -> tuple[str, str]:
    name = getattr(node, "name", None)
    ntype = getattr(node, "type", None)

    if name is None and isinstance(node, dict):
        name = node.get("name")
        ntype = node.get("type")

    if name is None and isinstance(node, (tuple, list)) and len(node) >= 2:
        name = node[0]
        ntype = node[1]

    if name is None:
        name = str(node)
    if ntype is None:
        ntype = "?"

    return str(name), str(ntype)


def edge_to_triple(
    h_node: Any,
    t_node: Any,
    data: dict[str, Any],
    relation_attr: str = "type",
) -> Triple | None:
    h_name, h_type = get_node_name_type(h_node)
    t_name, t_type = get_node_name_type(t_node)
    rel = data.get(relation_attr)
    if rel is None:
        return None
    rel = str(rel)
    return (h_name, h_type, rel, t_name, t_type)


def render_triple(triple: Triple) -> str:
    h_name, h_type, rel, t_name, t_type = triple
    return f"{h_name} ({h_type}) -{rel}-> {t_name} ({t_type})"


def overlap_summary(
    name_a: str,
    set_a: set[Triple],
    name_b: str,
    set_b: set[Triple],
    max_examples: int = 10,
) -> dict[str, Any]:
    inter = set_a & set_b
    examples = [render_triple(tr) for tr in list(inter)[:max_examples]]
    return {
        "pair": f"{name_a}__{name_b}",
        "count": len(inter),
        f"fraction_of_{name_a}": (len(inter) / len(set_a)) if set_a else 0.0,
        f"fraction_of_{name_b}": (len(inter) / len(set_b)) if set_b else 0.0,
        "examples": examples,
    }


def summarize_split(
    name: str, triples: list[Triple], max_examples: int = 10
) -> dict[str, Any]:
    counts = Counter(triples)
    unique = len(counts)
    total = len(triples)
    dup_instances = total - unique

    duplicate_examples = [
        {"triple": render_triple(tr), "count": c} for tr, c in counts.items() if c > 1
    ][:max_examples]

    return {
        "name": name,
        "num_total_edges": total,
        "num_unique_exact_triples": unique,
        "num_duplicate_edge_instances": dup_instances,
        "duplicate_examples": duplicate_examples,
    }


def build_generalization_profile(
    eval_name: str,
    eval_set: set[Triple],
    train_set: set[Triple],
    train_hr: set[tuple[str, str, str]],
    train_rt: set[tuple[str, str, str]],
    train_entities: set[tuple[str, str]],
    train_relations: set[str],
    max_examples: int = 10,
) -> dict[str, Any]:
    n = len(eval_set)

    exact_in_train = 0
    hr_seen_in_train = 0
    rt_seen_in_train = 0
    head_unseen_in_train = 0
    tail_unseen_in_train = 0
    relation_unseen_in_train = 0
    both_entities_seen_in_train = 0

    examples_exact_in_train = []
    examples_hr_seen_only = []
    examples_rt_seen_only = []
    examples_head_unseen = []
    examples_tail_unseen = []
    examples_relation_unseen = []

    for triple in eval_set:
        h_name, h_type, rel, t_name, t_type = triple

        hr = (h_name, h_type, rel)
        rt = (rel, t_name, t_type)
        head = (h_name, h_type)
        tail = (t_name, t_type)

        is_exact = triple in train_set
        is_hr_seen = hr in train_hr
        is_rt_seen = rt in train_rt
        is_head_seen = head in train_entities
        is_tail_seen = tail in train_entities
        is_rel_seen = rel in train_relations

        exact_in_train += int(is_exact)
        hr_seen_in_train += int(is_hr_seen)
        rt_seen_in_train += int(is_rt_seen)
        head_unseen_in_train += int(not is_head_seen)
        tail_unseen_in_train += int(not is_tail_seen)
        relation_unseen_in_train += int(not is_rel_seen)
        both_entities_seen_in_train += int(is_head_seen and is_tail_seen)

        if is_exact and len(examples_exact_in_train) < max_examples:
            examples_exact_in_train.append(render_triple(triple))

        if is_hr_seen and not is_exact and len(examples_hr_seen_only) < max_examples:
            examples_hr_seen_only.append(render_triple(triple))

        if is_rt_seen and not is_exact and len(examples_rt_seen_only) < max_examples:
            examples_rt_seen_only.append(render_triple(triple))

        if not is_head_seen and len(examples_head_unseen) < max_examples:
            examples_head_unseen.append(render_triple(triple))

        if not is_tail_seen and len(examples_tail_unseen) < max_examples:
            examples_tail_unseen.append(render_triple(triple))

        if not is_rel_seen and len(examples_relation_unseen) < max_examples:
            examples_relation_unseen.append(render_triple(triple))

    return {
        "num_unique_eval_triples": n,
        "exact_in_train": exact_in_train,
        "frac_exact_in_train": (exact_in_train / n) if n else 0.0,
        "same_head_relation_seen_in_train": hr_seen_in_train,
        "frac_same_head_relation_seen_in_train": (hr_seen_in_train / n) if n else 0.0,
        "same_relation_tail_seen_in_train": rt_seen_in_train,
        "frac_same_relation_tail_seen_in_train": (rt_seen_in_train / n) if n else 0.0,
        "head_unseen_in_train": head_unseen_in_train,
        "frac_head_unseen_in_train": (head_unseen_in_train / n) if n else 0.0,
        "tail_unseen_in_train": tail_unseen_in_train,
        "frac_tail_unseen_in_train": (tail_unseen_in_train / n) if n else 0.0,
        "relation_unseen_in_train": relation_unseen_in_train,
        "frac_relation_unseen_in_train": (relation_unseen_in_train / n) if n else 0.0,
        "both_entities_seen_in_train": both_entities_seen_in_train,
        "frac_both_entities_seen_in_train": (both_entities_seen_in_train / n)
        if n
        else 0.0,
        "examples_exact_in_train": examples_exact_in_train,
        "examples_same_head_relation_seen_but_exact_not_in_train": examples_hr_seen_only,
        "examples_same_relation_tail_seen_but_exact_not_in_train": examples_rt_seen_only,
        "examples_head_unseen_in_train": examples_head_unseen,
        "examples_tail_unseen_in_train": examples_tail_unseen,
        "examples_relation_unseen_in_train": examples_relation_unseen,
    }


def audit_kg_splits(
    kg: Any,
    split_attr: str = "split",
    relation_attr: str = "type",
    max_examples: int = 10,
) -> dict[str, Any]:
    triples_by_split = {s: [] for s in CANONICAL_SPLITS}
    triple_counts_by_split = {s: Counter() for s in CANONICAL_SPLITS}
    triple_split_counts = defaultdict(Counter)

    hr_by_split = {s: set() for s in CANONICAL_SPLITS}
    rt_by_split = {s: set() for s in CANONICAL_SPLITS}
    entities_by_split = {s: set() for s in CANONICAL_SPLITS}
    relations_by_split = {s: set() for s in CANONICAL_SPLITS}

    missing_split_edges = 0
    missing_relation_edges = 0
    unexpected_split_counts = Counter()
    total_edges_scanned = 0
    kept_edges = 0

    edge_iter = list(get_edge_iter(kg))

    for h_node, t_node, data in tqdm(
        edge_iter, total=len(edge_iter), desc="Scanning KG edges"
    ):
        total_edges_scanned += 1

        split = normalize_split(data.get(split_attr))
        if split is None:
            missing_split_edges += 1
            continue
        if split not in CANONICAL_SPLITS:
            unexpected_split_counts[split] += 1
            continue

        triple = edge_to_triple(h_node, t_node, data, relation_attr=relation_attr)
        if triple is None:
            missing_relation_edges += 1
            continue

        kept_edges += 1

        h_name, h_type, rel, t_name, t_type = triple

        triples_by_split[split].append(triple)
        triple_counts_by_split[split][triple] += 1
        triple_split_counts[triple][split] += 1

        hr_by_split[split].add((h_name, h_type, rel))
        rt_by_split[split].add((rel, t_name, t_type))
        entities_by_split[split].add((h_name, h_type))
        entities_by_split[split].add((t_name, t_type))
        relations_by_split[split].add(rel)

    unique_by_split = {s: set(triples_by_split[s]) for s in CANONICAL_SPLITS}
    all_unique = set().union(*unique_by_split.values()) if unique_by_split else set()

    split_summary = {
        s: summarize_split(s, triples_by_split[s], max_examples=max_examples)
        for s in CANONICAL_SPLITS
    }

    pairwise_overlaps = {}
    for a, b in combinations(CANONICAL_SPLITS, 2):
        pairwise_overlaps[f"{a}_{b}"] = overlap_summary(
            a, unique_by_split[a], b, unique_by_split[b], max_examples=max_examples
        )

    contaminated_triples = {
        triple: dict(split_counts)
        for triple, split_counts in triple_split_counts.items()
        if len(split_counts) > 1
    }

    contaminated_patterns = Counter(
        "+".join(sorted(split_counts.keys()))
        for split_counts in triple_split_counts.values()
        if len(split_counts) > 1
    )

    contaminated_examples = [
        {
            "triple": render_triple(triple),
            "split_counts": split_counts,
        }
        for triple, split_counts in list(contaminated_triples.items())[:max_examples]
    ]

    overall_duplicate_counter = Counter()
    for split in CANONICAL_SPLITS:
        overall_duplicate_counter.update(triple_counts_by_split[split])

    overall_duplicate_examples = [
        {"triple": render_triple(tr), "count": c}
        for tr, c in overall_duplicate_counter.items()
        if c > 1
    ][:max_examples]

    generalization_profiles = {
        "valid_vs_train": build_generalization_profile(
            "valid",
            unique_by_split["valid"],
            unique_by_split["train"],
            hr_by_split["train"],
            rt_by_split["train"],
            entities_by_split["train"],
            relations_by_split["train"],
            max_examples=max_examples,
        ),
        "test_vs_train": build_generalization_profile(
            "test",
            unique_by_split["test"],
            unique_by_split["train"],
            hr_by_split["train"],
            rt_by_split["train"],
            entities_by_split["train"],
            relations_by_split["train"],
            max_examples=max_examples,
        ),
    }

    report = {
        "metadata": {
            "total_edges_scanned": total_edges_scanned,
            "kept_edges_with_recognized_split_and_relation": kept_edges,
            "missing_split_edges": missing_split_edges,
            "missing_relation_edges": missing_relation_edges,
            "unexpected_split_counts": dict(unexpected_split_counts),
            "canonical_splits": list(CANONICAL_SPLITS),
            "split_attr": split_attr,
            "relation_attr": relation_attr,
        },
        "overall": {
            "num_total_edges_recognized_splits": sum(
                len(triples_by_split[s]) for s in CANONICAL_SPLITS
            ),
            "num_unique_exact_triples_all_splits": len(all_unique),
            "num_duplicate_edge_instances_all_splits": sum(
                len(triples_by_split[s]) for s in CANONICAL_SPLITS
            )
            - len(all_unique),
            "num_exact_triples_assigned_to_multiple_splits": len(contaminated_triples),
            "cross_split_contamination_patterns": dict(contaminated_patterns),
            "overall_duplicate_examples": overall_duplicate_examples,
        },
        "split_summary": split_summary,
        "pairwise_exact_overlap": pairwise_overlaps,
        "cross_split_exact_triples": {
            "count": len(contaminated_triples),
            "examples": contaminated_examples,
        },
        "generalization_profiles": generalization_profiles,
    }

    return report


def print_summary(report: dict[str, Any]) -> None:
    print("\n=== KG split audit summary ===")
    print(f"Total edges scanned: {report['metadata']['total_edges_scanned']}")
    print(
        f"Kept edges: {report['metadata']['kept_edges_with_recognized_split_and_relation']}"
    )
    print(f"Missing split edges: {report['metadata']['missing_split_edges']}")
    print(f"Missing relation edges: {report['metadata']['missing_relation_edges']}")
    print(f"Unexpected split counts: {report['metadata']['unexpected_split_counts']}")

    print("\nPer-split summary:")
    for split, s in report["split_summary"].items():
        print(
            f"  {split}: total={s['num_total_edges']}, "
            f"unique={s['num_unique_exact_triples']}, "
            f"duplicate_instances={s['num_duplicate_edge_instances']}"
        )

    print("\nExact overlap across splits:")
    for name, ov in report["pairwise_exact_overlap"].items():
        print(f"  {name}: {ov['count']}")

    print(
        "\nExact triples assigned to multiple splits:",
        report["cross_split_exact_triples"]["count"],
    )

    print("\nGeneralization profile:")
    for name, gp in report["generalization_profiles"].items():
        print(
            f"  {name}: exact_in_train={gp['exact_in_train']}/{gp['num_unique_eval_triples']} "
            f"({gp['frac_exact_in_train']:.4f}), "
            f"same_(h,r)_in_train={gp['same_head_relation_seen_in_train']}/{gp['num_unique_eval_triples']} "
            f"({gp['frac_same_head_relation_seen_in_train']:.4f}), "
            f"same_(r,t)_in_train={gp['same_relation_tail_seen_in_train']}/{gp['num_unique_eval_triples']} "
            f"({gp['frac_same_relation_tail_seen_in_train']:.4f})"
        )


def main() -> None:
    args = parse_args()

    with open(args.kg_pickle, "rb") as f:
        kg = pickle.load(f)

    report = audit_kg_splits(
        kg,
        split_attr=args.split_attr,
        relation_attr=args.relation_attr,
        max_examples=args.max_examples,
    )

    out_path = Path(args.report_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    print_summary(report)
    print(f"\nFull report written to: {args.report_json}")


if __name__ == "__main__":
    main()
