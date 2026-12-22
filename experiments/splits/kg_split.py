# temporal_split.py (extended with existing split handling)
import random
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from aggregator import aggregate_by_type, build_aggregated_path
from knowledge_graph import KnowledgeGraph
from knowledge_graph.utils.filtering import filter_graph

VALID_SPLIT_LABELS = {
    "train",
    "val",
    "test",
    "excluded",
    "base_train",
    "base_valid",
    "base_test",
    "ind_train",
    "ind_valid",
    "ind_test",
}


def _triplet_key(u: Any, v: Any, rel: Any) -> tuple[frozenset[Any], Any]:
    """Grouping key for a (h, r, t) triplet (direction-agnostic entity pair +
    relation)."""
    return (frozenset((u, v)), rel)


def _edge_has_label(data, split_attr: str) -> bool:
    val = data.get(split_attr, None)
    return val in VALID_SPLIT_LABELS


def _split_is_train_or_val(label: str | None) -> bool:
    # Train subgraph includes 'train' and 'val'
    return label in ("train", "val", "test")


def _clear_split_attr(kg: Any, split_attr: str) -> None:
    for _, _, k, data in kg.edges(keys=True, data=True):
        if split_attr in data:
            del data[split_attr]


def _derive_split_attr(
    split_attr_base: str, existing_policy: str, run_tag: str | None
) -> str:
    if existing_policy == "namespace":
        tag = run_tag or "run"
        return f"{split_attr_base}:{tag}"
    return split_attr_base


def _eligible_edges_iter(kg: Any, split_attr: str, existing_policy: str):
    """Yields (u, v, k, data) for edges eligible for this run per
    existing_policy.

    - reset: all edges are eligible (we will clear existing labels first).
    - respect: only edges without an existing label at split_attr are eligible.
    - namespace: all edges are eligible (we are writing to a new attribute).
    """
    for u, v, k, data in kg.edges(keys=True, data=True):
        if existing_policy == "respect" and _edge_has_label(data, split_attr):
            continue
        yield u, v, k, data


def _group_edges_by_triplet(
    kg: Any, split_attr: str, existing_policy: str, rel_attr: str
) -> dict[tuple[Any, Any], list[tuple[Any, Any, Any]]]:
    grouped = defaultdict(list)
    for u, v, k, data in _eligible_edges_iter(kg, split_attr, existing_policy):
        rel = _get_relation_value(data, rel_attr)
        grouped[_triplet_key(u, v, rel)].append((u, v, k))
    return grouped


def _neighbors_undirected(kg: Any, node: Any) -> set[Any]:
    return set(kg.successors(node)) | set(kg.predecessors(node))


def _sample_grouped_pairs(
    all_pairs: list[Any], ratios: tuple[float, float, float], seed: int | None
) -> dict[Any, str]:
    if seed is not None:
        random.seed(seed)

    p_train, p_val, p_test = ratios
    total = p_train + p_val + p_test
    if total > 1.0 + 1e-8:
        raise ValueError(f"Split ratios must sum to <= 1.0, got {ratios}")

    n = len(all_pairs)
    shuffled = list(all_pairs)
    random.shuffle(shuffled)

    n_train = int(p_train * n)
    n_val = int(p_val * n)

    # If ratios sum to 1, absorb rounding remainder into test.
    if abs(total - 1.0) < 1e-8:
        n_test = n - n_train - n_val
    else:
        n_test = int(p_test * n)

    assigned = {}
    for i, pair in enumerate(shuffled):
        if i < n_train:
            assigned[pair] = "train"
        elif i < n_train + n_val:
            assigned[pair] = "val"
        elif i < n_train + n_val + n_test:
            assigned[pair] = "test"
        else:
            assigned[pair] = "excluded"
    return assigned


def _get_relation_value(data: dict[str, Any], rel_attr: str) -> Any:
    if rel_attr in data:
        return data[rel_attr]
    if "type" in data:
        return data["type"]
    if "rel" in data:
        return data["rel"]
    raise KeyError(
        f"Could not find relation attribute '{rel_attr}' on edge data. "
        "Also checked fallback keys 'type' and 'rel'."
    )


def _assign_compound_pair_splits(
    kg: Any,
    pair_to_edges: dict[tuple[Any, Any], list[tuple[Any, Any, Any]]],
    split_key: str,
    prefix: str,  # 'base' or 'ind'
    ratios: tuple[float, float, float],
    seed: int | None,
) -> dict[str, int]:
    counts = {
        "base_train": 0,
        "base_valid": 0,
        "base_test": 0,
        "ind_train": 0,
        "ind_valid": 0,
        "ind_test": 0,
        "excluded": 0,
    }

    if not pair_to_edges:
        return counts

    pair_assignment = _sample_grouped_pairs(list(pair_to_edges.keys()), ratios, seed)

    for pair, edges in pair_to_edges.items():
        raw = pair_assignment[pair]
        if raw == "train":
            final = f"{prefix}_train"
        elif raw == "val":
            final = f"{prefix}_valid"
        elif raw == "test":
            final = f"{prefix}_test"
        else:
            final = "excluded"

        # Dedup: only one eval edge per (h,r,t) in eval splits; extras are excluded to prevent leakage.
        is_eval = final in (f"{prefix}_valid", f"{prefix}_test")
        eval_seen = False
        for u, v, k in edges:
            if is_eval and eval_seen:
                label = "excluded"
            else:
                label = final
                if is_eval:
                    eval_seen = True
            kg[u][v][k][split_key] = label
            counts[label] += 1

    return counts


def _denovo_group_labels(
    edges: list[tuple[Any, Any, Any, int | None]], year_threshold: int
) -> list[tuple[Any, Any, Any, str]]:
    """Label a (h,r,t) group under the de-novo policy.

    The whole group is labelled by its minimum valid year (a pair is only an
    eval target if its *first* observation falls at the cutoff), then each edge
    is kept only if it lies within that label's temporal window::

        min_year > T        -> excluded
        min_year == T       -> test;  edge kept if year <= T
        min_year == T - 1   -> val;   edge kept if year <= T - 1
        min_year <  T - 1   -> train; edge kept if year <  T - 1
    """
    valid_years = [y for _, _, _, y in edges if y is not None and y != -1]
    min_year = min(valid_years) if valid_years else None

    if min_year is None or min_year > year_threshold:
        pair_label = "excluded"
    elif min_year == year_threshold:
        pair_label = "test"
    elif min_year == year_threshold - 1:
        pair_label = "val"
    else:
        pair_label = "train"

    labels: list[tuple[Any, Any, Any, str]] = []
    for u, v, k, year in edges:
        if pair_label == "excluded" or year is None or year == -1:
            edge_label = "excluded"
        elif pair_label == "test" and year <= year_threshold:
            edge_label = "test"
        elif pair_label == "val" and year <= year_threshold - 1:
            edge_label = "val"
        elif pair_label == "train" and year < year_threshold - 1:
            edge_label = "train"
        else:
            edge_label = "excluded"
        labels.append((u, v, k, edge_label))
    return labels


def _validation_timing_group_labels(
    edges: list[tuple[Any, Any, Any, int | None]],
    year_threshold: int,
    test_horizon: int | None = None,
) -> list[tuple[Any, Any, Any, str]]:
    """Label a (h,r,t) group under the validation-timing policy.

    Each edge is labelled by its *own* year, independently of the rest of the
    group, so a pair observed before the cutoff can still contribute eval edges
    for later years (re-observation is treated as legitimate signal, not
    leakage). ``test_horizon`` (H) bounds the test window to ``[T, T + H)`` so
    the forecast horizon stays constant regardless of the cutoff ``T``; with
    ``H = None`` the test window is unbounded (``[T, inf)``)::

        year <  T - 1            -> train
        year == T - 1            -> val
        T <= year < T + H        -> test    (H = inf if test_horizon is None)
        year >= T + H            -> excluded (only when test_horizon is set)
        no valid year            -> excluded

    The pre-cutoff edges of such a pair still land in train, so the training
    graph is identical to the de-novo policy; only val/test membership grows.
    """
    test_upper = year_threshold + test_horizon if test_horizon is not None else None
    labels: list[tuple[Any, Any, Any, str]] = []
    for u, v, k, year in edges:
        if year is None or year == -1:
            edge_label = "excluded"
        elif year < year_threshold - 1:
            edge_label = "train"
        elif year == year_threshold - 1:
            edge_label = "val"
        elif test_upper is None or year < test_upper:
            edge_label = "test"  # T <= year < T + H
        else:
            edge_label = "excluded"  # year >= T + H
        labels.append((u, v, k, edge_label))
    return labels


def _write_group_labels(
    kg: Any,
    split_attr: str,
    edge_labels: list[tuple[Any, Any, Any, str]],
    *,
    min_year: int | None,
    year_threshold: int,
    denovo_attr: str,
) -> dict[str, int]:
    """Write per-edge split labels, dedup eval edges, and tag de-novo status.

    Eval edges (val/test) are deduplicated per group, independently for val and
    test, so each (h,r,t) contributes at most one positive per eval split. Every
    surviving eval edge is tagged with ``denovo_attr`` = True iff the group has
    no observation before the cutoff (``min_year >= year_threshold``), enabling
    de-novo vs re-observed metric slicing downstream.
    """
    is_denovo = min_year is not None and min_year >= year_threshold
    counts = {"train": 0, "val": 0, "test": 0, "excluded": 0}
    val_seen = False
    test_seen = False
    for u, v, k, label in edge_labels:
        edge_label = label
        if edge_label == "val":
            if val_seen:
                edge_label = "excluded"
            else:
                val_seen = True
        elif edge_label == "test":
            if test_seen:
                edge_label = "excluded"
            else:
                test_seen = True
        kg[u][v][k][split_attr] = edge_label
        if edge_label in ("val", "test"):
            kg[u][v][k][denovo_attr] = is_denovo
        counts[edge_label] += 1
    return counts


def annotate_splits_temporal_grouped(
    kg: Any,
    year_threshold: int,
    year_attr: str = "year",
    split_attr_base: str = "split",
    existing_policy: str = "reset",  # 'reset' | 'respect' | 'namespace'
    run_tag: str | None = None,
    rel_attr: str = "type",
    temporal_policy: str = "denovo",  # 'denovo' | 'validation_timing'
    denovo_attr: str = "is_denovo_eval",
    test_horizon: int | None = 2,
) -> dict[str, int]:
    """Temporal split grouped by (h,r,t) triplet.

    temporal_policy:
      - 'denovo' (default): the whole triplet group is labelled by its minimum
        year, so a pair only becomes an eval target if its *first* appearance is
        at the cutoff. Pairs already observed before the cutoff are pulled into
        train. Measures genuine discovery of previously-unseen pairs.
      - 'validation_timing': each edge is labelled by its own year, so pairs
        already seen before the cutoff can still contribute eval edges for later
        years. The training graph is identical to 'denovo'; only val/test
        membership grows. Eval edges are tagged via ``denovo_attr`` so the
        de-novo subset (no prior observation) can be recovered when summarising.

    ``test_horizon`` (validation-timing only) bounds the test window to
    ``[year_threshold, year_threshold + test_horizon)`` so the forecast horizon
    stays constant regardless of the cutoff; ``None`` makes it unbounded. It is
    ignored under the 'denovo' policy.
    """
    if temporal_policy not in ("denovo", "validation_timing"):
        msg = (
            "temporal_policy must be 'denovo' or 'validation_timing', "
            f"got {temporal_policy!r}"
        )
        raise ValueError(msg)

    split_attr = _derive_split_attr(split_attr_base, existing_policy, run_tag)

    if existing_policy == "reset":
        _clear_split_attr(kg, split_attr)

    # Group eligible edges by (h,r,t) triplet, carrying per-edge year
    triplet_to_edges: dict[
        tuple[frozenset[Any], Any], list[tuple[Any, Any, Any, int | None]]
    ] = defaultdict(list)
    for u, v, k, data in _eligible_edges_iter(kg, split_attr, existing_policy):
        year_raw = data.get(year_attr, None)
        year = int(year_raw) if year_raw is not None else None
        rel = _get_relation_value(data, rel_attr)
        triplet_to_edges[_triplet_key(u, v, rel)].append((u, v, k, year))

    counts = {"train": 0, "val": 0, "test": 0, "excluded": 0}
    for _, edges in triplet_to_edges.items():
        valid_years = [y for _, _, _, y in edges if y is not None and y != -1]
        min_year = min(valid_years) if valid_years else None

        if temporal_policy == "denovo":
            edge_labels = _denovo_group_labels(edges, year_threshold)
        else:
            edge_labels = _validation_timing_group_labels(
                edges, year_threshold, test_horizon=test_horizon
            )

        group_counts = _write_group_labels(
            kg,
            split_attr,
            edge_labels,
            min_year=min_year,
            year_threshold=year_threshold,
            denovo_attr=denovo_attr,
        )
        for key, value in group_counts.items():
            counts[key] += value

    return counts


def annotate_splits_random_grouped(
    kg: Any,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int | None = 42,
    split_attr_base: str = "split",
    existing_policy: str = "reset",  # 'reset' | 'respect' | 'namespace'
    run_tag: str | None = None,
    rel_attr: str = "type",
) -> dict[str, int]:
    split_attr = _derive_split_attr(split_attr_base, existing_policy, run_tag)

    if seed is not None:
        random.seed(seed)

    if existing_policy == "reset":
        _clear_split_attr(kg, split_attr)

    triplet_to_edges = _group_edges_by_triplet(
        kg, split_attr, existing_policy, rel_attr
    )
    all_triplets = list(triplet_to_edges.keys())
    triplet_assignment = _sample_grouped_pairs(all_triplets, ratios, seed)

    counts = {"train": 0, "val": 0, "test": 0, "excluded": 0}
    for triplet, edges in triplet_to_edges.items():
        split = triplet_assignment[triplet]
        is_eval = split in ("val", "test")
        eval_seen = False
        for u, v, k in edges:
            if is_eval and eval_seen:
                label = "excluded"
            else:
                label = split
                if is_eval:
                    eval_seen = True
            kg[u][v][k][split_attr] = label
            counts[label] += 1
    return counts


def _sample_inductive_nodes(
    kg: Any,
    n_roots: int,
    k_hops: int,
    cap_per_hop: int,
    seed: int | None = None,
    allowed_nodes: set[Any] | None = None,
) -> set[Any]:
    if seed is not None:
        random.seed(seed)
    if allowed_nodes is None:
        allowed_nodes = set(kg.nodes())
    nodes = list(allowed_nodes)
    if len(nodes) == 0:
        return set()
    roots = random.sample(nodes, min(n_roots, len(nodes)))
    selected = set(roots)
    frontier = deque(roots)
    for _ in range(k_hops):
        candidates = set()
        for node in list(frontier):
            neighbors = (_neighbors_undirected(kg, node) & allowed_nodes) - selected
            candidates |= neighbors
        if not candidates:
            break
        new_count = min(cap_per_hop, len(candidates))
        new_nodes = set(random.sample(list(candidates), new_count))
        selected |= new_nodes
        frontier = deque(new_nodes)
    return selected


def annotate_splits_inductive(
    kg,
    versions: int = 4,
    n_roots_list: list[int] | None = None,
    k_hops_list: list[int] | None = None,
    cap_per_hop_list: list[int] | None = None,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    train_factor: int = 2,
    seed: int | None = 42,
    split_attr_base: str = "split",
    rel_attr: str = "rel",
    fully_inductive: bool = False,
    existing_policy: str = "reset",  # 'reset' | 'respect' | 'namespace'
    run_tag: str | None = None,
) -> dict[str, dict[str, int]]:
    """Creates, for each version, a compound edge label: split_vX ∈
    {base_train, base_valid, base_test, ind_train, ind_valid, ind_test,
    excluded}

    Semantics:
    - base_* : sampled training graph on one entity set
    - ind_*  : sampled inductive inference graph on a disjoint entity set
    - excluded: cross-partition edges or edges filtered out because their relation is unseen in the base graph

    Notes
    -----
    - 'fully_inductive' is treated as an alias here; entity sets are already disjoint by construction.
    - We enforce relation compatibility by excluding inductive edges whose relation does not appear in the base graph.
    """
    if seed is not None:
        random.seed(seed)

    if val_ratio < 0 or test_ratio < 0 or (val_ratio + test_ratio) >= 1.0:
        raise ValueError(
            f"Need 0 <= val_ratio, test_ratio and val_ratio + test_ratio < 1. "
            f"Got val_ratio={val_ratio}, test_ratio={test_ratio}"
        )

    if n_roots_list is None:
        n_roots_list = [15, 15, 20, 25][:versions]
    if k_hops_list is None:
        k_hops_list = [2, 2, 2, 3][:versions]
    if cap_per_hop_list is None:
        cap_per_hop_list = [100, 100, 150, 200][:versions]

    results: dict[str, dict[str, int]] = {}

    base_train_ratio = 1.0 - val_ratio - test_ratio
    ind_train_ratio = 1.0 - val_ratio - test_ratio

    for idx in range(versions):
        ver = f"v{idx + 1}"
        n_roots = n_roots_list[idx] if idx < len(n_roots_list) else n_roots_list[-1]
        k_hops = k_hops_list[idx] if idx < len(k_hops_list) else k_hops_list[-1]
        cap_per_hop = (
            cap_per_hop_list[idx]
            if idx < len(cap_per_hop_list)
            else cap_per_hop_list[-1]
        )

        base_n_roots = int(train_factor * n_roots)
        # base_cap_per_hop = int(train_factor * cap_per_hop)
        base_cap_per_hop = cap_per_hop

        base_key = f"{split_attr_base}_{ver}"
        split_key = _derive_split_attr(base_key, existing_policy, run_tag)

        if existing_policy == "reset":
            _clear_split_attr(kg, split_key)

        counts = {
            "base_train": 0,
            "base_valid": 0,
            "base_test": 0,
            "ind_train": 0,
            "ind_valid": 0,
            "ind_test": 0,
            "excluded": 0,
        }

        all_nodes = set(kg.nodes())

        # Sample disjoint node sets:
        # base graph first, then inductive graph from the remaining nodes.
        base_nodes = _sample_inductive_nodes(
            kg,
            base_n_roots,
            k_hops,
            base_cap_per_hop,
            (seed + idx) if seed is not None else None,
            allowed_nodes=all_nodes,
        )

        remaining_nodes = all_nodes - base_nodes
        ind_nodes = (
            _sample_inductive_nodes(
                kg,
                n_roots,
                k_hops,
                cap_per_hop,
                (seed + versions + idx) if seed is not None else None,
                allowed_nodes=remaining_nodes,
            )
            if remaining_nodes
            else set()
        )

        base_pairs: dict[tuple, list[tuple]] = defaultdict(list)
        ind_pairs_raw: list[tuple] = []
        base_relations: set = set()

        # First pass: assign cross-partition edges as excluded and collect intra-base / intra-ind candidates.
        for u, v, k, data in kg.edges(keys=True, data=True):
            if existing_policy == "respect" and _edge_has_label(data, split_key):
                continue

            if u in base_nodes and v in base_nodes:
                rel = _get_relation_value(data, rel_attr)
                base_pairs[_triplet_key(u, v, rel)].append((u, v, k))
                base_relations.add(rel)

            elif u in ind_nodes and v in ind_nodes:
                ind_pairs_raw.append((u, v, k, _get_relation_value(data, rel_attr)))

            else:
                kg[u][v][k][split_key] = "excluded"
                counts["excluded"] += 1

        # Keep only inductive edges whose relation already exists in the base graph.
        ind_pairs: dict[tuple, list[tuple]] = defaultdict(list)
        for u, v, k, rel in ind_pairs_raw:
            if rel in base_relations:
                ind_pairs[_triplet_key(u, v, rel)].append((u, v, k))
            else:
                kg[u][v][k][split_key] = "excluded"
                counts["excluded"] += 1

        # Split base graph internally
        base_counts = _assign_compound_pair_splits(
            kg=kg,
            pair_to_edges=base_pairs,
            split_key=split_key,
            prefix="base",
            ratios=(base_train_ratio, val_ratio, test_ratio),
            seed=(seed + 1000 + idx) if seed is not None else None,
        )

        # Split inductive graph internally
        ind_counts = _assign_compound_pair_splits(
            kg=kg,
            pair_to_edges=ind_pairs,
            split_key=split_key,
            prefix="ind",
            ratios=(ind_train_ratio, val_ratio, test_ratio),
            seed=(seed + 2000 + idx) if seed is not None else None,
        )

        for key in counts:
            counts[key] += base_counts.get(key, 0) + ind_counts.get(key, 0)

        results[ver] = counts

    return results


def annotate_splits(
    kg: Any,
    year_threshold: int | None = None,
    val_ratio: float = 0.1,
    seed: int | None = 42,
    year_attr: str = "year",
    split_attr_base: str = "split",
    existing_policy: str = "reset",  # 'reset' | 'respect' | 'namespace'
    run_tag: str | None = None,
) -> dict[str, int]:
    """Legacy temporal split (not grouped).

    Retained for compatibility, now with existing split handling.
    """
    split_attr = _derive_split_attr(split_attr_base, existing_policy, run_tag)

    if seed is not None:
        random.seed(seed)

    if existing_policy == "reset":
        _clear_split_attr(kg, split_attr)

    train_edge_keys = []
    counts = {"train": 0, "val": 0, "test": 0, "excluded": 0}
    for u, v, k, data in kg.edges(keys=True, data=True):
        if existing_policy == "respect" and _edge_has_label(data, split_attr):
            continue
        year = data.get(year_attr, None)
        year = int(year) if year is not None else None
        if year is None or year == -1:
            data[split_attr] = "excluded"
            counts["excluded"] += 1
            continue
        if year > year_threshold:
            data[split_attr] = "test"
            counts["test"] += 1
        else:
            data[split_attr] = "train"
            train_edge_keys.append((u, v, k))
            counts["train"] += 1
    n_train = len(train_edge_keys)
    n_val = int(val_ratio * n_train) if n_train > 0 else 0
    if n_val > 0:
        val_samples = set(random.sample(train_edge_keys, n_val))
        for u, v, k in val_samples:
            kg[u][v][k][split_attr] = "val"
        counts["val"] = n_val
        counts["train"] -= n_val
    return counts


def main(
    path: str,
    split_mode: str = "temporal",  # 'random' | 'temporal' | 'inductive' | 'fully_inductive'
    aggregate: bool = False,
    year_threshold: int | None = None,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int | None = 42,
    min_prob: float = 0.0,
    year_attr: str = "year",
    split_attr: str = "split",
    rel_attr: str = "type",
    temporal_policy: str = "denovo",  # 'denovo' | 'validation_timing'
    test_horizon: int | None = 2,
    save_after_split: bool = True,
    # Existing split handling
    existing_policy: str = "reset",  # 'reset' | 'respect' | 'namespace'
    run_tag: str | None = None,
    # Save-time pruning
    save_prune_excluded: bool = True,
    save_prune_isolated: bool = True,
    # Random split params
    train_ratio: float = 0.8,
    val_ratio_random: float = 0.1,
    test_ratio_random: float = 0.1,
    # Inductive params
    versions: int = 4,
    n_roots_list: list[int] | None = None,
    k_hops_list: list[int] | None = None,
    cap_per_hop_list: list[int] | None = None,
) -> None:
    """Split the graph with optional aggregation and robust handling of
    existing splits.

    existing_policy:
      - reset: clear the target split attribute(s) before writing.
      - respect: skip edges that already have a split label at the target attribute(s).
      - namespace: write to a namespaced attribute derived from run_tag, leaving prior splits intact.
    """
    input_path = Path(path)

    # Choose working graph path depending on aggregation
    if aggregate:
        agg_path = build_aggregated_path(input_path, year=None)
        if agg_path.exists():
            print(f"Aggregated KG found ({agg_path}). Loading.")
            kg = KnowledgeGraph.import_graph(agg_path)
        else:
            print("Importing KG.")
            orig_kg = KnowledgeGraph.import_graph(input_path)
            print("Aggregating KG.")
            kg = aggregate_by_type(orig_kg, min_prob=min_prob, year_attr=year_attr)
            print(f"Saving aggregated KG to {agg_path}.")
            kg.export_graph(agg_path)
    else:
        print("Importing KG (no aggregation).")
        kg = KnowledgeGraph.import_graph(input_path)

    # Apply split
    if split_mode == "random":
        counts = annotate_splits_random_grouped(
            kg,
            ratios=(train_ratio, val_ratio_random, test_ratio_random),
            seed=seed,
            split_attr_base=split_attr,
            existing_policy=existing_policy,
            run_tag=run_tag,
            rel_attr=rel_attr,
        )
        print(counts)
        if save_after_split:
            out_path = Path(path).with_name(Path(path).stem + "_random.pkl")
            if save_prune_excluded:
                # Random uses base split_attr
                split_key = split_attr
                pruned = filter_graph(kg, lambda d: d.get(split_key) != "excluded")
                # pruned = _prune_excluded_edges_and_isolated_nodes(
                #     kg, split_key, remove_isolated_nodes=save_prune_isolated
                # )
                pruned.export_graph(out_path)
            else:
                kg.export_graph(out_path)

    elif split_mode == "temporal":
        if year_threshold is None:
            raise ValueError("year_threshold must be provided for temporal split")
        counts = annotate_splits_temporal_grouped(
            kg,
            year_threshold=year_threshold,
            year_attr=year_attr,
            split_attr_base=split_attr,
            existing_policy=existing_policy,
            run_tag=run_tag,
            rel_attr=rel_attr,
            temporal_policy=temporal_policy,
            test_horizon=test_horizon,
        )
        print(counts)
        if save_after_split:
            policy_suffix = "" if temporal_policy == "denovo" else f"-{temporal_policy}"
            horizon_suffix = (
                f"-h{test_horizon}"
                if temporal_policy == "validation_timing" and test_horizon is not None
                else ""
            )
            out_path = Path(path).with_name(
                Path(path).stem
                + f"_temporal-{year_threshold}{policy_suffix}{horizon_suffix}.pkl"
            )
            if save_prune_excluded:
                split_key = split_attr
                pruned = filter_graph(kg, lambda d: d.get(split_key) != "excluded")
                # pruned = _prune_excluded_edges_and_isolated_nodes(
                #     kg, split_key, remove_isolated_nodes=save_prune_isolated
                # )
                pruned.export_graph(out_path)
            else:
                kg.export_graph(out_path)

    elif split_mode in ("inductive", "fully_inductive"):
        results = annotate_splits_inductive(
            kg,
            versions=versions,
            n_roots_list=n_roots_list,
            k_hops_list=k_hops_list,
            cap_per_hop_list=cap_per_hop_list,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            split_attr_base=split_attr,
            rel_attr=rel_attr,
            fully_inductive=(split_mode == "fully_inductive"),
            existing_policy=existing_policy,
            run_tag=run_tag,
        )
        print(results)
        if save_after_split:
            base = Path(path)
            suffix = (
                "fully_inductive" if split_mode == "fully_inductive" else "inductive"
            )
            written = []
            split_keys = [f"{split_attr}_v{idx + 1}" for idx in range(versions)]

            for idx in range(versions):
                ver = f"v{idx + 1}"
                split_key = f"{split_attr}_{ver}"
                out_path = base.with_name(f"{base.stem}_{suffix}-{ver}.pkl")

                if save_prune_excluded:
                    version_graph = filter_graph(
                        kg, lambda d: d.get(split_key) != "excluded"
                    )
                else:
                    version_graph = filter_graph(kg, lambda d: True)

                for _u, _v, d in version_graph.edges(data=True):
                    d[split_attr] = d.get(split_key, "excluded")
                    for sk in split_keys:
                        if sk in d:
                            del d[sk]

                version_graph.export_graph(out_path)
                written.append(out_path)

            print({"written": [str(p) for p in written]})
    else:
        raise ValueError(f"Unknown split_mode: {split_mode}")


if __name__ == "__main__":
    import fire

    fire.Fire(main)
