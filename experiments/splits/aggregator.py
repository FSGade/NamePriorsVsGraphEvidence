# aggregator.py
from collections import defaultdict
from pathlib import Path

import numpy as np
from knowledge_graph import KnowledgeGraph
from tqdm.auto import tqdm

EVID_EPS = 0.01


def ordered_pair(u, v):
    try:
        return (u, v) if u <= v else (v, u)
    except TypeError:
        su, sv = str(u), str(v)
        return (u, v) if su <= sv else (v, u)


def aggregate_edge_probabilities(edges_data, min_prob=0.0):
    """PSR aggregation for probabilities p_i: P = 1 - ∏(1 - p_i)
    Evidence score S = Σ -log(1 - p_i + EVID_EPS)
    Returns (final_prob, evidence_score, attrs_base) or (0, 0, None) if below threshold.
    attrs_base contains fields independent of year; caller can add 'year'.
    """
    if not edges_data:
        return 0.0, 0.0, None

    probs = np.empty(len(edges_data), dtype=np.float32)
    document_ids = []
    sources = set()

    for i, edge in enumerate(edges_data):
        probs[i] = edge["probability"]
        doc_id = edge.get("document_id")
        if doc_id:
            document_ids.append(doc_id)
        src = edge.get("source")
        if src:
            sources.add(src)

    # Numerically stable: 1 - exp(sum(log(1-p)))
    log_complement = np.log1p(-probs)
    final_prob = -np.expm1(np.sum(log_complement))
    final_prob = float(np.clip(final_prob, 0.0, 1.0))

    evidence_score = float(np.sum(-np.log(1 - probs + EVID_EPS)))

    if final_prob < min_prob:
        return 0.0, 0.0, None

    first = edges_data[0]
    attrs_base = {
        "type": first.get("type", "unknown"),
        "kind": first.get("type", "unknown"),
        "probability": round(final_prob, 4),
        "evidence_score": round(evidence_score, 4),
        "correlation_type": first.get("correlation_type", 0),
        "direction": first.get("direction", "0"),
        "is_directed": first.get("direction", "0") != "0",
        "source": ", ".join(sources) if sources else "aggregated",
        "n_supporting_edges": len(edges_data),
        "n_documents": len(set(document_ids)),
        "aggregated": True,
    }
    return final_prob, evidence_score, attrs_base


def build_aggregated_path(path, year=None):
    """Insert '<year>_aggregated' before the suffix: foo.bar.pkl ->
    foo.bar_<year>_aggregated.pkl."""
    p = Path(path)
    year_part = f"_{year}" if year else ""
    if p.suffix:
        return p.with_name(f"{p.stem}_aggregated{year_part}").with_suffix(p.suffix)
    # No suffix; just append
    return p.with_name(f"{p.name}_aggregated{year_part}")


def aggregate_by_type(kg, min_prob=0.0, year_attr="year"):
    """Aggregate edges per (u, v, type, correlation_type, direction).

    - Exclude edges with year None or -1 before aggregation.
    - Assign the smallest remaining year (if any) to the aggregated edge.
    - Do NOT collapse to a single best type; keep one aggregated edge per group.
    Returns a new KnowledgeGraph.
    """
    agg_kg = KnowledgeGraph()

    # aggregator.py (inside aggregate_by_type)

    # Copy nodes
    for n, ndata in tqdm(
        kg.nodes(data=True), total=kg.number_of_nodes(), desc="Copying nodes"
    ):
        agg_kg.add_node(n, **(ndata.copy() if isinstance(ndata, dict) else {}))

    # Group edges
    edge_groups = defaultdict(list)
    for u, v, _k, data in tqdm(
        kg.edges(keys=True, data=True),
        total=kg.number_of_edges(),
        desc="Collecting edges",
    ):
        direction = data.get("direction", "0")
        uu, vv = ordered_pair(u, v) if direction == "0" else (u, v)
        group_key = (
            uu,
            vv,
            data.get("type", "unknown"),
            data.get("correlation_type", 0),
            direction,
        )
        edge_groups[group_key].append(data)

    # Aggregate each group
    for (u, v, _edge_type, _corr, _direction), edges_data in tqdm(
        edge_groups.items(), total=len(edge_groups), desc="Aggregating groups"
    ):
        # Filter invalid years and collect valid years
        filtered = []
        valid_years = []
        for e in edges_data:
            y = e.get(year_attr)
            if y is None or y == -1:
                continue
            filtered.append(e)
            valid_years.append(y)

        # If no valid edges remain after excluding None/-1, skip this group entirely
        if not filtered:
            continue

        # Compute PSR aggregation
        _, _, attrs_base = aggregate_edge_probabilities(filtered, min_prob=min_prob)
        if attrs_base is None:
            continue

        # Assign smallest valid year
        min_year = min(valid_years)
        attrs = dict(attrs_base)
        attrs[year_attr] = min_year

        agg_kg.add_edge(u, v, **attrs)

    # Remove nodes with degree 0
    agg_kg.remove_isolates()

    return agg_kg
