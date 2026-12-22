# generate_availability_trackb_examples.py
from __future__ import annotations

import argparse
import json
import math
import os
import random
from collections.abc import Iterable
from string import ascii_uppercase
from typing import Any

from knowledge_graph import KnowledgeGraph

LETTERS = list(ascii_uppercase)
base = LETTERS.copy()

for y in "AB":
    LETTERS.extend(f"{y}{x}" for x in base)


def node_name(n: tuple[str, str]) -> str:
    return str(n[0])


def node_type(n: tuple[str, str]) -> str:
    return str(n[1])


def default_relation_definition(rel: str) -> str:
    return f"The relation '{rel}' links a head entity to a tail entity in this biomedical KG."


def load_relation_definitions(path: str | None) -> dict[str, str]:
    if path is None:
        return {}
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        return {}
    return {k: v for k, v in raw.items() if isinstance(k, str) and isinstance(v, str)}


def get_node_extname(
    kg: KnowledgeGraph,
    n: tuple[str, str],
    extname_attr: str | None,
) -> str | None:
    if not extname_attr:
        return None
    ext = kg.nodes[n].get(extname_attr)
    return None if ext is None else str(ext)


def serialize_node(
    kg: KnowledgeGraph,
    n: tuple[str, str],
    extname_attr: str | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "node_id": [node_name(n), node_type(n)],
        "id": f"{node_name(n)} ({node_type(n)})",
        "name": node_name(n),
        "type": node_type(n),
    }
    ext = get_node_extname(kg, n, extname_attr)
    if ext is not None:
        rec["ext_name"] = ext
        rec["extended_name"] = ext
    return rec


def render_node(
    kg: KnowledgeGraph,
    n: tuple[str, str],
    extname_attr: str | None = None,
) -> str:
    nm = node_name(n)
    tp = node_type(n)
    ext = get_node_extname(kg, n, extname_attr)
    if ext and ext != nm:
        return f"{nm} / {ext} ({tp})"
    return f"{nm} ({tp})"


def serialize_context_edge(
    kg: KnowledgeGraph,
    *,
    center: tuple[str, str],
    src: tuple[str, str],
    rel: str,
    dst: tuple[str, str],
    extname_attr: str | None,
) -> dict[str, Any]:
    return {
        "source": serialize_node(kg, src, extname_attr),
        "relation": rel,
        "target": serialize_node(kg, dst, extname_attr),
        "center_role": "source" if src == center else "target",
        "rendered": (
            f"{render_node(kg, src, extname_attr)} -[{rel}]-> "
            f"{render_node(kg, dst, extname_attr)}"
        ),
    }


def iter_incident_edges_capped(
    kg: KnowledgeGraph,
    center: tuple[str, str],
    *,
    split_value: str,
    cap: int,
) -> Iterable[tuple[tuple[str, str], str, tuple[str, str]]]:
    if cap <= 0:
        return

    seen: set[tuple[tuple[str, str], str, tuple[str, str]]] = set()
    yielded = 0

    for u, v, _k, data in kg.out_edges(center, keys=True, data=True):
        if data.get("split") != split_value:
            continue
        rel = data.get("type")
        if not isinstance(rel, str):
            continue
        sig = (u, rel, v)
        if sig in seen:
            continue
        seen.add(sig)
        yield sig
        yielded += 1
        if yielded >= cap:
            return

    for u, v, _k, data in kg.in_edges(center, keys=True, data=True):
        if data.get("split") != split_value:
            continue
        rel = data.get("type")
        if not isinstance(rel, str):
            continue
        sig = (u, rel, v)
        if sig in seen:
            continue
        seen.add(sig)
        yield sig
        yielded += 1
        if yielded >= cap:
            return


def get_1hop_context_edge_records(
    kg: KnowledgeGraph,
    center: tuple[str, str],
    *,
    split_value: str,
    cap: int,
    extname_attr: str | None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for src, rel, dst in iter_incident_edges_capped(
        kg,
        center,
        split_value=split_value,
        cap=cap,
    ):
        out.append(
            serialize_context_edge(
                kg,
                center=center,
                src=src,
                rel=rel,
                dst=dst,
                extname_attr=extname_attr,
            )
        )
    return out


def compute_train_degree_and_neighbors(
    kg: KnowledgeGraph,
    split_value: str = "train",
) -> tuple[dict[Any, int], dict[Any, int]]:
    deg = dict.fromkeys(kg.nodes, 0)
    neigh: dict[Any, set[Any]] = {n: set() for n in kg.nodes}
    for u, v, _k, data in kg.edges(keys=True, data=True):
        if data.get("split") != split_value:
            continue
        deg[u] += 1
        deg[v] += 1
        neigh[u].add(v)
        neigh[v].add(u)
    uniq_nb = {n: len(neigh[n]) for n in kg.nodes}
    return deg, uniq_nb


def percentile_rank_within_type(
    values: dict[Any, float],
    types: dict[Any, str],
) -> dict[Any, float]:
    by_type: dict[str, list[tuple[Any, float]]] = {}
    for n, v in values.items():
        by_type.setdefault(types[n], []).append((n, v))

    out: dict[Any, float] = {}
    for t, items in by_type.items():
        items_sorted = sorted(items, key=lambda x: x[1])
        m = len(items_sorted)
        if m == 1:
            out[items_sorted[0][0]] = 0.5
            continue

        i = 0
        while i < m:
            j = i + 1
            while j < m and items_sorted[j][1] == items_sorted[i][1]:
                j += 1
            pct = ((i + j - 1) / 2) / (m - 1)
            for k in range(i, j):
                out[items_sorted[k][0]] = pct
            i = j
    return out


def compute_node_availability_features(
    kg: KnowledgeGraph,
    split_value: str = "train",
    score_kind: str = "current",
) -> dict[str, Any]:
    """Compute raw and rank-based node availability features.

    score_kind controls which scalar score is used for sampling / matching:
      - current: the legacy score, mean(degree percentile, unique-neighbor percentile)
      - degree_percentile: within-type percentile rank of train degree only

    Percentile ranks are computed within node type so high-degree entity types do not
    dominate lower-degree types.
    """
    node_types = {n: node_type(n) for n in kg.nodes}
    deg, uniq_nb = compute_train_degree_and_neighbors(kg, split_value=split_value)

    # Ranking raw counts is equivalent to ranking log1p(count): log1p is strictly
    # monotonic and preserves both ordering and ties. Keep the raw counts so the
    # exported JSONL is interpretable and the score definition is explicit.
    pct_deg = percentile_rank_within_type(
        {n: float(deg[n]) for n in kg.nodes},
        node_types,
    )
    pct_nb = percentile_rank_within_type(
        {n: float(uniq_nb[n]) for n in kg.nodes},
        node_types,
    )
    current_score = {n: 0.5 * pct_deg[n] + 0.5 * pct_nb[n] for n in kg.nodes}
    degree_percentile_score = dict(pct_deg)

    if score_kind == "current":
        selected_score = current_score
    elif score_kind == "degree_percentile":
        selected_score = degree_percentile_score
    elif score_kind == "degree_log":
        selected_score = {
            n: math.log10(deg[n]) if (deg[n] != 0) else -1 for n in kg.nodes
        }
    else:
        raise ValueError(f"Unknown availability score_kind: {score_kind}")

    return {
        "score_kind": score_kind,
        "score": selected_score,
        "train_degree": deg,
        "train_uniq_nb": uniq_nb,
        "degree_percentile_rank": pct_deg,
        "uniq_nb_percentile_rank": pct_nb,
        "current_score": current_score,
        "degree_percentile_score": degree_percentile_score,
    }


def compute_node_availability_scores(
    kg: KnowledgeGraph,
    split_value: str = "train",
    score_kind: str = "current",
) -> dict[Any, float]:
    return compute_node_availability_features(
        kg,
        split_value=split_value,
        score_kind=score_kind,
    )["score"]


def node_availability_record(n: Any, node_features: dict[str, Any]) -> dict[str, Any]:
    train_degree = int(node_features["train_degree"][n])
    train_uniq_nb = int(node_features["train_uniq_nb"][n])
    return {
        # Selected scalar used by this run for sampling / matching.
        "availability_score": float(node_features["score"][n]),
        "availability_score_kind": str(node_features["score_kind"]),
        # Raw availability observables.
        "train_degree": train_degree,
        "train_uniq_nb": train_uniq_nb,
        "train_unique_neighbors": train_uniq_nb,
        # Component ranks and named score variants.
        "degree_percentile_rank": float(node_features["degree_percentile_rank"][n]),
        "uniq_nb_percentile_rank": float(node_features["uniq_nb_percentile_rank"][n]),
        "unique_neighbor_percentile_rank": float(
            node_features["uniq_nb_percentile_rank"][n]
        ),
        "current_availability_score": float(node_features["current_score"][n]),
        "degree_percentile_availability_score": float(
            node_features["degree_percentile_score"][n]
        ),
    }


def value_for_focus_role(
    head_value: float, tail_value: float, focus_role: str
) -> float:
    if focus_role == "head":
        return head_value
    if focus_role == "tail":
        return tail_value
    if focus_role == "both":
        return 0.5 * (head_value + tail_value)
    raise ValueError(f"Unknown focus_role: {focus_role}")


def relation_test_triples(
    kg: KnowledgeGraph,
    relation: str,
) -> list[tuple[Any, str, Any]]:
    out: list[tuple[Any, str, Any]] = []
    seen = set()
    for u, v, _k, data in kg.edges(keys=True, data=True):
        if data.get("split") != "test":
            continue
        if data.get("type") != relation:
            continue
        tr = (u, relation, v)
        if tr not in seen:
            seen.add(tr)
            out.append(tr)
    return out


def quantile(xs: list[float], q: float) -> float:
    if not xs:
        raise ValueError("Empty list")
    ys = sorted(xs)
    idx = q * (len(ys) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return ys[lo]
    frac = idx - lo
    return ys[lo] * (1 - frac) + ys[hi] * frac


def score_relation_triples_by_availability(
    kg: KnowledgeGraph,
    relation: str,
    node_score: dict[Any, float],
    focus_role: str = "tail",
    node_features: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    triples = relation_test_triples(kg, relation)
    scored: list[dict[str, Any]] = []

    for h, r, t in triples:
        hs = node_score[h]
        ts = node_score[t]
        focus_score = value_for_focus_role(float(hs), float(ts), focus_role)

        rec: dict[str, Any] = {
            "triple": (h, r, t),
            "head_score": hs,
            "tail_score": ts,
            "focus_score": focus_score,
        }

        if node_features is not None:
            h_deg = int(node_features["train_degree"][h])
            t_deg = int(node_features["train_degree"][t])
            h_nb = int(node_features["train_uniq_nb"][h])
            t_nb = int(node_features["train_uniq_nb"][t])
            h_deg_pct = float(node_features["degree_percentile_rank"][h])
            t_deg_pct = float(node_features["degree_percentile_rank"][t])
            h_nb_pct = float(node_features["uniq_nb_percentile_rank"][h])
            t_nb_pct = float(node_features["uniq_nb_percentile_rank"][t])
            h_current = float(node_features["current_score"][h])
            t_current = float(node_features["current_score"][t])
            h_degree_percentile = float(node_features["degree_percentile_score"][h])
            t_degree_percentile = float(node_features["degree_percentile_score"][t])

            rec.update(
                {
                    "availability_score_kind": str(node_features["score_kind"]),
                    "head_train_degree": h_deg,
                    "tail_train_degree": t_deg,
                    "focus_train_degree": value_for_focus_role(
                        float(h_deg), float(t_deg), focus_role
                    ),
                    "head_deg": h_deg,
                    "tail_deg": t_deg,
                    "focus_deg": value_for_focus_role(
                        float(h_deg), float(t_deg), focus_role
                    ),
                    "head_train_uniq_nb": h_nb,
                    "tail_train_uniq_nb": t_nb,
                    "focus_train_uniq_nb": value_for_focus_role(
                        float(h_nb), float(t_nb), focus_role
                    ),
                    "head_uniq_nb": h_nb,
                    "tail_uniq_nb": t_nb,
                    "focus_uniq_nb": value_for_focus_role(
                        float(h_nb), float(t_nb), focus_role
                    ),
                    "head_train_unique_neighbors": h_nb,
                    "tail_train_unique_neighbors": t_nb,
                    "focus_train_unique_neighbors": value_for_focus_role(
                        float(h_nb), float(t_nb), focus_role
                    ),
                    "head_degree_percentile_rank": h_deg_pct,
                    "tail_degree_percentile_rank": t_deg_pct,
                    "focus_degree_percentile_rank": value_for_focus_role(
                        h_deg_pct, t_deg_pct, focus_role
                    ),
                    "head_uniq_nb_percentile_rank": h_nb_pct,
                    "tail_uniq_nb_percentile_rank": t_nb_pct,
                    "focus_uniq_nb_percentile_rank": value_for_focus_role(
                        h_nb_pct, t_nb_pct, focus_role
                    ),
                    "head_current_score": h_current,
                    "tail_current_score": t_current,
                    "focus_current_score": value_for_focus_role(
                        h_current, t_current, focus_role
                    ),
                    "head_degree_percentile_score": h_degree_percentile,
                    "tail_degree_percentile_score": t_degree_percentile,
                    "focus_degree_percentile_score": value_for_focus_role(
                        h_degree_percentile,
                        t_degree_percentile,
                        focus_role,
                    ),
                }
            )

        scored.append(rec)

    return scored


def availability_bin_index(
    score: float,
    num_bins: int,
    min_score: float = 0.0,
    max_score: float = 1.0,
) -> int:
    if num_bins <= 0:
        raise ValueError("num_bins must be positive")
    if max_score <= min_score:
        raise ValueError("max_score must be greater than min_score")
    if score <= min_score:
        return 0
    if score >= max_score:
        return num_bins - 1
    scaled = (score - min_score) / (max_score - min_score)
    return min(num_bins - 1, max(0, int(math.floor(scaled * num_bins))))


def availability_bin_bounds(
    bin_idx: int,
    num_bins: int,
    min_score: float = 0.0,
    max_score: float = 1.0,
) -> tuple[float, float, str]:
    width = (max_score - min_score) / num_bins
    start = min_score + bin_idx * width
    end = max_score if bin_idx == num_bins - 1 else start + width
    label = f"bin_{bin_idx:02d}_{start:.3f}-{end:.3f}"
    return start, end, label


def with_availability_bin_fields(
    rec: dict[str, Any],
    *,
    num_bins: int,
    min_score: float,
    max_score: float,
) -> dict[str, Any]:
    out = dict(rec)
    bin_idx = availability_bin_index(
        float(rec["focus_score"]),
        num_bins=num_bins,
        min_score=min_score,
        max_score=max_score,
    )
    start, end, label = availability_bin_bounds(
        bin_idx,
        num_bins=num_bins,
        min_score=min_score,
        max_score=max_score,
    )
    out["availability_bin_idx"] = bin_idx
    out["availability_bin_start"] = start
    out["availability_bin_end"] = end
    out["availability_bin_label"] = label
    return out


def sample_records_uniform_by_availability(
    scored: list[dict[str, Any]],
    *,
    n_examples: int,
    seed: int,
    num_bins: int = 10,
    min_score: float = 0.0,
    max_score: float = 1.0,
) -> list[dict[str, Any]]:
    """Approximate uniform sampling over availability with deterministic bins.

    The KG has a finite, relation-specific set of test triples, so exact
    continuous uniform sampling is not possible. This samples round-
    robin across availability bins after shuffling within each bin.
    Sparse bins contribute what they can; remaining budget is filled
    from non-empty bins.
    """
    if n_examples <= 0:
        return []
    if num_bins <= 0:
        raise ValueError("num_bins must be positive")

    rng = random.Random(seed)
    bins: list[list[dict[str, Any]]] = [[] for _ in range(num_bins)]

    for rec in scored:
        score = float(rec["focus_score"])
        if score < min_score or score > max_score:
            continue
        rec_binned = with_availability_bin_fields(
            rec,
            num_bins=num_bins,
            min_score=min_score,
            max_score=max_score,
        )
        bins[rec_binned["availability_bin_idx"]].append(rec_binned)

    for b in bins:
        rng.shuffle(b)

    bin_order = list(range(num_bins))
    rng.shuffle(bin_order)

    selected: list[dict[str, Any]] = []
    while len(selected) < n_examples:
        made_progress = False
        for bin_idx in bin_order:
            if len(selected) >= n_examples:
                break
            if not bins[bin_idx]:
                continue
            selected.append(bins[bin_idx].pop())
            made_progress = True
        if not made_progress:
            break

    return selected


def split_relation_triples_by_availability(
    kg: KnowledgeGraph,
    relation: str,
    node_score: dict[Any, float],
    q_low: float = 0.25,
    q_high: float = 0.75,
    focus_role: str = "tail",
    node_features: dict[str, Any] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    scored = score_relation_triples_by_availability(
        kg,
        relation,
        node_score,
        focus_role=focus_role,
        node_features=node_features,
    )

    if not scored:
        return {"high": [], "low": [], "mid": []}

    fs_all = [x["focus_score"] for x in scored]
    lo_thr = quantile(fs_all, q_low)
    hi_thr = quantile(fs_all, q_high)

    high, low, mid = [], [], []
    for rec in scored:
        fs = rec["focus_score"]
        if fs >= hi_thr:
            high.append(rec)
        elif fs <= lo_thr:
            low.append(rec)
        else:
            mid.append(rec)
    return {"high": high, "low": low, "mid": mid}


def build_nodes_by_type(kg: KnowledgeGraph) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = {}
    for n in kg.nodes:
        out.setdefault(node_type(n), []).append(n)
    return out


class PositiveTailCache:
    def __init__(
        self,
        kg: KnowledgeGraph,
        allowed_splits: frozenset[str],
    ) -> None:
        self.kg = kg
        self.allowed_splits = allowed_splits
        self._cache: dict[tuple[Any, str], set[Any]] = {}

    def get_pos_tails(self, h: Any, rel: str) -> set[Any]:
        key = (h, rel)
        if key in self._cache:
            return self._cache[key]
        tails: set[Any] = set()
        for _u, v, _k, data in self.kg.out_edges(h, keys=True, data=True):
            if data.get("type") == rel and data.get("split") in self.allowed_splits:
                tails.add(v)
        self._cache[key] = tails
        return tails


def neighbors_any_direction_capped(
    kg: KnowledgeGraph,
    n: Any,
    split_value: str,
    cap: int,
) -> set[Any]:
    nb: set[Any] = set()
    for _u, v, _k, data in kg.out_edges(n, keys=True, data=True):
        if data.get("split") != split_value:
            continue
        nb.add(v)
        if len(nb) >= cap:
            return nb
    for u, _v, _k, data in kg.in_edges(n, keys=True, data=True):
        if data.get("split") != split_value:
            continue
        nb.add(u)
        if len(nb) >= cap:
            return nb
    return nb


def nodes_within_k_hops_capped(
    kg: KnowledgeGraph,
    start: Any,
    split_value: str,
    k: int,
    max_neighbors_per_node: int,
    max_visited: int,
) -> set[Any]:
    visited: set[Any] = {start}
    frontier: set[Any] = {start}
    for _ in range(k):
        nxt: set[Any] = set()
        for x in frontier:
            for y in neighbors_any_direction_capped(
                kg,
                x,
                split_value,
                max_neighbors_per_node,
            ):
                if y not in visited:
                    visited.add(y)
                    nxt.add(y)
                    if len(visited) >= max_visited:
                        visited.discard(start)
                        return visited
        frontier = nxt
        if not frontier:
            break
    visited.discard(start)
    return visited


def filter_nodes_by_availability(
    pool: list[Any],
    *,
    node_score: dict[Any, float],
    gold_score: float,
    mode: str,
    window: float = 0.05,
    expand_window: bool = False,
    min_size: int = 1,
) -> list[Any]:
    if mode == "strata":
        if gold_score >= 0.75:
            return [x for x in pool if node_score[x] >= 0.75]
        if gold_score <= 0.25:
            return [x for x in pool if node_score[x] <= 0.25]
        return [x for x in pool if 0.25 < node_score[x] < 0.75]

    if mode != "window":
        raise ValueError(f"Unknown availability match mode: {mode}")

    w = max(0.0, float(window))
    filtered = [x for x in pool if abs(node_score[x] - gold_score) <= w]
    while expand_window and len(filtered) < min_size and w < 1.0:
        w = min(1.0, max(w * 2.0, w + 1e-6))
        filtered = [x for x in pool if abs(node_score[x] - gold_score) <= w]
    return filtered


def sample_candidates(
    kg: KnowledgeGraph,
    triple: tuple[Any, str, Any],
    *,
    nodes_by_type: dict[str, list[Any]],
    pos_cache: PositiveTailCache,
    regime: str,
    rng: random.Random,
    ctx_deg: dict[Any, int],
    node_score: dict[Any, float],
    match_availability: bool,
    availability_match_mode: str = "strata",
    availability_match_window: float = 0.05,
    split_for_hardness: str = "train",
    max_neighbors_per_node: int = 500,
    max_visited: int = 20000,
    num_hard: int = 10,
    num_total: int = 20,
    require_candidate_context: bool = True,
) -> list[Any]:
    h, rel, t_gold = triple
    tail_t = node_type(t_gold)
    pos_tails = set(pos_cache.get_pos_tails(h, rel))
    pos_tails.add(t_gold)

    pool = [
        x
        for x in nodes_by_type[tail_t]
        if x not in pos_tails
        and (not require_candidate_context or ctx_deg.get(x, 0) > 0)
    ]

    if match_availability:
        gold_tail_score = node_score[t_gold]
        pool_av = filter_nodes_by_availability(
            pool,
            node_score=node_score,
            gold_score=gold_tail_score,
            mode=availability_match_mode,
            window=availability_match_window,
            expand_window=True,
            min_size=num_total - 1,
        )
        if len(pool_av) >= num_total - 1:
            pool = pool_av

    if len(pool) < num_total - 1:
        raise RuntimeError(f"Insufficient pool for {triple}: {len(pool)}")

    if regime == "RAND":
        negs = rng.sample(pool, num_total - 1)
        return [t_gold] + negs

    if regime != "MIXED":
        raise ValueError(f"Unknown regime: {regime}")

    hard2 = nodes_within_k_hops_capped(
        kg,
        h,
        split_value=split_for_hardness,
        k=2,
        max_neighbors_per_node=max_neighbors_per_node,
        max_visited=max_visited,
    )
    hard3 = nodes_within_k_hops_capped(
        kg,
        h,
        split_value=split_for_hardness,
        k=3,
        max_neighbors_per_node=max_neighbors_per_node,
        max_visited=max_visited,
    )
    hard = hard2 if len(hard2) >= num_hard else hard3
    hard = [
        x
        for x in hard
        if node_type(x) == tail_t
        and x not in pos_tails
        and (not require_candidate_context or ctx_deg.get(x, 0) > 0)
    ]

    if match_availability:
        gold_tail_score = node_score[t_gold]
        hard = filter_nodes_by_availability(
            hard,
            node_score=node_score,
            gold_score=gold_tail_score,
            mode=availability_match_mode,
            window=availability_match_window,
            expand_window=False,
        )

    hard = list(set(hard))
    rng.shuffle(hard)

    negatives: list[Any] = []
    negatives.extend(hard[:num_hard])
    n_needed = num_total - len(negatives) - 1
    pool_rem = [x for x in pool if x not in set(negatives)]
    negatives.extend(rng.sample(pool_rem, n_needed))
    return [t_gold] + negatives


def compute_split_degree(kg: KnowledgeGraph, split_value: str) -> dict[Any, int]:
    deg = dict.fromkeys(kg.nodes, 0)
    for u, v, _k, data in kg.edges(keys=True, data=True):
        if data.get("split") == split_value:
            deg[u] += 1
            deg[v] += 1
    return deg


def sha1_hex(s: str) -> str:
    import hashlib

    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def generate_examples(
    kg: KnowledgeGraph,
    relation: str,
    bucket: str | None,
    regime: str,
    out_path: str,
    n_examples: int,
    seed: int = 13,
    extname_attr: str | None = None,
    match_candidate_availability: bool = True,
    candidate_availability_match_mode: str = "auto",
    candidate_availability_match_window: float = 0.05,
    relation_definitions: dict[str, str] | None = None,
    context_split: str = "train",
    kh: int = 30,
    kc: int = 5,
    candidates_hard: int = 10,
    candidates_total: int = 20,
    availability_sampling: str = "bucket",
    availability_focus_role: str = "tail",
    availability_score_kind: str = "current",
    availability_bins: int = 10,
    availability_min_score: float = 0.0,
    availability_max_score: float = 1.0,
    availability_oversample_factor: float = 3.0,
    query_selection: str = "context_feasible",
    known_positive_splits: frozenset[str] = frozenset({"train"}),
):
    node_features = compute_node_availability_features(
        kg,
        split_value="train",
        score_kind=availability_score_kind,
    )
    node_score = node_features["score"]
    if candidate_availability_match_mode == "auto":
        candidate_availability_match_mode = (
            "window" if availability_sampling == "uniform" else "strata"
        )

    if availability_sampling == "bucket":
        if bucket is None:
            raise ValueError("--bucket is required when --availability-sampling=bucket")
        bucketed = split_relation_triples_by_availability(
            kg,
            relation,
            node_score,
            q_low=0.25,
            q_high=0.75,
            focus_role=availability_focus_role,
            node_features=node_features,
        )
        triples_scored = [
            with_availability_bin_fields(
                rec,
                num_bins=availability_bins,
                min_score=availability_min_score,
                max_score=availability_max_score,
            )
            for rec in bucketed[bucket]
            if availability_min_score
            <= float(rec["focus_score"])
            <= availability_max_score
        ]
        rng = random.Random(seed)
        rng.shuffle(triples_scored)
        triples_scored = triples_scored[:n_examples]
    elif availability_sampling == "uniform":
        all_scored = score_relation_triples_by_availability(
            kg,
            relation,
            node_score,
            focus_role=availability_focus_role,
            node_features=node_features,
        )
        sample_budget = max(
            n_examples,
            int(math.ceil(n_examples * max(1.0, availability_oversample_factor))),
        )
        triples_scored = sample_records_uniform_by_availability(
            all_scored,
            n_examples=sample_budget,
            seed=seed,
            num_bins=availability_bins,
            min_score=availability_min_score,
            max_score=availability_max_score,
        )
    else:
        raise ValueError(f"Unknown availability_sampling: {availability_sampling}")

    ctx_deg = compute_split_degree(kg, context_split)
    nodes_by_type = build_nodes_by_type(kg)
    if query_selection not in {"all_queries", "context_feasible"}:
        raise ValueError(f"Unknown query_selection: {query_selection}")
    pos_cache = PositiveTailCache(kg, allowed_splits=known_positive_splits)

    rel_defs = relation_definitions or {}
    rel_def = rel_defs.get(relation, default_relation_definition(relation))

    availability_selection_label = (
        str(bucket)
        if availability_sampling == "bucket"
        else f"uniform_{availability_bins}bins"
    )

    with open(out_path, "w", encoding="utf-8") as f:
        written = 0
        for rec in triples_scored:
            h, r, t = rec["triple"]
            ctx_feasible = (ctx_deg.get(h, 0) > 0) and (ctx_deg.get(t, 0) > 0)

            seed_cand = int(
                sha1_hex(f"{seed}|{availability_selection_label}|{regime}|{h}|{r}|{t}")[
                    :8
                ],
                16,
            )
            rng_cand = random.Random(seed_cand)

            try:
                base_candidate_set = sample_candidates(
                    kg,
                    (h, r, t),
                    nodes_by_type=nodes_by_type,
                    pos_cache=pos_cache,
                    regime=regime,
                    rng=rng_cand,
                    ctx_deg=ctx_deg,
                    node_score=node_score,
                    match_availability=match_candidate_availability,
                    availability_match_mode=candidate_availability_match_mode,
                    availability_match_window=candidate_availability_match_window,
                    split_for_hardness=context_split,
                    num_hard=candidates_hard,
                    num_total=candidates_total,
                    require_candidate_context=query_selection == "context_feasible",
                )
            except Exception:
                continue

            ctx_feasible = (ctx_deg.get(h, 0) > 0) and all(
                ctx_deg.get(candidate, 0) > 0 for candidate in base_candidate_set
            )
            if query_selection == "context_feasible" and not ctx_feasible:
                continue

            # Keep the old behavior of exporting one labeled A-T ordering,
            # but also export the unshuffled base candidate set for eval reuse.
            cands = list(base_candidate_set)
            rng_shuf = random.Random(seed_cand ^ 0xABCDEF)
            rng_shuf.shuffle(cands)

            gold_pos = cands.index(t)
            gold_letter = LETTERS[gold_pos]

            head_context_edges = get_1hop_context_edge_records(
                kg,
                h,
                split_value=context_split,
                cap=kh,
                extname_attr=extname_attr,
            )
            gold_tail_context_edges = get_1hop_context_edge_records(
                kg,
                t,
                split_value=context_split,
                cap=kc,
                extname_attr=extname_attr,
            )

            obj = {
                # Eval-compatible fields
                "record_type": "candidate_set",
                "qid": f"{h}|{r}|{t}",
                "relation": relation,
                "relation_definition": rel_def,
                "tail_type": node_type(t),
                "regime": regime,
                "condition": "NAME_1HOPCTX",
                "condition_use_context": True,
                "condition_use_placeholders": False,
                "shuffle": 0,
                "source_seed": seed,
                "candidate_seed": seed_cand,
                "context_split": context_split,
                "query_selection": query_selection,
                "missing_context_policy": (
                    "require_all_nonempty"
                    if query_selection == "context_feasible"
                    else "explicit_sentinel:(no training context)"
                ),
                "known_positive_splits": sorted(known_positive_splits),
                "known_positive_snapshot": (
                    f"{context_split}-only:" + ",".join(sorted(known_positive_splits))
                ),
                "original_ctx_feasible": ctx_feasible,
                "head": {
                    **serialize_node(kg, h, extname_attr=extname_attr),
                    **node_availability_record(h, node_features),
                },
                "head_context_edges": head_context_edges,
                "gold_tail": {
                    **serialize_node(kg, t, extname_attr=extname_attr),
                    **node_availability_record(t, node_features),
                },
                "gold_tail_context_edges": gold_tail_context_edges,
                "gold_letter": gold_letter,
                "base_candidates_unshuffled": [
                    {
                        **serialize_node(kg, cand, extname_attr=extname_attr),
                        **node_availability_record(cand, node_features),
                    }
                    for cand in base_candidate_set
                ],
                "candidate_count": len(cands),
                "candidates": [
                    {
                        "letter": LETTERS[i],
                        **node_availability_record(cand, node_features),
                        "is_gold": cand == t,
                        "context_edges": get_1hop_context_edge_records(
                            kg,
                            cand,
                            split_value=context_split,
                            cap=kc,
                            extname_attr=extname_attr,
                        ),
                        **serialize_node(kg, cand, extname_attr=extname_attr),
                    }
                    for i, cand in enumerate(cands)
                ],
                # Backward-compatible existing fields
                "availability_bucket": (
                    bucket
                    if availability_sampling == "bucket"
                    else rec.get("availability_bin_label")
                ),
                "availability_sampling": availability_sampling,
                "availability_focus_role": availability_focus_role,
                "availability_score_kind": availability_score_kind,
                "availability_num_bins": availability_bins,
                "availability_bin_idx": rec.get("availability_bin_idx"),
                "availability_bin_start": rec.get("availability_bin_start"),
                "availability_bin_end": rec.get("availability_bin_end"),
                "availability_bin_label": rec.get("availability_bin_label"),
                "availability_min_score": availability_min_score,
                "availability_max_score": availability_max_score,
                "availability_oversample_factor": availability_oversample_factor,
                "gold_availability_score": rec["focus_score"],
                "gold_availability_score_kind": availability_score_kind,
                "gold_current_score": rec.get("focus_current_score"),
                "gold_degree_percentile_score": rec.get(
                    "focus_degree_percentile_score"
                ),
                "gold_degree_percentile_rank": rec.get("focus_degree_percentile_rank"),
                "candidate_availability_match_mode": candidate_availability_match_mode,
                "candidate_availability_match_window": candidate_availability_match_window,
                "candidate_regime": regime,
                "ctx_feasible": ctx_feasible,
                "head_score": rec["head_score"],
                "tail_score": rec["tail_score"],
                "focus_score": rec["focus_score"],
                **{
                    key: rec[key]
                    for key in (
                        "head_train_degree",
                        "tail_train_degree",
                        "focus_train_degree",
                        "head_deg",
                        "tail_deg",
                        "focus_deg",
                        "head_train_uniq_nb",
                        "tail_train_uniq_nb",
                        "focus_train_uniq_nb",
                        "head_uniq_nb",
                        "tail_uniq_nb",
                        "focus_uniq_nb",
                        "head_train_unique_neighbors",
                        "tail_train_unique_neighbors",
                        "focus_train_unique_neighbors",
                        "head_degree_percentile_rank",
                        "tail_degree_percentile_rank",
                        "focus_degree_percentile_rank",
                        "head_uniq_nb_percentile_rank",
                        "tail_uniq_nb_percentile_rank",
                        "focus_uniq_nb_percentile_rank",
                        "head_current_score",
                        "tail_current_score",
                        "focus_current_score",
                        "head_degree_percentile_score",
                        "tail_degree_percentile_score",
                        "focus_degree_percentile_score",
                    )
                    if key in rec
                },
            }

            f.write(json.dumps(obj) + "\n")
            written += 1
            if written >= n_examples:
                break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg-path", required=True)
    ap.add_argument("--relation", required=True)
    ap.add_argument(
        "--availability-sampling",
        choices=["bucket", "uniform"],
        default="bucket",
        help="Use the legacy high/low/mid strata or sample approximately uniformly over availability.",
    )
    ap.add_argument(
        "--bucket",
        choices=["high", "low", "mid"],
        default=None,
        help="Required only when --availability-sampling=bucket.",
    )
    ap.add_argument(
        "--availability-focus-role",
        choices=["head", "tail", "both"],
        default="tail",
        help="Which endpoint availability score to sample/bin by.",
    )
    ap.add_argument(
        "--availability-score-kind",
        choices=["current", "degree_percentile", "degree_log"],
        default="current",
        help=(
            "Scalar availability score used for sampling/binning and negative matching. "
            "current is the legacy mean of degree and unique-neighbor percentile ranks; "
            "degree_percentile uses only the within-type percentile rank of train degree."
        ),
    )
    ap.add_argument("--availability-bins", type=int, default=10)
    ap.add_argument("--availability-min-score", type=float, default=0.0)
    ap.add_argument("--availability-max-score", type=float, default=1.0)
    ap.add_argument(
        "--availability-oversample-factor",
        type=float,
        default=3.0,
        help=(
            "In uniform mode, draw extra triples before candidate-set construction "
            "so skipped examples are less likely to distort the final availability distribution."
        ),
    )
    ap.add_argument("--regime", choices=["RAND", "MIXED"], required=True)
    ap.add_argument("--out-path", required=True)
    ap.add_argument("--n-examples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--extname-attr", default=None)
    ap.add_argument("--relation-definitions-json", default=None)
    ap.add_argument("--context-split", default="train")
    ap.add_argument("--kh", type=int, default=30)
    ap.add_argument("--kc", type=int, default=5)
    ap.add_argument("--no-match-candidate-availability", action="store_true")
    ap.add_argument(
        "--candidate-availability-match-mode",
        choices=["auto", "strata", "window"],
        default="auto",
        help=(
            "How negatives are availability-matched to the gold tail. "
            "auto uses strata in bucket mode and a local score window in uniform mode."
        ),
    )
    ap.add_argument(
        "--candidate-availability-match-window",
        type=float,
        default=0.05,
        help="Initial +/- availability window for --candidate-availability-match-mode=window.",
    )
    ap.add_argument("--candidates-hard", type=int, default=10)
    ap.add_argument("--candidates-total", type=int, default=20)
    ap.add_argument(
        "--query-selection",
        choices=["all_queries", "context_feasible"],
        default="context_feasible",
        help="Retain every query with explicit empty context or require all contexts.",
    )
    ap.add_argument(
        "--known-positive-splits",
        nargs="+",
        default=["train"],
        help="Declared non-future edge splits used to define Pos(h,r).",
    )
    args = ap.parse_args()

    if args.availability_sampling == "bucket" and args.bucket is None:
        ap.error("--bucket is required when --availability-sampling=bucket")

    out_dir = os.path.dirname(args.out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    kg = KnowledgeGraph.import_graph(args.kg_path)
    rel_defs = load_relation_definitions(args.relation_definitions_json)

    generate_examples(
        kg=kg,
        relation=args.relation,
        bucket=args.bucket,
        regime=args.regime,
        out_path=args.out_path,
        n_examples=args.n_examples,
        seed=args.seed,
        extname_attr=args.extname_attr,
        match_candidate_availability=not args.no_match_candidate_availability,
        candidate_availability_match_mode=args.candidate_availability_match_mode,
        candidate_availability_match_window=args.candidate_availability_match_window,
        relation_definitions=rel_defs,
        context_split=args.context_split,
        kh=args.kh,
        kc=args.kc,
        candidates_hard=args.candidates_hard,
        candidates_total=args.candidates_total,
        availability_sampling=args.availability_sampling,
        availability_focus_role=args.availability_focus_role,
        availability_score_kind=args.availability_score_kind,
        availability_bins=args.availability_bins,
        availability_min_score=args.availability_min_score,
        availability_max_score=args.availability_max_score,
        availability_oversample_factor=args.availability_oversample_factor,
        query_selection=args.query_selection,
        known_positive_splits=frozenset(args.known_positive_splits),
    )


if __name__ == "__main__":
    main()
