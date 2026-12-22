import argparse
import copy
import hashlib
import json
import os
import pickle
import random
import sys
import warnings
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path

import torch
from torch_geometric.data import Data
from tqdm.auto import tqdm

# Adjust if needed for your project layout
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from ultra import util
from ultra.models import Ultra
from ultra.tasks import build_relation_graph


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--config",
        default=None,
        help="ULTRA config file (required for --model_backend ultra).",
    )
    p.add_argument(
        "--dataset",
        default=None,
        help="ULTRA dataset name (required for --model_backend ultra).",
    )
    p.add_argument(
        "--version",
        type=float,
        default=None,
        help="ULTRA model version (required for --model_backend ultra).",
    )
    p.add_argument("--ckpt", required=True)
    p.add_argument(
        "--model_backend",
        choices=["ultra", "pykeen"],
        default="ultra",
        help="Model backend: 'ultra' (GNN, supports context_restricted) or 'pykeen' (transductive KGE, regular mode only).",
    )
    p.add_argument(
        "--pykeen_dataset",
        default=None,
        help="Path to a pickled PyKEENDataset (required for --model_backend pykeen).",
    )

    p.add_argument("--input_jsonl", required=True, help="Input candidate-set JSONL")
    p.add_argument(
        "--output_jsonl",
        required=True,
        help="Output JSONL with per-record scores/ranks",
    )
    p.add_argument(
        "--metrics_json",
        required=True,
        help="Output JSON with aggregate reranking metrics",
    )
    p.add_argument(
        "--report_json",
        required=True,
        help="Output JSON with leakage/context audit report",
    )

    p.add_argument(
        "--graph_mode",
        choices=["regular", "locally_masked_full", "context_restricted"],
        default="regular",
        help="Use the full graph, a locally masked full graph, or a strictly context-restricted graph.",
    )
    p.add_argument(
        "--expected_context_split",
        default=None,
        help="Optional filter in context_restricted mode, e.g. 'train'. Mismatching records are skipped.",
    )

    p.add_argument(
        "--context_source",
        choices=["jsonl", "sampled"],
        default="jsonl",
        help="In context_restricted mode, use JSONL-provided context or sample fresh train-graph context.",
    )
    p.add_argument(
        "--context_scope",
        choices=["union", "candidate_specific"],
        default="union",
        help="Use one graph for all candidates or one graph per candidate.",
    )
    p.add_argument(
        "--relation_graph_mode",
        choices=["local", "full"],
        default="local",
        help="Rebuild relation_graph from the restricted graph or reuse the full relation_graph.",
    )
    p.add_argument("--head_budget", type=int, default=20)
    p.add_argument("--tail_budget", type=int, default=5)
    p.add_argument(
        "--truncate_tail_budget_by_gold_degree",
        action="store_true",
        help="In sampled context mode, cap tail_budget by gold-tail train degree: min(tail_budget, gold_degree).",
    )
    p.add_argument("--head_mode", choices=["out", "in", "both"], default="both")
    p.add_argument("--tail_mode", choices=["out", "in", "both"], default="both")
    p.add_argument("--remove_query_edge", action="store_true")
    p.add_argument(
        "--allow_empty_context",
        action="store_true",
        help="Retain isolated head/candidate nodes in JSONL context mode instead of skipping empty blocks.",
    )
    p.add_argument("--context_seed", type=int, default=1234)
    p.add_argument(
        "--sampled_context_selection",
        choices=["random", "random_prefix", "highest_degree", "lowest_degree"],
        default="random",
        help=(
            "How to select incident edges when context_source=sampled. "
            "random_prefix creates seeded, budget-nested random subsets."
        ),
    )

    p.add_argument("--candidate_chunk_size", type=int, default=2048)
    p.add_argument("--eval_set_size", type=int, default=20)
    p.add_argument(
        "--availability_metric_score",
        choices=[
            "auto",
            "gold_availability_score",
            "focus_score",
            "tail_score",
            "head_score",
            "gold_current_score",
            "focus_current_score",
            "tail_current_score",
            "head_current_score",
            "gold_degree_percentile_score",
            "focus_degree_percentile_score",
            "tail_degree_percentile_score",
            "head_degree_percentile_score",
            "gold_degree_percentile_rank",
            "focus_degree_percentile_rank",
            "tail_degree_percentile_rank",
            "head_degree_percentile_rank",
        ],
        default="auto",
        help="Record-level availability score used for availability-binned metrics.",
    )
    p.add_argument("--availability_metric_bins", type=int, default=10)
    p.add_argument("--availability_metric_min_score", type=float, default=0.0)
    p.add_argument("--availability_metric_max_score", type=float, default=1.0)
    p.add_argument("--mark_seen_train", action="store_true")
    p.add_argument("--print_top_k", type=int, default=0)
    p.add_argument("--max_examples", type=int, default=10)
    p.add_argument("--gpus", default="[0]")

    return p.parse_args()


def count_lines(path):
    with open(path) as f:
        return sum(1 for line in f if line.strip())


def normalize_regime(regime):
    if regime is None:
        return None
    regime = str(regime).strip().upper()
    aliases = {
        "RAND": "RAND",
        "RANDOM": "RAND",
        "MIX": "MIXED",
        "MIXED": "MIXED",
    }
    return aliases.get(regime, regime)


def normalize_context_split(x):
    if x is None:
        return None
    return str(x).strip().lower()


def get_device(cfg):
    if cfg.train.gpus:
        local_rank = int(os.getenv("LOCAL_RANK", 0))
        return torch.device(f"cuda:{cfg.train.gpus[local_rank]}")
    return torch.device("cpu")


def load_dataset(cfg):
    ds_path = os.path.join(cfg.dataset.root, f"{cfg.dataset.name}.pkl")
    with open(ds_path, "rb") as f:
        dataset = pickle.load(f)
    return dataset


def load_pykeen_dataset(path):
    """Load a PyKEENDataset from a pickle file produced by PyKEENAdapter."""
    with open(path, "rb") as f:
        return pickle.load(f)


def load_pykeen_model(ckpt_path, device):
    """Load a PyKEEN transductive model from a checkpoint file.

    Accepts:
    - A full model object saved with ``torch.save(model, path)``.
    - A dict with a ``"model"`` key containing the model object.
    """
    obj = torch.load(ckpt_path, map_location=device, weights_only=False)
    if hasattr(obj, "score_hrt"):
        model = obj
    elif (
        isinstance(obj, dict) and "model" in obj and hasattr(obj["model"], "score_hrt")
    ):
        model = obj["model"]
    else:
        raise ValueError(
            f"Cannot load PyKEEN model from {ckpt_path!r}. Expected a model object "
            "with a score_hrt() method, or a dict with a 'model' key. "
            "Save with torch.save(model, path)."
        )
    return model.to(device).eval()


def get_device_from_gpus_str(gpus_str):
    """Resolve a torch.device from the --gpus JSON string (e.g. '[0]')."""
    if not gpus_str:
        return torch.device("cpu")
    try:
        gpus = json.loads(gpus_str)
    except (json.JSONDecodeError, TypeError, ValueError):
        return torch.device("cpu")
    if not gpus:
        return torch.device("cpu")
    local_rank = int(os.getenv("LOCAL_RANK", 0))
    gpu_idx = gpus[min(local_rank, len(gpus) - 1)]
    return torch.device(f"cuda:{gpu_idx}")


def score_tail_candidates_pykeen(
    model, h_idx, r_idx, candidate_ids, device, chunk_size
):
    """Score tail candidates using a PyKEEN transductive model.

    Calls ``model.score_hrt(hrt_batch)`` where ``hrt_batch`` is an
    ``(N, 3)`` LongTensor of ``[h, r, t]`` triples.  Returns a
    ``(num_candidates,)`` float tensor of raw model scores.
    """
    scores = []
    with torch.inference_mode():
        for start in range(0, len(candidate_ids), chunk_size):
            end = min(start + chunk_size, len(candidate_ids))
            chunk = candidate_ids[start:end]
            hrt = torch.tensor(
                [[h_idx, r_idx, t] for t in chunk],
                dtype=torch.long,
                device=device,
            )
            s = model.score_hrt(hrt)
            scores.append(s.detach().cpu().squeeze())
    return torch.cat(scores, dim=0).flatten()


def load_unique_candidate_records(input_jsonl):
    seen_keys = {}
    unique_records = []

    duplicate_count = 0
    duplicate_by_regime = Counter()
    skipped_non_candidate = 0
    invalid_json_count = 0
    missing_qid_count = 0
    missing_regime_count = 0
    candidate_raw_count = 0

    total_lines = count_lines(input_jsonl)

    with open(input_jsonl) as fin:
        for line_no, line in enumerate(
            tqdm(fin, total=total_lines, desc="Checking uniqueness by (qid, regime)"),
            start=1,
        ):
            line = line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                invalid_json_count += 1
                warnings.warn(
                    f"Invalid JSON at line {line_no}; skipping. Error: {e}",
                    UserWarning,
                )
                continue

            if record.get("record_type") != "candidate_set":
                skipped_non_candidate += 1
                continue

            candidate_raw_count += 1

            qid = record.get("qid")
            regime = normalize_regime(record.get("regime"))

            if qid is None:
                missing_qid_count += 1
                warnings.warn(
                    f"Missing qid at line {line_no}; keeping record as unique because deduplication is not possible.",
                    UserWarning,
                )
                qid = f"__missing_qid_line_{line_no}"

            if regime is None:
                missing_regime_count += 1
                warnings.warn(
                    f"Missing regime at line {line_no}; using UNKNOWN for deduplication.",
                    UserWarning,
                )
                regime = "UNKNOWN"

            dedup_key = (qid, regime)

            if dedup_key in seen_keys:
                duplicate_count += 1
                duplicate_by_regime[regime] += 1
                warnings.warn(
                    f"Duplicate candidate_set at line {line_no} for key (qid={qid}, regime={regime}). "
                    f"Keeping first occurrence from line {seen_keys[dedup_key]} and skipping this duplicate.",
                    UserWarning,
                )
                continue

            seen_keys[dedup_key] = line_no
            record["qid"] = qid
            record["regime"] = regime
            record["_source_line_no"] = line_no
            unique_records.append(record)

    input_summary = {
        "num_nonempty_lines": total_lines,
        "num_candidate_set_records_raw": candidate_raw_count,
        "num_unique_candidate_set_records": len(unique_records),
        "duplicate_qid_regime_skipped": duplicate_count,
        "duplicate_qid_regime_skipped_by_regime": dict(duplicate_by_regime),
        "non_candidate_records_skipped": skipped_non_candidate,
        "invalid_json_records_skipped": invalid_json_count,
        "missing_qid_records_kept": missing_qid_count,
        "missing_regime_records_coerced_to_UNKNOWN": missing_regime_count,
    }

    if duplicate_count > 0:
        tqdm.write(
            f"[WARNING] Removed {duplicate_count} duplicate records based on (qid, regime). "
            f"Proceeding with {len(unique_records)} unique candidate_set records."
        )
    else:
        tqdm.write(
            f"No duplicate (qid, regime) pairs found. Proceeding with {len(unique_records)} records."
        )

    return unique_records, input_summary


def map_entity(dataset, name, expected_type):
    # PyKEEN datasets key entities as "name|type" to avoid cross-type collisions.
    # ULTRA datasets use name-only keys.  Try both.
    key_with_type = f"{name}|{expected_type}"
    if key_with_type in dataset.entity_to_idx:
        return dataset.entity_to_idx[key_with_type]
    if name not in dataset.entity_to_idx:
        raise KeyError(f"Unknown entity: {name!r} (type={expected_type!r})")
    idx = dataset.entity_to_idx[name]
    actual_type = dataset.idx_to_type.get(idx)
    if actual_type != expected_type:
        raise ValueError(
            f"Type mismatch for entity '{name}': expected '{expected_type}', dataset has '{actual_type}'"
        )
    return idx


def map_relation(dataset, relation):
    if relation not in dataset.relation_to_idx:
        raise KeyError(f"Unknown relation: {relation}")
    return dataset.relation_to_idx[relation]


def triples_from_target(data):
    h = data.target_edge_index[0].cpu().tolist()
    t = data.target_edge_index[1].cpu().tolist()
    r = data.target_edge_type.cpu().tolist()
    return list(zip(h, r, t))


def build_seen_train_set(dataset):
    return set(triples_from_target(dataset.train_data))


def render_triple(triple, idx_to_entity, idx_to_relation, idx_to_type):
    h, r, t = triple
    h_name = idx_to_entity.get(h, str(h))
    t_name = idx_to_entity.get(t, str(t))
    r_name = idx_to_relation.get(r, str(r))
    h_type = idx_to_type.get(h, "?")
    t_type = idx_to_type.get(t, "?")
    return f"{h_name} ({h_type}) -{r_name}-> {t_name} ({t_type})"


def summarize_split(
    name, triples, idx_to_entity, idx_to_relation, idx_to_type, max_examples=10
):
    c = Counter(triples)
    unique = len(c)
    total = len(triples)
    dup_count = total - unique
    dup_examples = [
        render_triple(tr, idx_to_entity, idx_to_relation, idx_to_type)
        for tr, n in c.items()
        if n > 1
    ][:max_examples]
    return {
        "name": name,
        "num_total_triples": total,
        "num_unique_triples": unique,
        "num_duplicate_triples": dup_count,
        "duplicate_examples": dup_examples,
    }


def overlap_summary(
    name_a,
    set_a,
    name_b,
    set_b,
    idx_to_entity,
    idx_to_relation,
    idx_to_type,
    max_examples=10,
):
    inter = set_a & set_b
    examples = [
        render_triple(tr, idx_to_entity, idx_to_relation, idx_to_type)
        for tr in list(inter)[:max_examples]
    ]
    return {
        "pair": f"{name_a}__{name_b}",
        "count": len(inter),
        f"fraction_of_{name_a}": (len(inter) / len(set_a)) if len(set_a) else 0.0,
        f"fraction_of_{name_b}": (len(inter) / len(set_b)) if len(set_b) else 0.0,
        "examples": examples,
    }


def stable_seed(*parts):
    text = "||".join(map(str, parts))
    return int(hashlib.md5(text.encode("utf-8")).hexdigest()[:8], 16)


def build_train_adjacency(dataset):
    td = dataset.train_data
    h = td.target_edge_index[0].cpu().tolist()
    t = td.target_edge_index[1].cpu().tolist()
    r = td.target_edge_type.cpu().tolist()

    triples = []
    out_adj = defaultdict(list)
    in_adj = defaultdict(list)

    for eid, (hh, rr, tt) in enumerate(zip(h, r, t, strict=True)):
        triples.append((hh, rr, tt))
        out_adj[hh].append(eid)
        in_adj[tt].append(eid)

    return triples, out_adj, in_adj


def get_train_adj_cache(dataset):
    if not hasattr(dataset, "_rerank_adj_cache"):
        dataset._rerank_adj_cache = build_train_adjacency(dataset)
    return dataset._rerank_adj_cache


def sample_incident_edge_ids(
    node_id,
    out_adj,
    in_adj,
    budget,
    rng,
    mode="both",
    sampled_context_selection="random",
    triples=None,
    degree_cache=None,
):
    if budget <= 0:
        return []

    if mode == "out":
        pool = out_adj.get(node_id, [])
    elif mode == "in":
        pool = in_adj.get(node_id, [])
    elif mode == "both":
        pool = list(dict.fromkeys(out_adj.get(node_id, []) + in_adj.get(node_id, [])))
    else:
        raise ValueError(f"Unknown mode: {mode}")

    if len(pool) <= budget:
        return pool

    if sampled_context_selection == "random":
        return rng.sample(pool, budget)

    if sampled_context_selection == "random_prefix":
        ranked = list(pool)
        rng.shuffle(ranked)
        return ranked[:budget]

    if sampled_context_selection not in {"highest_degree", "lowest_degree"}:
        raise ValueError(
            f"Unknown sampled_context_selection: {sampled_context_selection}"
        )

    if triples is None:
        raise ValueError("triples must be provided for degree-ordered sampling")

    if degree_cache is None:
        degree_cache = {}

    def neighbor_degree(eid):
        h, _, t = triples[eid]
        neighbor = t if h == node_id else h
        if neighbor not in degree_cache:
            degree_cache[neighbor] = get_incident_pool_size(
                neighbor,
                out_adj,
                in_adj,
                mode="both",
            )
        return degree_cache[neighbor]

    if sampled_context_selection == "highest_degree":
        ranked = sorted(pool, key=lambda eid: (-neighbor_degree(eid), eid))
    else:
        ranked = sorted(pool, key=lambda eid: (neighbor_degree(eid), eid))

    return ranked[:budget]


def get_incident_pool_size(node_id, out_adj, in_adj, mode="both"):
    if mode == "out":
        pool = out_adj.get(node_id, [])
    elif mode == "in":
        pool = in_adj.get(node_id, [])
    elif mode == "both":
        pool = list(dict.fromkeys(out_adj.get(node_id, []) + in_adj.get(node_id, [])))
    else:
        raise ValueError(f"Unknown mode: {mode}")
    return len(pool)


def edge_json_to_triple(edge, dataset):
    s = map_entity(dataset, edge["source"]["name"], edge["source"]["type"])
    r = map_relation(dataset, edge["relation"])
    t = map_entity(dataset, edge["target"]["name"], edge["target"]["type"])
    return (s, r, t)


def get_jsonl_context_triples(
    record,
    dataset,
    candidate_pos=None,
    head_budget=None,
    tail_budget=None,
):
    triples = []

    head_edges = record.get("head_context_edges") or []
    for edge in head_edges[:head_budget]:
        triples.append(edge_json_to_triple(edge, dataset))

    if candidate_pos is None:
        candidate_iter = record.get("candidates") or []
    else:
        candidate_iter = [record["candidates"][candidate_pos]]

    for cand in candidate_iter:
        candidate_edges = cand.get("context_edges") or []
        for edge in candidate_edges[:tail_budget]:
            triples.append(edge_json_to_triple(edge, dataset))

    return list(dict.fromkeys(triples))


def remove_candidate_query_edges(triples, h_idx, r_idx, candidate_ids):
    """Remove exact query-relation edges from supplied context triples."""
    forbidden = {(h_idx, r_idx, t_idx) for t_idx in candidate_ids}
    return [triple for triple in triples if triple not in forbidden]


def get_sampled_context_triples_union(
    dataset,
    h_idx,
    r_idx,
    candidate_ids,
    head_budget,
    tail_budget,
    head_mode,
    tail_mode,
    remove_query_edge,
    seed,
    sampled_context_selection,
):
    triples, out_adj, in_adj = get_train_adj_cache(dataset)
    rng = random.Random(seed)
    degree_cache = {}

    selected_eids = set()

    selected_eids.update(
        sample_incident_edge_ids(
            h_idx,
            out_adj,
            in_adj,
            head_budget,
            rng,
            mode=head_mode,
            sampled_context_selection=sampled_context_selection,
            triples=triples,
            degree_cache=degree_cache,
        )
    )
    for t_idx in candidate_ids:
        selected_eids.update(
            sample_incident_edge_ids(
                t_idx,
                out_adj,
                in_adj,
                tail_budget,
                rng,
                mode=tail_mode,
                sampled_context_selection=sampled_context_selection,
                triples=triples,
                degree_cache=degree_cache,
            )
        )

    if remove_query_edge:
        forbidden = {(h_idx, r_idx, t_idx) for t_idx in candidate_ids}
        selected_eids = {eid for eid in selected_eids if triples[eid] not in forbidden}

    return [triples[eid] for eid in sorted(selected_eids)]


def get_sampled_context_triples_candidate(
    dataset,
    h_idx,
    r_idx,
    t_idx,
    head_budget,
    tail_budget,
    head_mode,
    tail_mode,
    remove_query_edge,
    seed,
    sampled_context_selection,
):
    triples, out_adj, in_adj = get_train_adj_cache(dataset)
    rng = random.Random(seed)
    degree_cache = {}

    selected_eids = set()

    selected_eids.update(
        sample_incident_edge_ids(
            h_idx,
            out_adj,
            in_adj,
            head_budget,
            rng,
            mode=head_mode,
            sampled_context_selection=sampled_context_selection,
            triples=triples,
            degree_cache=degree_cache,
        )
    )
    selected_eids.update(
        sample_incident_edge_ids(
            t_idx,
            out_adj,
            in_adj,
            tail_budget,
            rng,
            mode=tail_mode,
            sampled_context_selection=sampled_context_selection,
            triples=triples,
            degree_cache=degree_cache,
        )
    )

    if remove_query_edge:
        selected_eids = {
            eid for eid in selected_eids if triples[eid] != (h_idx, r_idx, t_idx)
        }

    return [triples[eid] for eid in sorted(selected_eids)]


def build_subgraph_from_triples(
    triples,
    dataset,
    required_nodes,
    device,
    relation_graph_mode,
    full_relation_graph,
):
    num_base_rel = dataset.train_data.num_relations // 2

    node_ids = set(required_nodes)
    for h, _, t in triples:
        node_ids.add(h)
        node_ids.add(t)

    global_nodes = sorted(node_ids)
    global_to_local = {nid: i for i, nid in enumerate(global_nodes)}

    if len(triples) > 0:
        pos_edge_index = (
            torch.tensor(
                [[global_to_local[h], global_to_local[t]] for h, _, t in triples],
                dtype=torch.long,
            )
            .t()
            .contiguous()
        )
        pos_edge_type = torch.tensor([r for _, r, _ in triples], dtype=torch.long)
    else:
        pos_edge_index = torch.empty((2, 0), dtype=torch.long)
        pos_edge_type = torch.empty((0,), dtype=torch.long)

    edge_index = torch.cat([pos_edge_index, pos_edge_index.flip(0)], dim=1).to(device)
    edge_type = torch.cat([pos_edge_type, pos_edge_type + num_base_rel], dim=0).to(
        device
    )

    sub_data = Data(
        edge_index=edge_index,
        edge_type=edge_type,
        num_nodes=len(global_nodes),
        num_relations=dataset.train_data.num_relations,
    )

    if relation_graph_mode == "full":
        sub_data.relation_graph = full_relation_graph
    else:
        sub_data = build_relation_graph(sub_data)

    meta = {
        "context_graph_num_nodes": len(global_nodes),
        "context_graph_num_direct_edges": len(triples),
        "context_graph_num_bi_edges": int(edge_index.shape[1]),
    }
    return sub_data, global_to_local, meta


def score_single_tail_candidate_context(
    model, sub_data, h_local, r_idx, t_local, device
):
    batch = torch.tensor(
        [[[h_local, t_local, r_idx]]],
        dtype=torch.long,
        device=device,
    )
    with torch.inference_mode():
        pred = model(sub_data, batch)
    return pred[0, 0].detach().cpu()


def score_record_with_context_ablation(
    model, dataset, base_data, record, prepared, device, args
):
    h_idx = prepared["head_idx"]
    r_idx = prepared["relation_idx"]
    gold_t_idx = prepared["gold_tail_idx"]
    candidate_ids = [c["entity_idx"] for c in prepared["candidates"]]

    full_relation_graph = base_data.relation_graph

    effective_tail_budget = args.tail_budget
    gold_tail_train_degree = None

    if args.context_source == "sampled" and args.truncate_tail_budget_by_gold_degree:
        _, out_adj, in_adj = get_train_adj_cache(dataset)
        gold_tail_train_degree = get_incident_pool_size(
            gold_t_idx,
            out_adj,
            in_adj,
            mode=args.tail_mode,
        )
        effective_tail_budget = min(args.tail_budget, gold_tail_train_degree)

    if args.context_source == "jsonl":
        ok, reason = has_complete_context(record, args.allow_empty_context)
        if not ok:
            return None, {"skip_reason": reason}

    if args.context_scope == "union":
        try:
            query_edges_removed = None
            if args.context_source == "jsonl":
                triples = get_jsonl_context_triples(
                    record,
                    dataset,
                    candidate_pos=None,
                    head_budget=args.head_budget,
                    tail_budget=effective_tail_budget,
                )
                unmasked_triple_count = len(triples)
                if args.remove_query_edge:
                    triples = remove_candidate_query_edges(
                        triples,
                        h_idx,
                        r_idx,
                        candidate_ids,
                    )
                query_edges_removed = unmasked_triple_count - len(triples)
            else:
                seed = stable_seed(
                    args.context_seed, record.get("qid"), record.get("regime"), "union"
                )
                triples = get_sampled_context_triples_union(
                    dataset=dataset,
                    h_idx=h_idx,
                    r_idx=r_idx,
                    candidate_ids=candidate_ids,
                    head_budget=args.head_budget,
                    tail_budget=effective_tail_budget,
                    head_mode=args.head_mode,
                    tail_mode=args.tail_mode,
                    remove_query_edge=args.remove_query_edge,
                    seed=seed,
                    sampled_context_selection=args.sampled_context_selection,
                )

            sub_data, global_to_local, graph_meta = build_subgraph_from_triples(
                triples=triples,
                dataset=dataset,
                required_nodes=[h_idx, *candidate_ids],
                device=device,
                relation_graph_mode=args.relation_graph_mode,
                full_relation_graph=full_relation_graph,
            )

            h_local = global_to_local[h_idx]
            candidate_local_ids = [global_to_local[t_idx] for t_idx in candidate_ids]

            scores = score_tail_candidates_context(
                model=model,
                graph=sub_data,
                h_local_idx=h_local,
                r_idx=r_idx,
                candidate_local_ids=candidate_local_ids,
                device=device,
            )

            graph_meta.update(
                {
                    "skip_reason": None,
                    "context_source": args.context_source,
                    "context_scope": args.context_scope,
                    "relation_graph_mode": args.relation_graph_mode,
                    "sampled_context_selection": args.sampled_context_selection,
                    "truncate_tail_budget_by_gold_degree": bool(
                        args.truncate_tail_budget_by_gold_degree
                    ),
                    "tail_budget_requested": int(args.tail_budget),
                    "tail_budget_effective": int(effective_tail_budget),
                    "gold_tail_train_degree": (
                        int(gold_tail_train_degree)
                        if gold_tail_train_degree is not None
                        else None
                    ),
                    "query_edges_removed": query_edges_removed,
                }
            )
            return scores, graph_meta

        except Exception as e:
            return None, {
                "skip_reason": "context_build_error",
                "error": str(e),
                "context_source": args.context_source,
                "context_scope": args.context_scope,
                "relation_graph_mode": args.relation_graph_mode,
            }

    elif args.context_scope == "candidate_specific":
        try:
            candidate_scores = []
            node_counts = []
            direct_edge_counts = []
            bi_edge_counts = []
            query_edges_removed = 0

            for cand_pos, t_idx in enumerate(candidate_ids):
                if args.context_source == "jsonl":
                    triples = get_jsonl_context_triples(
                        record,
                        dataset,
                        candidate_pos=cand_pos,
                        head_budget=args.head_budget,
                        tail_budget=effective_tail_budget,
                    )
                    unmasked_triple_count = len(triples)
                    if args.remove_query_edge:
                        triples = remove_candidate_query_edges(
                            triples,
                            h_idx,
                            r_idx,
                            [t_idx],
                        )
                    query_edges_removed += unmasked_triple_count - len(triples)
                else:
                    seed = stable_seed(
                        args.context_seed,
                        record.get("qid"),
                        record.get("regime"),
                        cand_pos,
                        t_idx,
                    )
                    triples = get_sampled_context_triples_candidate(
                        dataset=dataset,
                        h_idx=h_idx,
                        r_idx=r_idx,
                        t_idx=t_idx,
                        head_budget=args.head_budget,
                        tail_budget=effective_tail_budget,
                        head_mode=args.head_mode,
                        tail_mode=args.tail_mode,
                        remove_query_edge=args.remove_query_edge,
                        seed=seed,
                        sampled_context_selection=args.sampled_context_selection,
                    )

                sub_data, global_to_local, graph_meta = build_subgraph_from_triples(
                    triples=triples,
                    dataset=dataset,
                    required_nodes=[h_idx, t_idx],
                    device=device,
                    relation_graph_mode=args.relation_graph_mode,
                    full_relation_graph=full_relation_graph,
                )

                score = score_single_tail_candidate_context(
                    model=model,
                    sub_data=sub_data,
                    h_local=global_to_local[h_idx],
                    r_idx=r_idx,
                    t_local=global_to_local[t_idx],
                    device=device,
                )
                candidate_scores.append(score)

                node_counts.append(graph_meta["context_graph_num_nodes"])
                direct_edge_counts.append(graph_meta["context_graph_num_direct_edges"])
                bi_edge_counts.append(graph_meta["context_graph_num_bi_edges"])

            meta = {
                "skip_reason": None,
                "context_source": args.context_source,
                "context_scope": args.context_scope,
                "relation_graph_mode": args.relation_graph_mode,
                "sampled_context_selection": args.sampled_context_selection,
                "truncate_tail_budget_by_gold_degree": bool(
                    args.truncate_tail_budget_by_gold_degree
                ),
                "tail_budget_requested": int(args.tail_budget),
                "tail_budget_effective": int(effective_tail_budget),
                "gold_tail_train_degree": (
                    int(gold_tail_train_degree)
                    if gold_tail_train_degree is not None
                    else None
                ),
                "context_graph_num_nodes_avg": float(
                    sum(node_counts) / len(node_counts)
                ),
                "context_graph_num_direct_edges_avg": float(
                    sum(direct_edge_counts) / len(direct_edge_counts)
                ),
                "context_graph_num_bi_edges_avg": float(
                    sum(bi_edge_counts) / len(bi_edge_counts)
                ),
                "context_graph_num_nodes_min": int(min(node_counts)),
                "context_graph_num_nodes_max": int(max(node_counts)),
                "context_graph_num_direct_edges_min": int(min(direct_edge_counts)),
                "context_graph_num_direct_edges_max": int(max(direct_edge_counts)),
                "query_edges_removed": (
                    query_edges_removed if args.context_source == "jsonl" else None
                ),
            }
            return torch.stack(candidate_scores, dim=0), meta

        except Exception as e:
            return None, {
                "skip_reason": "context_build_error",
                "error": str(e),
                "context_source": args.context_source,
                "context_scope": args.context_scope,
                "relation_graph_mode": args.relation_graph_mode,
            }

    else:
        return None, {"skip_reason": f"unknown_context_scope:{args.context_scope}"}


def init_candidate_bucket():
    return {
        "num_records": 0,
        "duplicate_qid_regime_skipped": 0,
        "mapping_failures": 0,
        "gold_in_train": 0,
        "gold_in_valid": 0,
        "gold_in_test": 0,
        "gold_in_full": 0,
        "gold_missing_from_full": 0,
        "records_with_any_candidate_in_train": 0,
        "records_with_any_non_gold_candidate_in_train": 0,
        "records_with_any_candidate_in_full": 0,
        "records_with_any_non_gold_candidate_in_full": 0,
        "records_with_multiple_true_candidates_in_full": 0,
        "sum_true_candidates_in_full": 0,
        "sum_candidates_in_train": 0,
    }


def update_candidate_bucket(
    bucket,
    *,
    gold_in_train,
    gold_in_valid,
    gold_in_test,
    gold_in_full,
    num_candidates_in_train,
    num_non_gold_candidates_in_train,
    num_candidates_in_full,
    num_non_gold_candidates_in_full,
    num_true_candidates_in_full,
):
    bucket["num_records"] += 1
    bucket["gold_in_train"] += int(gold_in_train)
    bucket["gold_in_valid"] += int(gold_in_valid)
    bucket["gold_in_test"] += int(gold_in_test)
    bucket["gold_in_full"] += int(gold_in_full)
    bucket["gold_missing_from_full"] += int(not gold_in_full)

    bucket["records_with_any_candidate_in_train"] += int(num_candidates_in_train > 0)
    bucket["records_with_any_non_gold_candidate_in_train"] += int(
        num_non_gold_candidates_in_train > 0
    )
    bucket["records_with_any_candidate_in_full"] += int(num_candidates_in_full > 0)
    bucket["records_with_any_non_gold_candidate_in_full"] += int(
        num_non_gold_candidates_in_full > 0
    )

    bucket["records_with_multiple_true_candidates_in_full"] += int(
        num_true_candidates_in_full > 1
    )
    bucket["sum_true_candidates_in_full"] += num_true_candidates_in_full
    bucket["sum_candidates_in_train"] += num_candidates_in_train


def finalize_candidate_bucket(bucket):
    n = bucket["num_records"]
    out = dict(bucket)

    if n == 0:
        out["frac_gold_in_train"] = 0.0
        out["frac_gold_in_valid"] = 0.0
        out["frac_gold_in_test"] = 0.0
        out["frac_gold_in_full"] = 0.0
        out["frac_gold_missing_from_full"] = 0.0
        out["frac_records_with_any_candidate_in_train"] = 0.0
        out["frac_records_with_any_non_gold_candidate_in_train"] = 0.0
        out["frac_records_with_any_candidate_in_full"] = 0.0
        out["frac_records_with_any_non_gold_candidate_in_full"] = 0.0
        out["frac_records_with_multiple_true_candidates_in_full"] = 0.0
        out["avg_true_candidates_in_full"] = 0.0
        out["avg_candidates_in_train"] = 0.0
        return out

    out["frac_gold_in_train"] = bucket["gold_in_train"] / n
    out["frac_gold_in_valid"] = bucket["gold_in_valid"] / n
    out["frac_gold_in_test"] = bucket["gold_in_test"] / n
    out["frac_gold_in_full"] = bucket["gold_in_full"] / n
    out["frac_gold_missing_from_full"] = bucket["gold_missing_from_full"] / n

    out["frac_records_with_any_candidate_in_train"] = (
        bucket["records_with_any_candidate_in_train"] / n
    )
    out["frac_records_with_any_non_gold_candidate_in_train"] = (
        bucket["records_with_any_non_gold_candidate_in_train"] / n
    )
    out["frac_records_with_any_candidate_in_full"] = (
        bucket["records_with_any_candidate_in_full"] / n
    )
    out["frac_records_with_any_non_gold_candidate_in_full"] = (
        bucket["records_with_any_non_gold_candidate_in_full"] / n
    )
    out["frac_records_with_multiple_true_candidates_in_full"] = (
        bucket["records_with_multiple_true_candidates_in_full"] / n
    )

    out["avg_true_candidates_in_full"] = bucket["sum_true_candidates_in_full"] / n
    out["avg_candidates_in_train"] = bucket["sum_candidates_in_train"] / n
    return out


def analyze_candidate_sets(
    unique_records,
    dataset,
    train_set,
    valid_set,
    test_set,
    full_set,
    idx_to_entity,
    idx_to_relation,
    idx_to_type,
    duplicate_count,
    duplicate_by_regime,
    max_examples=10,
):
    overall = init_candidate_bucket()
    by_regime = defaultdict(init_candidate_bucket)

    examples = {
        "gold_in_train": [],
        "gold_missing_from_full": [],
        "multiple_true_candidates_in_full": [],
        "non_gold_candidate_in_train": [],
        "non_gold_candidate_in_full": [],
        "mapping_failures": [],
    }

    for record in tqdm(
        unique_records, total=len(unique_records), desc="Auditing candidate sets"
    ):
        qid = record.get("qid")
        regime = normalize_regime(record.get("regime")) or "UNKNOWN"

        try:
            h_idx = map_entity(dataset, record["head"]["name"], record["head"]["type"])
            r_idx = map_relation(dataset, record["relation"])
            gold_t_idx = map_entity(
                dataset, record["gold_tail"]["name"], record["gold_tail"]["type"]
            )
        except Exception as e:
            overall["mapping_failures"] += 1
            by_regime[regime]["mapping_failures"] += 1
            if len(examples["mapping_failures"]) < max_examples:
                examples["mapping_failures"].append(
                    {
                        "qid": qid,
                        "regime": regime,
                        "error": str(e),
                    }
                )
            continue

        gold_triple = (h_idx, r_idx, gold_t_idx)

        gold_in_train = gold_triple in train_set
        gold_in_valid = gold_triple in valid_set
        gold_in_test = gold_triple in test_set
        gold_in_full = gold_triple in full_set

        candidate_triples = []
        num_candidates_in_train = 0
        num_non_gold_candidates_in_train = 0
        num_candidates_in_full = 0
        num_non_gold_candidates_in_full = 0
        num_true_candidates_in_full = 0

        for cand in record.get("candidates", []):
            try:
                t_idx = map_entity(dataset, cand["name"], cand["type"])
            except Exception:
                continue

            triple = (h_idx, r_idx, t_idx)
            is_gold = bool(cand.get("is_gold", False) or (t_idx == gold_t_idx))

            in_train = triple in train_set
            in_full = triple in full_set

            candidate_triples.append((triple, is_gold, in_train, in_full))

            num_candidates_in_train += int(in_train)
            num_candidates_in_full += int(in_full)
            num_true_candidates_in_full += int(in_full)

            if (not is_gold) and in_train:
                num_non_gold_candidates_in_train += 1
            if (not is_gold) and in_full:
                num_non_gold_candidates_in_full += 1

        update_candidate_bucket(
            overall,
            gold_in_train=gold_in_train,
            gold_in_valid=gold_in_valid,
            gold_in_test=gold_in_test,
            gold_in_full=gold_in_full,
            num_candidates_in_train=num_candidates_in_train,
            num_non_gold_candidates_in_train=num_non_gold_candidates_in_train,
            num_candidates_in_full=num_candidates_in_full,
            num_non_gold_candidates_in_full=num_non_gold_candidates_in_full,
            num_true_candidates_in_full=num_true_candidates_in_full,
        )
        update_candidate_bucket(
            by_regime[regime],
            gold_in_train=gold_in_train,
            gold_in_valid=gold_in_valid,
            gold_in_test=gold_in_test,
            gold_in_full=gold_in_full,
            num_candidates_in_train=num_candidates_in_train,
            num_non_gold_candidates_in_train=num_non_gold_candidates_in_train,
            num_candidates_in_full=num_candidates_in_full,
            num_non_gold_candidates_in_full=num_non_gold_candidates_in_full,
            num_true_candidates_in_full=num_true_candidates_in_full,
        )

        if gold_in_train and len(examples["gold_in_train"]) < max_examples:
            examples["gold_in_train"].append(
                {
                    "qid": qid,
                    "regime": regime,
                    "triple": render_triple(
                        gold_triple, idx_to_entity, idx_to_relation, idx_to_type
                    ),
                }
            )

        if (not gold_in_full) and len(
            examples["gold_missing_from_full"]
        ) < max_examples:
            examples["gold_missing_from_full"].append(
                {
                    "qid": qid,
                    "regime": regime,
                    "triple": render_triple(
                        gold_triple, idx_to_entity, idx_to_relation, idx_to_type
                    ),
                }
            )

        if (
            num_true_candidates_in_full > 1
            and len(examples["multiple_true_candidates_in_full"]) < max_examples
        ):
            true_cands = [
                {
                    "triple": render_triple(
                        triple, idx_to_entity, idx_to_relation, idx_to_type
                    ),
                    "is_gold": is_gold,
                }
                for triple, is_gold, _, in_full in candidate_triples
                if in_full
            ]
            examples["multiple_true_candidates_in_full"].append(
                {
                    "qid": qid,
                    "regime": regime,
                    "num_true_candidates_in_full": num_true_candidates_in_full,
                    "true_candidates": true_cands,
                }
            )

        if (
            num_non_gold_candidates_in_train > 0
            and len(examples["non_gold_candidate_in_train"]) < max_examples
        ):
            bad = [
                render_triple(triple, idx_to_entity, idx_to_relation, idx_to_type)
                for triple, is_gold, in_train, _ in candidate_triples
                if (not is_gold) and in_train
            ]
            examples["non_gold_candidate_in_train"].append(
                {
                    "qid": qid,
                    "regime": regime,
                    "triples": bad,
                }
            )

        if (
            num_non_gold_candidates_in_full > 0
            and len(examples["non_gold_candidate_in_full"]) < max_examples
        ):
            bad = [
                render_triple(triple, idx_to_entity, idx_to_relation, idx_to_type)
                for triple, is_gold, _, in_full in candidate_triples
                if (not is_gold) and in_full
            ]
            examples["non_gold_candidate_in_full"].append(
                {
                    "qid": qid,
                    "regime": regime,
                    "triples": bad,
                }
            )

    overall["duplicate_qid_regime_skipped"] = duplicate_count
    for regime, count in duplicate_by_regime.items():
        by_regime[regime]["duplicate_qid_regime_skipped"] = count

    all_regimes = sorted(set(list(by_regime.keys()) + list(duplicate_by_regime.keys())))

    return {
        "overall": finalize_candidate_bucket(overall),
        "by_regime": {
            regime: finalize_candidate_bucket(by_regime[regime])
            for regime in all_regimes
        },
        "examples": examples,
    }


def init_context_bucket():
    return {
        "num_records": 0,
        "records_with_complete_context": 0,
        "records_with_empty_head_context_edges": 0,
        "records_with_any_empty_candidate_context_edges": 0,
    }


def finalize_context_bucket(bucket):
    n = bucket["num_records"]
    out = dict(bucket)
    if n == 0:
        out["frac_records_with_complete_context"] = 0.0
        out["frac_records_with_empty_head_context_edges"] = 0.0
        out["frac_records_with_any_empty_candidate_context_edges"] = 0.0
        return out

    out["frac_records_with_complete_context"] = (
        bucket["records_with_complete_context"] / n
    )
    out["frac_records_with_empty_head_context_edges"] = (
        bucket["records_with_empty_head_context_edges"] / n
    )
    out["frac_records_with_any_empty_candidate_context_edges"] = (
        bucket["records_with_any_empty_candidate_context_edges"] / n
    )
    return out


def analyze_context_availability(unique_records):
    overall = init_context_bucket()
    by_regime = defaultdict(init_context_bucket)

    for record in unique_records:
        regime = normalize_regime(record.get("regime")) or "UNKNOWN"
        head_ctx = record.get("head_context_edges") or []
        cands = record.get("candidates") or []

        any_empty_candidate = any(len(c.get("context_edges") or []) == 0 for c in cands)
        empty_head = len(head_ctx) == 0
        complete = (not empty_head) and (not any_empty_candidate)

        overall["num_records"] += 1
        by_regime[regime]["num_records"] += 1

        overall["records_with_complete_context"] += int(complete)
        by_regime[regime]["records_with_complete_context"] += int(complete)

        overall["records_with_empty_head_context_edges"] += int(empty_head)
        by_regime[regime]["records_with_empty_head_context_edges"] += int(empty_head)

        overall["records_with_any_empty_candidate_context_edges"] += int(
            any_empty_candidate
        )
        by_regime[regime]["records_with_any_empty_candidate_context_edges"] += int(
            any_empty_candidate
        )

    all_regimes = sorted(by_regime.keys())
    return {
        "overall": finalize_context_bucket(overall),
        "by_regime": {
            regime: finalize_context_bucket(by_regime[regime]) for regime in all_regimes
        },
    }


def init_metric_bucket():
    return {
        "num_queries": 0,
        "mrr_sum": 0.0,
        "hits1_sum": 0.0,
        "hits3_sum": 0.0,
        "hits10_sum": 0.0,
    }


def update_metric_bucket(bucket, gold_rank):
    bucket["num_queries"] += 1
    bucket["mrr_sum"] += 1.0 / gold_rank
    bucket["hits1_sum"] += float(gold_rank <= 1)
    bucket["hits3_sum"] += float(gold_rank <= 3)
    bucket["hits10_sum"] += float(gold_rank <= 10)


def finalize_metric_bucket(bucket, eval_set_size):
    n = bucket["num_queries"]
    if n == 0:
        return {
            "num_queries": 0,
            f"MRR@{eval_set_size}": 0.0,
            f"Hits@1@{eval_set_size}": 0.0,
            f"Hits@3@{eval_set_size}": 0.0,
            f"Hits@10@{eval_set_size}": 0.0,
        }
    return {
        "num_queries": n,
        f"MRR@{eval_set_size}": bucket["mrr_sum"] / n,
        f"Hits@1@{eval_set_size}": bucket["hits1_sum"] / n,
        f"Hits@3@{eval_set_size}": bucket["hits3_sum"] / n,
        f"Hits@10@{eval_set_size}": bucket["hits10_sum"] / n,
    }


def coerce_float(x):
    if x is None:
        return None
    try:
        value = float(x)
    except (TypeError, ValueError):
        return None
    if value != value:
        return None
    return value


NODE_AVAILABILITY_METADATA_KEYS = (
    "availability_score",
    "availability_score_kind",
    "train_degree",
    "train_uniq_nb",
    "train_unique_neighbors",
    "degree_percentile_rank",
    "uniq_nb_percentile_rank",
    "unique_neighbor_percentile_rank",
    "current_availability_score",
    "degree_percentile_availability_score",
)

RECORD_AVAILABILITY_METADATA_KEYS = (
    "availability_sampling",
    "availability_bucket",
    "availability_focus_role",
    "availability_score_kind",
    "availability_num_bins",
    "availability_min_score",
    "availability_max_score",
    "availability_oversample_factor",
    "gold_availability_score_kind",
    "gold_current_score",
    "gold_degree_percentile_score",
    "gold_degree_percentile_rank",
    "head_score",
    "tail_score",
    "focus_score",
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
    "candidate_availability_match_mode",
    "candidate_availability_match_window",
)


def copy_existing_fields(src, keys):
    return {key: src.get(key) for key in keys if key in src}


def get_record_availability_score(record, score_field="auto"):
    if score_field != "auto":
        return coerce_float(record.get(score_field))

    for key in (
        "gold_availability_score",
        "focus_score",
        "tail_score",
        "head_score",
        "gold_current_score",
        "focus_current_score",
        "tail_current_score",
        "head_current_score",
        "gold_degree_percentile_score",
        "focus_degree_percentile_score",
        "tail_degree_percentile_score",
        "head_degree_percentile_score",
        "gold_degree_percentile_rank",
        "focus_degree_percentile_rank",
        "tail_degree_percentile_rank",
        "head_degree_percentile_rank",
    ):
        value = coerce_float(record.get(key))
        if value is not None:
            return value
    return None


def get_gold_availability_score(record):
    for key in ("gold_availability_score", "focus_score", "tail_score"):
        value = coerce_float(record.get(key))
        if value is not None:
            return value
    return None


def availability_metric_bin(score, num_bins, min_score=0.0, max_score=1.0):
    if num_bins <= 0:
        raise ValueError("availability_metric_bins must be positive")
    if max_score <= min_score:
        raise ValueError("availability_metric_max_score must be greater than min_score")
    if score < min_score or score > max_score:
        return None
    if score <= min_score:
        idx = 0
    elif score >= max_score:
        idx = num_bins - 1
    else:
        scaled = (score - min_score) / (max_score - min_score)
        idx = min(num_bins - 1, max(0, int(scaled * num_bins)))
    width = (max_score - min_score) / num_bins
    start = min_score + idx * width
    end = max_score if idx == num_bins - 1 else start + width
    key = f"bin_{idx:02d}_{start:.3f}-{end:.3f}"
    return {
        "availability_bin_idx": int(idx),
        "availability_bin_start": float(start),
        "availability_bin_end": float(end),
        "availability_bin_label": key,
    }


def finalize_availability_metric_map(metric_map, eval_set_size):
    out = {}
    for key in sorted(metric_map.keys()):
        out[key] = finalize_metric_bucket(metric_map[key], eval_set_size)
    return out


def has_complete_context(record, allow_empty_context=False):
    if allow_empty_context:
        return True, None
    head_ctx = record.get("head_context_edges") or []
    if len(head_ctx) == 0:
        return False, "empty_head_context_edges"

    for cand in record.get("candidates", []):
        if len(cand.get("context_edges") or []) == 0:
            return False, "empty_candidate_context_edges"

    return True, None


def prepare_record(record, dataset):
    h_idx = map_entity(dataset, record["head"]["name"], record["head"]["type"])
    r_idx = map_relation(dataset, record["relation"])
    gold_t_idx = map_entity(
        dataset, record["gold_tail"]["name"], record["gold_tail"]["type"]
    )

    candidates = record.get("candidates") or []
    if len(candidates) == 0:
        raise ValueError("empty_candidate_list")

    prepared_candidates = []
    gold_indices = []
    primary_idx = None

    for i, cand in enumerate(candidates):
        t_idx = map_entity(dataset, cand["name"], cand["type"])
        is_primary = (
            cand["name"] == record["gold_tail"]["name"]
            and cand["type"] == record["gold_tail"]["type"]
        )
        is_gold = bool(cand.get("is_gold", False) or is_primary)
        if is_gold:
            gold_indices.append(i)
        if is_primary:
            primary_idx = i

        prepared_candidate = {
            "letter": cand.get("letter"),
            "node_id": cand.get("node_id"),
            "name": cand["name"],
            "type": cand["type"],
            "entity_idx": t_idx,
            "is_gold": is_gold,
        }
        prepared_candidate.update(
            copy_existing_fields(cand, NODE_AVAILABILITY_METADATA_KEYS)
        )
        prepared_candidates.append(prepared_candidate)

    if len(gold_indices) == 0:
        raise ValueError("invalid_gold_candidate_count:0")
    if primary_idx is None:
        # Primary gold tail not present as a candidate; fall back to first gold.
        primary_idx = gold_indices[0]

    return {
        "head_idx": h_idx,
        "relation_idx": r_idx,
        "gold_tail_idx": gold_t_idx,
        "gold_candidate_idx": primary_idx,
        "gold_candidate_indices": gold_indices,
        "candidates": prepared_candidates,
    }


def score_tail_candidates_full(
    model, data, h_idx, r_idx, candidate_ids, device, chunk_size
):
    scores = []
    with torch.inference_mode():
        for start in range(0, len(candidate_ids), chunk_size):
            end = min(start + chunk_size, len(candidate_ids))
            cand_chunk = torch.tensor(
                candidate_ids[start:end], dtype=torch.long, device=device
            )
            h_index = torch.full(
                (1, cand_chunk.numel()), h_idx, dtype=torch.long, device=device
            )
            r_index = torch.full(
                (1, cand_chunk.numel()), r_idx, dtype=torch.long, device=device
            )
            batch = torch.stack([h_index, cand_chunk.view(1, -1), r_index], dim=-1)
            pred = model(data, batch)
            scores.append(pred[0].detach().cpu())
    return torch.cat(scores, dim=0)


def score_tail_candidates_context(
    model, graph, h_local_idx, r_idx, candidate_local_ids, device
):
    cand_local = torch.tensor(candidate_local_ids, dtype=torch.long, device=device)
    h_index = torch.full(
        (1, cand_local.numel()), h_local_idx, dtype=torch.long, device=device
    )
    r_index = torch.full(
        (1, cand_local.numel()), r_idx, dtype=torch.long, device=device
    )
    batch = torch.stack([h_index, cand_local.view(1, -1), r_index], dim=-1)

    with torch.inference_mode():
        pred = model(graph, batch)
    return pred[0].detach().cpu()


def compute_ranks(scores):
    order = torch.argsort(scores, descending=True)
    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(1, len(scores) + 1, dtype=order.dtype)
    return order, ranks


def compute_filtered_gold_ranks(scores, gold_indices):
    """Return the filtered 1-based rank of each gold candidate.

    Mirrors the ULTRA filtered-ranking convention (``tasks.compute_ranking``
    with ``strict_negative_mask``): when ranking one gold, the *other* gold
    candidates are removed from the comparison set. Ranks are computed with the
    same ordinal ``compute_ranks`` used elsewhere, so for a single gold the
    result is identical to the unfiltered rank (no other gold is masked).
    """
    gold_set = {int(g) for g in gold_indices}
    n = len(scores)
    out = {}
    for g in gold_indices:
        g = int(g)
        keep = [j for j in range(n) if j == g or j not in gold_set]
        sub_scores = scores[keep]
        _, sub_ranks = compute_ranks(sub_scores)
        out[g] = int(sub_ranks[keep.index(g)].item())
    return out


def write_skipped_record(fout, record, regime, graph_mode, reason, extra=None):
    out = {
        "record_type": record.get("record_type"),
        "qid": record.get("qid"),
        "relation": record.get("relation"),
        "relation_definition": record.get("relation_definition"),
        "tail_type": record.get("tail_type"),
        "regime": regime,
        "condition": "PH_1HOPCTX",  # record.get("condition"),
        "shuffle": int(record.get("shuffle", 0) or 0),
        "context_split": record.get("context_split"),
        "evaluation_mode": graph_mode,
        "skipped": True,
        "skip_reason": reason,
        "error": reason,
        "head": record.get("head"),
        "gold_tail": record.get("gold_tail"),
        "gold_letter": record.get("gold_letter"),
        **copy_existing_fields(record, RECORD_AVAILABILITY_METADATA_KEYS),
        "availability_sampling": record.get("availability_sampling"),
        "availability_bucket": record.get("availability_bucket"),
        "availability_focus_role": record.get("availability_focus_role"),
        "availability_score_kind": record.get("availability_score_kind"),
        "availability_num_bins": record.get("availability_num_bins"),
        "availability_bin_idx": record.get("availability_bin_idx"),
        "availability_bin_start": record.get("availability_bin_start"),
        "availability_bin_end": record.get("availability_bin_end"),
        "availability_bin_label": record.get("availability_bin_label"),
        "gold_availability_score": get_gold_availability_score(record),
        "gold_availability_score_kind": record.get("gold_availability_score_kind"),
        "gold_current_score": record.get("gold_current_score"),
        "gold_degree_percentile_score": record.get("gold_degree_percentile_score"),
        "gold_degree_percentile_rank": record.get("gold_degree_percentile_rank"),
        "availability_metric_score_field": "auto",
        "availability_metric_score_value": get_record_availability_score(
            record, score_field="auto"
        ),
        "head_score": record.get("head_score"),
        "tail_score": record.get("tail_score"),
        "focus_score": record.get("focus_score"),
    }
    if extra:
        out.update(extra)
        if "error" not in out:
            out["error"] = reason
    fout.write(json.dumps(out) + "\n")


def pretty_print_result(record, ranked_candidates, top_k=5):
    tqdm.write(
        f"{record['head']['name']} ({record['head']['type']}) "
        f"-{record['relation']}-> "
        f"{record['gold_tail']['name']} ({record['gold_tail']['type']})"
    )
    for i, cand in enumerate(ranked_candidates[:top_k]):
        seen_str = f" {cand['seen_in_train']}" if "seen_in_train" in cand else ""
        gold_str = " [GOLD]" if cand["is_gold"] else ""
        tqdm.write(
            f"t {i} {cand['name']} ({cand['type']}) "
            f"[logit={cand['score']:.6f}, prob={cand['prob']:.6f}, rank={cand['rank']}]"
            f"{gold_str}{seen_str}"
        )
    tqdm.write("")


def refuse_existing_outputs(paths: Sequence[Path]) -> None:
    """Refuse any existing rerank output before loading a model or dataset."""
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError(
            "Refusing to overwrite existing rerank outputs: " + ", ".join(existing)
        )


def main():
    warnings.simplefilter("always", UserWarning)
    args = parse_args()

    # Validate model_backend-specific requirements
    if args.model_backend == "ultra":
        if args.config is None or args.dataset is None or args.version is None:
            raise ValueError(
                "--config, --dataset, and --version are required for --model_backend ultra"
            )
    else:  # pykeen
        if args.pykeen_dataset is None:
            raise ValueError("--pykeen_dataset is required for --model_backend pykeen")
        if args.graph_mode != "regular":
            raise ValueError(
                f"--graph_mode {args.graph_mode!r} is not supported for "
                "--model_backend pykeen. PyKEEN transductive models operate on fixed "
                "embeddings and do not support context-restricted subgraph scoring. "
                "Use --graph_mode regular."
            )

    output_path = Path(args.output_jsonl)
    metrics_path = Path(args.metrics_json)
    report_path = Path(args.report_json)

    refuse_existing_outputs((output_path, metrics_path, report_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    if args.model_backend == "ultra":
        ctx = {
            "dataset": args.dataset,
            "version": args.version,
            "gpus": util.literal_eval(args.gpus) if args.gpus else None,
            "epochs": 0,
            "bpe": 0,
            "ckpt": args.ckpt,
        }
        cfg = util.load_config(args.config, context=ctx)
        dataset = load_dataset(cfg)
        device = get_device(cfg)
    else:  # pykeen
        dataset = load_pykeen_dataset(args.pykeen_dataset)
        device = get_device_from_gpus_str(args.gpus)

    if device.type == "cuda":
        torch.cuda.set_device(device)

    # For display: strip the "|type" suffix that PyKEEN datasets embed in keys.
    idx_to_entity = {
        idx: key.rsplit("|", 1)[0] if "|" in key else key
        for key, idx in dataset.entity_to_idx.items()
    }
    idx_to_relation = {idx: rel for rel, idx in dataset.relation_to_idx.items()}
    idx_to_type = dataset.idx_to_type

    unique_records, input_summary = load_unique_candidate_records(args.input_jsonl)

    train_triples = triples_from_target(dataset.train_data)
    valid_triples = triples_from_target(dataset.valid_data)
    test_triples = triples_from_target(dataset.test_data)
    full_triples = triples_from_target(dataset._data)

    train_set = set(train_triples)
    valid_set = set(valid_triples)
    test_set = set(test_triples)
    full_set = set(full_triples)

    split_summary = {
        "train": summarize_split(
            "train",
            train_triples,
            idx_to_entity,
            idx_to_relation,
            idx_to_type,
            args.max_examples,
        ),
        "valid": summarize_split(
            "valid",
            valid_triples,
            idx_to_entity,
            idx_to_relation,
            idx_to_type,
            args.max_examples,
        ),
        "test": summarize_split(
            "test",
            test_triples,
            idx_to_entity,
            idx_to_relation,
            idx_to_type,
            args.max_examples,
        ),
        "full": summarize_split(
            "full",
            full_triples,
            idx_to_entity,
            idx_to_relation,
            idx_to_type,
            args.max_examples,
        ),
    }

    overlaps = {
        "train_valid": overlap_summary(
            "train",
            train_set,
            "valid",
            valid_set,
            idx_to_entity,
            idx_to_relation,
            idx_to_type,
            args.max_examples,
        ),
        "train_test": overlap_summary(
            "train",
            train_set,
            "test",
            test_set,
            idx_to_entity,
            idx_to_relation,
            idx_to_type,
            args.max_examples,
        ),
        "valid_test": overlap_summary(
            "valid",
            valid_set,
            "test",
            test_set,
            idx_to_entity,
            idx_to_relation,
            idx_to_type,
            args.max_examples,
        ),
        "train_full": overlap_summary(
            "train",
            train_set,
            "full",
            full_set,
            idx_to_entity,
            idx_to_relation,
            idx_to_type,
            args.max_examples,
        ),
    }

    train_equals_full = train_set == full_set
    train_size_equals_full_size = len(train_triples) == len(full_triples)

    candidate_audit = analyze_candidate_sets(
        unique_records=unique_records,
        dataset=dataset,
        train_set=train_set,
        valid_set=valid_set,
        test_set=test_set,
        full_set=full_set,
        idx_to_entity=idx_to_entity,
        idx_to_relation=idx_to_relation,
        idx_to_type=idx_to_type,
        duplicate_count=input_summary["duplicate_qid_regime_skipped"],
        duplicate_by_regime=input_summary["duplicate_qid_regime_skipped_by_regime"],
        max_examples=args.max_examples,
    )

    context_availability = analyze_context_availability(unique_records)

    if args.model_backend == "ultra":
        base_data = dataset.test_data
        if not hasattr(base_data, "relation_graph"):
            base_data = build_relation_graph(base_data)
        base_data = base_data.to(device)

        rel_cfg = copy.deepcopy(dict(cfg.model.relation_model))
        ent_cfg = copy.deepcopy(dict(cfg.model.entity_model))
        model = Ultra(rel_model_cfg=rel_cfg, entity_model_cfg=ent_cfg)
        state = torch.load(args.ckpt, map_location=device)
        model.load_state_dict(state["model"])
        model = model.to(device)
        model.eval()
    else:  # pykeen
        base_data = None
        model = load_pykeen_model(args.ckpt, device)

    seen_train = build_seen_train_set(dataset) if args.mark_seen_train else None

    overall_metrics = init_metric_bucket()
    regime_metrics = defaultdict(init_metric_bucket)
    availability_metrics = defaultdict(init_metric_bucket)
    regime_availability_metrics = defaultdict(lambda: defaultdict(init_metric_bucket))
    skipped_overall = Counter()
    skipped_by_regime = defaultdict(Counter)

    all_regimes = sorted(
        {(normalize_regime(r.get("regime")) or "UNKNOWN") for r in unique_records}
    )

    with open(args.output_jsonl, "w") as fout:
        for record in tqdm(
            unique_records, total=len(unique_records), desc="Reranking candidate sets"
        ):
            regime = normalize_regime(record.get("regime")) or "UNKNOWN"

            try:
                prepared = prepare_record(record, dataset)
            except Exception as e:
                reason = f"record_preparation_error:{e}"
                skipped_overall[reason] += 1
                skipped_by_regime[regime][reason] += 1
                write_skipped_record(fout, record, regime, args.graph_mode, reason)
                continue

            h_idx = prepared["head_idx"]
            r_idx = prepared["relation_idx"]
            gold_candidate_idx = prepared["gold_candidate_idx"]
            gold_candidate_indices = prepared["gold_candidate_indices"]
            candidate_ids = [c["entity_idx"] for c in prepared["candidates"]]

            context_meta = None

            if args.graph_mode == "context_restricted":
                if args.expected_context_split is not None:
                    got_split = normalize_context_split(record.get("context_split"))
                    exp_split = normalize_context_split(args.expected_context_split)
                    if got_split != exp_split:
                        reason = "context_split_mismatch"
                        skipped_overall[reason] += 1
                        skipped_by_regime[regime][reason] += 1
                        write_skipped_record(
                            fout,
                            record,
                            regime,
                            args.graph_mode,
                            reason,
                            extra={
                                "expected_context_split": args.expected_context_split
                            },
                        )
                        continue

                scores, context_meta = score_record_with_context_ablation(
                    model=model,
                    dataset=dataset,
                    base_data=base_data,
                    record=record,
                    prepared=prepared,
                    device=device,
                    args=args,
                )

                if scores is None:
                    reason = context_meta.get("skip_reason", "unknown_context_skip")
                    skipped_overall[reason] += 1
                    skipped_by_regime[regime][reason] += 1
                    write_skipped_record(
                        fout,
                        record,
                        regime,
                        args.graph_mode,
                        reason,
                        extra=context_meta,
                    )
                    continue

            else:
                if args.model_backend == "pykeen":
                    scores = score_tail_candidates_pykeen(
                        model=model,
                        h_idx=h_idx,
                        r_idx=r_idx,
                        candidate_ids=candidate_ids,
                        device=device,
                        chunk_size=args.candidate_chunk_size,
                    )
                else:
                    scores = score_tail_candidates_full(
                        model=model,
                        data=base_data,
                        h_idx=h_idx,
                        r_idx=r_idx,
                        candidate_ids=candidate_ids,
                        device=device,
                        chunk_size=args.candidate_chunk_size,
                    )

            probs = torch.sigmoid(scores)
            order, ranks = compute_ranks(scores)
            filtered_gold_ranks = compute_filtered_gold_ranks(
                scores, gold_candidate_indices
            )
            gold_rank = filtered_gold_ranks[gold_candidate_idx]
            gold_ranks_list = list(filtered_gold_ranks.values())
            n_gold = len(gold_ranks_list)
            gold_rank_best = min(gold_ranks_list)
            rr_macro = sum(1.0 / r for r in gold_ranks_list) / n_gold

            top_idx = int(order[0].item())
            confidence = float(probs[top_idx].item())
            top_candidate = prepared["candidates"][top_idx]

            # Macro over golds: each gold positive is one query (ULTRA per-positive
            # filtered-ranking convention). Reduces to one update for single-gold.
            for gr in gold_ranks_list:
                update_metric_bucket(overall_metrics, gr)
                update_metric_bucket(regime_metrics[regime], gr)

            availability_score = get_record_availability_score(
                record,
                score_field=args.availability_metric_score,
            )
            availability_bin = None
            if availability_score is not None:
                availability_bin = availability_metric_bin(
                    availability_score,
                    num_bins=args.availability_metric_bins,
                    min_score=args.availability_metric_min_score,
                    max_score=args.availability_metric_max_score,
                )
                if availability_bin is not None:
                    availability_key = availability_bin["availability_bin_label"]
                    for gr in gold_ranks_list:
                        update_metric_bucket(availability_metrics[availability_key], gr)
                        update_metric_bucket(
                            regime_availability_metrics[regime][availability_key], gr
                        )

            scored_candidates = []
            for i, cand in enumerate(prepared["candidates"]):
                out_cand = {
                    "letter": cand["letter"],
                    "node_id": cand["node_id"],
                    "name": cand["name"],
                    "type": cand["type"],
                    "is_gold": cand["is_gold"],
                    "entity_idx": int(cand["entity_idx"]),
                    **copy_existing_fields(cand, NODE_AVAILABILITY_METADATA_KEYS),
                    "score": float(scores[i].item()),
                    "prob": float(probs[i].item()),
                    "rank": int(ranks[i].item()),
                }
                if seen_train is not None:
                    out_cand["seen_in_train"] = (
                        "[SEEN_TRAIN]"
                        if (h_idx, r_idx, cand["entity_idx"]) in seen_train
                        else "[UNSEEN_TRAIN]"
                    )
                scored_candidates.append(out_cand)

            ranked_candidates = sorted(scored_candidates, key=lambda x: x["rank"])

            gold_letters = [
                prepared["candidates"][g].get("letter") for g in gold_candidate_indices
            ]
            gold_ranks_by_letter = {
                prepared["candidates"][g].get("letter"): filtered_gold_ranks[g]
                for g in gold_candidate_indices
            }

            out_record = {
                "record_type": record.get("record_type"),
                "qid": record.get("qid"),
                "relation": record.get("relation"),
                "relation_definition": record.get("relation_definition"),
                "tail_type": record.get("tail_type"),
                "regime": regime,
                "condition": "PH_1HOPCTX",  # record.get("condition"),
                "shuffle": int(record.get("shuffle", 0) or 0),
                "context_split": record.get("context_split"),
                "evaluation_mode": args.graph_mode,
                "model_backend": args.model_backend,
                "skipped": False,
                "head": record.get("head"),
                "gold_tail": record.get("gold_tail"),
                "gold_letter": record.get("gold_letter"),
                **copy_existing_fields(record, RECORD_AVAILABILITY_METADATA_KEYS),
                "availability_sampling": record.get("availability_sampling"),
                "availability_bucket": record.get("availability_bucket"),
                "availability_focus_role": record.get("availability_focus_role"),
                "availability_score_kind": record.get("availability_score_kind"),
                "availability_num_bins": record.get("availability_num_bins"),
                "availability_bin_idx": (
                    availability_bin.get("availability_bin_idx")
                    if availability_bin
                    else record.get("availability_bin_idx")
                ),
                "availability_bin_start": (
                    availability_bin.get("availability_bin_start")
                    if availability_bin
                    else record.get("availability_bin_start")
                ),
                "availability_bin_end": (
                    availability_bin.get("availability_bin_end")
                    if availability_bin
                    else record.get("availability_bin_end")
                ),
                "availability_bin_label": (
                    availability_bin.get("availability_bin_label")
                    if availability_bin
                    else record.get("availability_bin_label")
                ),
                "gold_availability_score": get_gold_availability_score(record),
                "gold_availability_score_kind": record.get(
                    "gold_availability_score_kind"
                ),
                "gold_current_score": record.get("gold_current_score"),
                "gold_degree_percentile_score": record.get(
                    "gold_degree_percentile_score"
                ),
                "gold_degree_percentile_rank": record.get(
                    "gold_degree_percentile_rank"
                ),
                "availability_metric_score_field": args.availability_metric_score,
                "availability_metric_score_value": availability_score,
                "head_score": record.get("head_score"),
                "tail_score": record.get("tail_score"),
                "focus_score": record.get("focus_score"),
                "candidate_availability_match_mode": record.get(
                    "candidate_availability_match_mode"
                ),
                "candidate_availability_match_window": record.get(
                    "candidate_availability_match_window"
                ),
                "head_entity_idx": int(h_idx),
                "relation_idx": int(r_idx),
                "gold_tail_entity_idx": int(prepared["gold_tail_idx"]),
                "gold_candidate_idx": int(gold_candidate_idx),
                "gold_candidate_indices": [int(g) for g in gold_candidate_indices],
                "n_gold": int(n_gold),
                "gold_letters": gold_letters,
                "gold_ranks": {k: int(v) for k, v in gold_ranks_by_letter.items()},
                # Required by comparison script listwise parser
                "gold_rank": int(gold_rank),
                "rr": float(1.0 / gold_rank),
                "hits@1": int(gold_rank <= 1),
                "hits@3": int(gold_rank <= 3),
                "hits@10": int(gold_rank <= 10),
                # Macro over golds (mean) and best (min) variants.
                "rr_macro": float(rr_macro),
                "hits_macro@1": sum(int(r <= 1) for r in gold_ranks_list) / n_gold,
                "hits_macro@3": sum(int(r <= 3) for r in gold_ranks_list) / n_gold,
                "hits_macro@10": sum(int(r <= 10) for r in gold_ranks_list) / n_gold,
                "gold_rank_best": int(gold_rank_best),
                "rr_best": float(1.0 / gold_rank_best),
                "hits_best@1": int(gold_rank_best <= 1),
                "hits_best@3": int(gold_rank_best <= 3),
                "hits_best@10": int(gold_rank_best <= 10),
                "confidence": float(confidence),
                # Keep richer aliases / extra fields
                "reciprocal_rank": float(1.0 / gold_rank),
                "top_candidate_idx": int(top_idx),
                "top_candidate_letter": top_candidate.get("letter"),
                "top_candidate_name": top_candidate.get("name"),
                "top_candidate_type": top_candidate.get("type"),
                "confidence_source": "top_ranked_candidate_prob_sigmoid",
                "candidates_scored": scored_candidates,
                "candidates_ranked": ranked_candidates,
                "context_source": (
                    args.context_source
                    if args.graph_mode == "context_restricted"
                    else None
                ),
                "context_scope": (
                    args.context_scope
                    if args.graph_mode == "context_restricted"
                    else None
                ),
                "relation_graph_mode": (
                    args.relation_graph_mode
                    if args.graph_mode == "context_restricted"
                    else None
                ),
                "remove_query_edge": bool(
                    args.remove_query_edge
                    if args.graph_mode == "context_restricted"
                    else False
                ),
            }

            if context_meta is not None:
                for k, v in context_meta.items():
                    if k != "skip_reason":
                        out_record[k] = v

            fout.write(json.dumps(out_record) + "\n")

            if args.print_top_k > 0:
                pretty_print_result(record, ranked_candidates, top_k=args.print_top_k)

    ablation_settings = {
        "model_backend": args.model_backend,
        "graph_mode": args.graph_mode,
        "context_source": args.context_source
        if args.graph_mode == "context_restricted"
        else None,
        "context_scope": args.context_scope
        if args.graph_mode == "context_restricted"
        else None,
        "relation_graph_mode": args.relation_graph_mode
        if args.graph_mode == "context_restricted"
        else None,
        "expected_context_split": args.expected_context_split,
        "head_budget": args.head_budget
        if args.graph_mode == "context_restricted"
        else None,
        "tail_budget": args.tail_budget
        if args.graph_mode == "context_restricted"
        else None,
        "truncate_tail_budget_by_gold_degree": (
            bool(args.truncate_tail_budget_by_gold_degree)
            if args.graph_mode == "context_restricted"
            else None
        ),
        "head_mode": args.head_mode
        if args.graph_mode == "context_restricted"
        else None,
        "tail_mode": args.tail_mode
        if args.graph_mode == "context_restricted"
        else None,
        "remove_query_edge": bool(
            args.remove_query_edge if args.graph_mode == "context_restricted" else False
        ),
        "context_seed": args.context_seed
        if args.graph_mode == "context_restricted"
        else None,
        "sampled_context_selection": (
            args.sampled_context_selection
            if args.graph_mode == "context_restricted"
            else None
        ),
        "availability_metric_score": args.availability_metric_score,
        "availability_metric_bins": args.availability_metric_bins,
        "availability_metric_min_score": args.availability_metric_min_score,
        "availability_metric_max_score": args.availability_metric_max_score,
    }

    metrics = {
        "evaluation_mode": args.graph_mode,
        "expected_context_split": args.expected_context_split,
        "num_unique_input_records": len(unique_records),
        "num_evaluated_records": overall_metrics["num_queries"],
        "num_skipped_records": int(sum(skipped_overall.values())),
        "skipped_by_reason": dict(skipped_overall),
        "overall": finalize_metric_bucket(overall_metrics, args.eval_set_size),
        "by_regime": {
            regime: finalize_metric_bucket(regime_metrics[regime], args.eval_set_size)
            for regime in all_regimes
        },
        "by_availability": finalize_availability_metric_map(
            availability_metrics,
            args.eval_set_size,
        ),
        "by_regime_by_availability": {
            regime: finalize_availability_metric_map(
                regime_availability_metrics[regime],
                args.eval_set_size,
            )
            for regime in all_regimes
        },
        "skipped_by_regime": {
            regime: dict(skipped_by_regime[regime])
            for regime in sorted(skipped_by_regime.keys())
        },
        "ablation_settings": ablation_settings,
    }

    with open(args.metrics_json, "w") as f:
        json.dump(metrics, f, indent=2)

    report = {
        "input_summary": input_summary,
        "dataset_checks": {
            "train_equals_full_exact_set": train_equals_full,
            "train_num_total_equals_full_num_total": train_size_equals_full_size,
            "split_summary": split_summary,
            "split_overlaps": overlaps,
        },
        "candidate_audit": candidate_audit,
        "context_availability": context_availability,
        "evaluation": metrics,
        "ablation_settings": ablation_settings,
    }

    with open(args.report_json, "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== Leakage audit summary ===")
    print(f"train == full set? {train_equals_full}")
    print(f"train total count == full total count? {train_size_equals_full_size}")
    print(f"train ∩ valid: {overlaps['train_valid']['count']}")
    print(f"train ∩ test:  {overlaps['train_test']['count']}")
    print(f"valid ∩ test:  {overlaps['valid_test']['count']}")

    print("\nCandidate audit overall:")
    print(json.dumps(candidate_audit["overall"], indent=2))

    print("\nCandidate audit by regime:")
    print(json.dumps(candidate_audit["by_regime"], indent=2))

    print("\nContext availability overall:")
    print(json.dumps(context_availability["overall"], indent=2))

    print("\nEvaluation metrics overall:")
    print(json.dumps(metrics["overall"], indent=2))

    print("\nEvaluation metrics by regime:")
    print(json.dumps(metrics["by_regime"], indent=2))

    print("\nEvaluation metrics by availability:")
    print(json.dumps(metrics["by_availability"], indent=2))

    print("\nSkipped by reason:")
    print(json.dumps(metrics["skipped_by_reason"], indent=2))

    print(f"\nScores written to: {args.output_jsonl}")
    print(f"Metrics written to: {args.metrics_json}")
    print(f"Audit report written to: {args.report_json}")


if __name__ == "__main__":
    main()
