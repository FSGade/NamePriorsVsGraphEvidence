"""Native Track A filtered link-prediction eval for KGE models.

For each test triple ``(h, r, t)`` of the evaluated relations, the trained
PyKEEN model scores every entity of the relation's range type as a candidate
tail. Known positives for ``(h, r, .)`` (from train + validation + test) are
removed before the rank of the true tail is computed (filtered ranking). The
script reports filtered MRR and Hits@{1, 3, 10} per model and emits the LaTeX
rows for ``tab:tracka_results`` plus a tidy CSV.

This is an evaluation pass over existing checkpoints; no training is performed.

Notes
-----
- Tail-only ranking, matching the Track A definition in the manuscript
  ("ranks all candidate tails of the appropriate range type").
- Ranks use the *realistic* convention (mean of optimistic and pessimistic),
  matching PyKEEN's default rank aggregation under score ties.
- Entity types are read from the PyKEEN factory labels (``"name|type"``) so the
  indexing always matches ``mapped_triples``.
"""

from __future__ import annotations

import argparse
import csv
import pickle
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from collections.abc import Mapping

    from knowledge_graph.io.adapters.pykeen import PyKEENDataset
    from pykeen.models import Model
    from pykeen.triples import TriplesFactory

RELATIONS: tuple[str, ...] = ("Biomarker_Disease", "Suppression", "Target_Disease")
MODEL_ORDER: tuple[str, ...] = ("TransE", "RotatE", "ComplEx", "DistMult")
HITS_KS: tuple[int, ...] = (1, 3, 10)


@dataclass
class RankMetrics:
    """Accumulator for filtered ranking metrics."""

    n: int = 0
    mrr_sum: float = 0.0
    hits: dict[int, int] = field(default_factory=lambda: dict.fromkeys(HITS_KS, 0))

    def update(self, rank: float) -> None:
        """Add one query's realistic rank.

        Parameters
        ----------
        rank
            Filtered realistic rank of the true tail (``>= 1``).
        """
        self.n += 1
        self.mrr_sum += 1.0 / rank
        for k in HITS_KS:
            if rank <= k:
                self.hits[k] += 1

    @property
    def mrr(self) -> float:
        """Mean reciprocal rank."""
        return self.mrr_sum / self.n if self.n else 0.0

    def hits_at(self, k: int) -> float:
        """Hits@k as a fraction.

        Parameters
        ----------
        k
            Cut-off rank.

        Returns
        -------
        float
            Fraction of queries with rank ``<= k``.
        """
        return self.hits[k] / self.n if self.n else 0.0


def build_type_of_entity(factory: TriplesFactory) -> list[str]:
    """Return the type of every entity, indexed by entity id.

    Parameters
    ----------
    factory
        A PyKEEN ``TriplesFactory`` exposing ``entity_id_to_label``.

    Returns
    -------
    list of str
        ``types[idx]`` is the type suffix of entity ``idx``.
    """
    labels: Mapping[int, str] = factory.entity_id_to_label
    n = len(labels)
    types: list[str] = [""] * n
    for idx, label in labels.items():
        types[idx] = label.rsplit("|", 1)[-1]
    return types


def build_positive_index(
    dataset: PyKEENDataset,
) -> dict[tuple[int, int], set[int]]:
    """Build the filtered-ranking positive index over all splits.

    Parameters
    ----------
    dataset
        The loaded ``PyKEENDataset``.

    Returns
    -------
    dict
        Maps ``(head_id, relation_id)`` to the set of known tail ids across the
        training, validation and testing factories.
    """
    positives: dict[tuple[int, int], set[int]] = defaultdict(set)
    for attr in ("training", "validation", "testing"):
        factory: Any = getattr(dataset, attr)
        for head_idx, rel_idx, tail_idx in factory.mapped_triples.tolist():
            positives[(head_idx, rel_idx)].add(tail_idx)
    return positives


def realistic_rank(scores: torch.Tensor, true_score: torch.Tensor) -> torch.Tensor:
    """Compute the realistic filtered rank for a batch.

    Parameters
    ----------
    scores
        ``[batch, num_entities]`` candidate scores (higher is better); filtered
        and non-range-type entries are set to ``-inf``.
    true_score
        ``[batch]`` score of the true tail for each query.

    Returns
    -------
    torch.Tensor
        ``[batch]`` realistic ranks (mean of optimistic and pessimistic).
    """
    ts = true_score.unsqueeze(1)
    greater = (scores > ts).sum(dim=1)
    equal = (scores == ts).sum(dim=1)  # includes the true tail itself
    optimistic = greater + 1
    pessimistic = greater + equal
    return 0.5 * (optimistic + pessimistic).to(torch.float64)


def _rank_batch(
    model: Model,
    batch: torch.Tensor,
    rel_id: int,
    not_type: torch.Tensor,
    positives: dict[tuple[int, int], set[int]],
) -> list[float]:
    """Return filtered realistic ranks for one batch of test triples.

    Parameters
    ----------
    model
        Trained PyKEEN model.
    batch
        ``[b, 3]`` tensor of ``(head, relation, tail)`` test triples.
    rel_id
        Relation id shared by the batch.
    not_type
        Boolean mask of entities *not* of the relation's range type.
    positives
        Filtered positive index.

    Returns
    -------
    list of float
        Realistic filtered ranks, one per triple in the batch.
    """
    scores = model.predict_t(batch[:, :2])
    scores[:, not_type] = float("-inf")
    for i in range(batch.shape[0]):
        head_idx = int(batch[i, 0])
        tail_idx = int(batch[i, 2])
        known = positives.get((head_idx, rel_id))
        if known:
            for pos in known:
                if pos != tail_idx:
                    scores[i, pos] = float("-inf")
    true_score = scores[torch.arange(scores.shape[0]), batch[:, 2]]
    return realistic_rank(scores, true_score).tolist()


def evaluate_model(
    model: Model,
    dataset: PyKEENDataset,
    entity_types: list[str],
    positives: dict[tuple[int, int], set[int]],
    range_type: dict[str, str],
    *,
    batch_size: int,
    device: str,
) -> dict[str, RankMetrics]:
    """Run filtered tail-ranking for one model over the evaluated relations.

    Parameters
    ----------
    model
        Trained PyKEEN model.
    dataset
        Loaded ``PyKEENDataset``.
    entity_types
        Type of each entity, indexed by entity id.
    positives
        Filtered positive index from :func:`build_positive_index`.
    range_type
        Maps relation name to its tail (range) type.
    batch_size
        Number of queries scored per forward pass.
    device
        Torch device string.

    Returns
    -------
    dict
        Maps relation name (and ``"overall"``) to :class:`RankMetrics`.
    """
    factory: Any = dataset.testing
    rel_to_id: dict[str, int] = factory.relation_to_id
    test_triples = factory.mapped_triples

    type_mask_cache: dict[str, torch.Tensor] = {}
    for rtype in set(range_type.values()):
        mask = torch.tensor(
            [et == rtype for et in entity_types], dtype=torch.bool, device=device
        )
        type_mask_cache[rtype] = mask

    per_relation: dict[str, RankMetrics] = {rel: RankMetrics() for rel in RELATIONS}
    overall = RankMetrics()

    model.eval()
    with torch.no_grad():
        for relation in RELATIONS:
            if relation not in rel_to_id:
                continue
            rel_id = rel_to_id[relation]
            triples = test_triples[test_triples[:, 1] == rel_id]
            if triples.shape[0] == 0:
                continue
            not_type = ~type_mask_cache[range_type[relation]]

            for start in range(0, triples.shape[0], batch_size):
                batch = triples[start : start + batch_size].to(device)
                for rank in _rank_batch(model, batch, rel_id, not_type, positives):
                    per_relation[relation].update(rank)
                    overall.update(rank)

    result = {rel: m for rel, m in per_relation.items() if m.n > 0}
    result["overall"] = overall
    return result


def load_dataset(pkl_path: Path) -> PyKEENDataset:
    """Load a ``PyKEENDataset`` pickle.

    Parameters
    ----------
    pkl_path
        Path to ``pykeen_dataset.pkl``.

    Returns
    -------
    Any
        The loaded dataset object.
    """
    with pkl_path.open("rb") as handle:
        return pickle.load(handle)


def infer_range_types(
    dataset: PyKEENDataset, entity_types: list[str]
) -> dict[str, str]:
    """Infer each relation's modal tail (range) type from the training split.

    Parameters
    ----------
    dataset
        Loaded ``PyKEENDataset``.
    entity_types
        Type of each entity, indexed by entity id.

    Returns
    -------
    dict
        Maps relation name to its modal tail type.
    """
    factory: Any = dataset.training
    id_to_rel: dict[int, str] = factory.relation_id_to_label
    counts: dict[str, dict[str, int]] = {rel: defaultdict(int) for rel in RELATIONS}
    for _head_idx, rel_idx, tail_idx in factory.mapped_triples.tolist():
        rel = id_to_rel[rel_idx]
        if rel in counts:
            counts[rel][entity_types[tail_idx]] += 1
    range_type: dict[str, str] = {}
    for rel, tallies in counts.items():
        if tallies:
            range_type[rel] = max(tallies, key=lambda k: tallies[k])
    return range_type


def write_outputs(
    results: dict[str, dict[str, RankMetrics]],
    split: str,
    tables_path: Path,
    csv_path: Path,
) -> None:
    """Write the LaTeX rows and CSV summary.

    Parameters
    ----------
    results
        Maps model name to its per-relation/overall metrics.
    split
        Split label (used in metadata only).
    tables_path
        Destination ``.tex`` row file.
    csv_path
        Destination ``.csv`` file.
    """
    lines: list[str] = []
    for model_name in MODEL_ORDER:
        res = results.get(model_name)
        if res is None:
            continue
        overall = res["overall"]
        lines.append(
            f"KGE & {model_name} & {overall.mrr:.3f} & "
            f"{overall.hits_at(1):.3f} & {overall.hits_at(3):.3f} & "
            f"{overall.hits_at(10):.3f}\\\\"
        )
    tables_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["split", "model", "relation", "n", "mrr", "h@1", "h@3", "h@10"]
        )
        for model_name in MODEL_ORDER:
            res = results.get(model_name)
            if res is None:
                continue
            for key, metrics in res.items():
                writer.writerow(
                    [
                        split,
                        model_name,
                        key,
                        metrics.n,
                        f"{metrics.mrr:.6f}",
                        f"{metrics.hits_at(1):.6f}",
                        f"{metrics.hits_at(3):.6f}",
                        f"{metrics.hits_at(10):.6f}",
                    ]
                )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns
    -------
    argparse.Namespace
        Parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", default="2000")
    parser.add_argument("--kge-root", type=Path, default=Path("data/kge"))
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=Path("papers/kg_llm_ood_paper/tables"),
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--max-per-relation",
        type=int,
        default=0,
        help="If > 0, cap test queries per relation (debug/smoke only).",
    )
    return parser.parse_args()


def main() -> None:
    """Run the native Track A KGE evaluation."""
    args = parse_args()
    split_dir = args.kge_root / f"ikraph_{args.split}_kge_rerank"
    dataset = load_dataset(split_dir / "pykeen_dataset.pkl")
    entity_types = build_type_of_entity(dataset.testing)
    positives = build_positive_index(dataset)
    range_type = infer_range_types(dataset, entity_types)
    print(f"[info] range types: {range_type}")

    if args.max_per_relation > 0:
        _smoke_truncate(dataset, args.max_per_relation)

    results: dict[str, dict[str, RankMetrics]] = {}
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    tables_path = args.tables_dir / "tab_tracka_native_kge_rows.tex"
    csv_path = args.kge_root / f"tracka_native_metrics_{args.split}.csv"
    for model_name in MODEL_ORDER:
        ckpt = split_dir / model_name / "pipeline" / "trained_model.pkl"
        if not ckpt.is_file():
            print(f"[skip] no checkpoint for {model_name}: {ckpt}")
            continue
        model = torch.load(ckpt, map_location=args.device, weights_only=False)
        res = evaluate_model(
            model,
            dataset,
            entity_types,
            positives,
            range_type,
            batch_size=args.batch_size,
            device=args.device,
        )
        results[model_name] = res
        overall = res["overall"]
        print(
            f"[ok] {model_name}: MRR={overall.mrr:.4f} "
            f"H@1={overall.hits_at(1):.4f} H@10={overall.hits_at(10):.4f} "
            f"(n={overall.n})",
            flush=True,
        )
        # Persist after each model so an OOM/preemption cannot lose prior work.
        write_outputs(results, args.split, tables_path, csv_path)

    write_outputs(results, args.split, tables_path, csv_path)
    print("[done] wrote Track A native KGE rows")


def _smoke_truncate(dataset: PyKEENDataset, cap: int) -> None:
    """Cap test triples per relation for a fast smoke run.

    Parameters
    ----------
    dataset
        Loaded ``PyKEENDataset`` (mutated in place).
    cap
        Maximum number of test triples to keep per evaluated relation.
    """
    factory: Any = dataset.testing
    rel_to_id: dict[str, int] = factory.relation_to_id
    keep_ids = {rel_to_id[r] for r in RELATIONS if r in rel_to_id}
    mt = factory.mapped_triples
    kept_rows: list[torch.Tensor] = []
    seen: dict[int, int] = defaultdict(int)
    for row in mt:
        rel = int(row[1])
        if rel in keep_ids and seen[rel] < cap:
            kept_rows.append(row)
            seen[rel] += 1
    factory.mapped_triples = torch.stack(kept_rows)


if __name__ == "__main__":
    main()
