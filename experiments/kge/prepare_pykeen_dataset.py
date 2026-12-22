r"""Convert a KnowledgeGraph pickle to a PyKEENDataset pickle.

If the KG has per-edge ``data["split"]`` attributes (values ``"train"``,
``"val"``/``"validation"``, ``"test"``), those are used directly and
``--validation-split``/``--test-split`` are ignored.  Otherwise, a ratio-based
random split is applied.

Usage
-----
python experiments/kge/prepare_pykeen_dataset.py \\
    --kg-path data/inputs/BioMedKGs/ikraph/ikraph_human_granular_with_data_random.pkl \\
    --out data/kge/ikraph_random_pykeen_dataset.pkl
"""

from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

# Allow imports from the repo root regardless of cwd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    p = argparse.ArgumentParser(
        description="Convert a KnowledgeGraph pickle to a PyKEENDataset pickle.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--kg-path",
        required=True,
        type=Path,
        help="Path to a pickled KnowledgeGraph.",
    )
    p.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output path for the pickled PyKEENDataset.",
    )
    p.add_argument(
        "--validation-split",
        type=float,
        default=0.1,
        help="Validation fraction (ratio-based mode only; ignored if split labels exist).",
    )
    p.add_argument(
        "--test-split",
        type=float,
        default=0.1,
        help="Test fraction (ratio-based mode only; ignored if split labels exist).",
    )
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    """Run the KG → PyKEEN dataset conversion pipeline."""
    args = parse_args()

    from knowledge_graph.io.adapters import PyKEENAdapter  # noqa: PLC0415

    print(f"Loading KG from {args.kg_path} ...")
    with args.kg_path.open("rb") as f:
        kg = pickle.load(f)

    print(f"  Nodes: {kg.number_of_nodes():,}  Edges: {kg.number_of_edges():,}")

    any_split = any("split" in d for _, _, d in kg.edges(data=True))
    if any_split:
        print("  Per-edge 'split' labels detected — using them directly.")
    else:
        print(
            f"  No split labels found — ratio-based split "
            f"(val={args.validation_split}, test={args.test_split}, seed={args.seed})."
        )

    dataset = PyKEENAdapter.to_dataset(
        kg,
        validation_split=args.validation_split,
        test_split=args.test_split,
        random_state=args.seed,
    )

    print(f"  Train:     {dataset.training.num_triples:,} triples")
    print(f"  Valid:     {dataset.validation.num_triples:,} triples")
    print(f"  Test:      {dataset.testing.num_triples:,} triples")
    print(f"  Entities:  {len(dataset.entity_to_idx):,}")
    print(f"  Relations: {len(dataset.relation_to_idx):,}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as f:
        pickle.dump(dataset, f)

    print(f"PyKEENDataset saved to {args.out}")


if __name__ == "__main__":
    main()
