"""Train a transductive PyKEEN KGE model on a pickled PyKEENDataset.

Mirrors the structure of ``models/ULTRA/script/run_custom.py`` but uses the
PyKEEN pipeline instead of the ULTRA training loop.

The trained model is saved as ``{output_dir}/model.pt`` in the format expected
by ``load_pykeen_model()`` in the rerank pipeline::

    {"model": <pykeen_model, moved to CPU>}

Usage
-----
python models/ULTRA/kge.py \\
    --dataset /path/to/dataset.pkl \\
    --model TransE \\
    --output_dir ./outputs/transe \\
    [--embedding_dim 200] [--num_epochs 100] [--batch_size 1024] \\
    [--lr 5e-4] [--gpus "[0]"] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import torch

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

separator = ">" * 30
line = "-" * 30

# PyKEEN model classes known to support a plain ``embedding_dim`` kwarg.
# Models with special requirements (TransR, TuckER, RESCAL) can still be
# selected; pass extra hyperparameters via --model_kwargs_json if needed.
PYKEEN_MODELS = [
    "BoxE",
    "ComplEx",
    "DistMult",
    "HolE",
    "MuRE",
    "QuatE",
    "RESCAL",
    "RotatE",
    "SE",
    "TransD",
    "TransE",
    "TransH",
    "TransR",
    "TuckER",
    "UM",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train a transductive PyKEEN KGE model on a PyKEENDataset pickle.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # --- data ---
    p.add_argument(
        "--dataset",
        required=True,
        help="Path to a pickled PyKEENDataset (produced by PyKEENAdapter).",
    )

    # --- model ---
    p.add_argument(
        "--model",
        default="TransE",
        choices=PYKEEN_MODELS,
        help="PyKEEN model class name.",
    )
    p.add_argument(
        "--embedding_dim",
        type=int,
        default=200,
        help="Embedding dimension. Must be even for RotatE.",
    )
    p.add_argument(
        "--model_kwargs_json",
        default=None,
        help=(
            "Optional JSON string of extra model kwargs, merged with --embedding_dim. "
            "Example: '{\"scoring_fct_norm\": 1}' for TransE L1 norm."
        ),
    )

    # --- training ---
    p.add_argument("--num_epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument(
        "--num_negs",
        type=int,
        default=64,
        help="Negatives per positive (sLCWA only).",
    )
    p.add_argument(
        "--training_loop",
        choices=["sLCWA", "LCWA"],
        default="sLCWA",
        help="sLCWA uses negative sampling; LCWA scores all entities per triple.",
    )
    p.add_argument(
        "--loss",
        choices=[
            "BCEAfterSigmoidLoss",
            "BCEWithLogitsLoss",
            "MarginRankingLoss",
            "NSSALoss",
            "SoftplusLoss",
        ],
        default="BCEAfterSigmoidLoss",
        help="Training loss. BCEAfterSigmoidLoss matches ULTRA's BCE-with-logits regime.",
    )
    p.add_argument(
        "--margin",
        type=float,
        default=None,
        help="Margin for MarginRankingLoss (ignored for other losses).",
    )

    # --- evaluation ---
    p.add_argument("--eval_batch_size", type=int, default=512)

    # --- checkpointing (spot-instance resume) ---
    p.add_argument(
        "--checkpoint_frequency",
        type=int,
        default=5,
        help=(
            "Save a mid-training checkpoint every N epochs so the job can resume "
            "after a spot-instance preemption. PyKEEN automatically resumes from "
            "the latest checkpoint when pipeline() is called again with the same "
            "checkpoint_directory. Set to 0 to disable."
        ),
    )

    # --- output / hardware ---
    p.add_argument(
        "--output_dir",
        required=True,
        help="Directory for model checkpoint, metrics, and pipeline artefacts.",
    )
    p.add_argument(
        "--gpus",
        default="[0]",
        help="JSON list of GPU indices, e.g. '[0]'. Pass '[]' to force CPU.",
    )
    p.add_argument("--seed", type=int, default=42)

    return p.parse_args()


def get_device(gpus_str: str) -> torch.device:
    """Resolve a :class:`torch.device` from the ``--gpus`` JSON string."""
    try:
        gpus = json.loads(gpus_str)
    except (json.JSONDecodeError, TypeError, ValueError):
        gpus = []
    if not gpus or not torch.cuda.is_available():
        return torch.device("cpu")
    local_rank = int(os.getenv("LOCAL_RANK", 0))
    gpu_idx = gpus[min(local_rank, len(gpus) - 1)]
    return torch.device(f"cuda:{gpu_idx}")


def train(
    dataset,
    args: argparse.Namespace,
    device: torch.device,
    output_dir: Path,
):
    """Run the PyKEEN pipeline and return a
    :class:`pykeen.pipeline.PipelineResult`."""
    from pykeen.pipeline import pipeline

    # Base model kwargs — merge with any extra overrides supplied via JSON
    model_kwargs: dict = {"embedding_dim": args.embedding_dim}
    if args.model_kwargs_json:
        model_kwargs.update(json.loads(args.model_kwargs_json))

    training_kwargs: dict = {
        "num_epochs": args.num_epochs,
        "batch_size": args.batch_size,
    }

    # Per-epoch checkpointing so spot-instance preemptions can be resumed.
    # PyKEEN resumes automatically when pipeline() finds an existing checkpoint
    # in checkpoint_directory with the matching checkpoint_name.
    if args.checkpoint_frequency > 0:
        training_kwargs["checkpoint_name"] = "training_checkpoint.pt"
        training_kwargs["checkpoint_directory"] = str(output_dir)
        training_kwargs["checkpoint_frequency"] = args.checkpoint_frequency

    loss_kwargs: dict | None = None
    if args.loss == "MarginRankingLoss" and args.margin is not None:
        loss_kwargs = {"margin": args.margin}

    # Negative sampler is only valid for sLCWA
    negative_sampler = None
    negative_sampler_kwargs: dict | None = None
    if args.training_loop == "sLCWA":
        negative_sampler = "basic"
        negative_sampler_kwargs = {"num_negs_per_pos": args.num_negs}

    return pipeline(
        training=dataset.training,
        validation=dataset.validation,
        testing=dataset.testing,
        model=args.model,
        model_kwargs=model_kwargs,
        optimizer="Adam",
        optimizer_kwargs={"lr": args.lr},
        loss=args.loss,
        loss_kwargs=loss_kwargs,
        training_loop=args.training_loop,
        negative_sampler=negative_sampler,
        negative_sampler_kwargs=negative_sampler_kwargs,
        training_kwargs=training_kwargs,
        evaluation_kwargs={"batch_size": args.eval_batch_size},
        random_seed=args.seed,
        device=device,
    )


def main() -> None:
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device(args.gpus)
    if device.type == "cuda":
        torch.cuda.set_device(device)

    # ------------------------------------------------------------------ data
    print(separator)
    print(f"Loading dataset from {args.dataset}")
    with open(args.dataset, "rb") as f:
        dataset = pickle.load(f)

    print(line)
    print(f"Entities:  {len(dataset.entity_to_idx):,}")
    print(f"Relations: {len(dataset.relation_to_idx):,}")
    print(f"Train:     {dataset.training.num_triples:,} triples")
    print(f"Valid:     {dataset.validation.num_triples:,} triples")
    print(f"Test:      {dataset.testing.num_triples:,} triples")

    # --------------------------------------------------------------- config
    print(separator)
    print(f"Model:          {args.model}  (dim={args.embedding_dim})")
    print(f"Device:         {device}")
    print(f"Training loop:  {args.training_loop}")
    print(f"Loss:           {args.loss}")
    print(f"Epochs:         {args.num_epochs}  batch={args.batch_size}  lr={args.lr}")
    if args.training_loop == "sLCWA":
        print(f"Negatives/pos:  {args.num_negs}")

    # Save run config for reproducibility
    with open(output_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    # ---------------------------------------------------------------- train
    print(separator)
    if args.checkpoint_frequency > 0:
        ckpt_file = output_dir / "training_checkpoint.pt"
        if ckpt_file.exists():
            print(f"Resuming from checkpoint: {ckpt_file}")
        else:
            print(
                f"Checkpointing every {args.checkpoint_frequency} epochs → {ckpt_file}"
            )
    print("Training ...")
    result = train(dataset, args, device, output_dir)

    # ----------------------------------------------------------------- save
    print(separator)

    # PyKEEN native outputs: trained_model.pkl, results.json, metadata.json, etc.
    pipeline_dir = output_dir / "pipeline"
    result.save_to_directory(str(pipeline_dir))
    print(f"Pipeline artefacts saved to {pipeline_dir}")

    # Checkpoint compatible with load_pykeen_model() in the rerank pipeline:
    #   torch.load(path) → {"model": <model>}  (model has .score_hrt())
    ckpt_path = output_dir / "model.pt"
    torch.save({"model": result.model.cpu()}, ckpt_path)
    print(f"Rerank-compatible checkpoint saved to {ckpt_path}")

    # -------------------------------------------------------------- metrics
    print(separator)
    print("Test metrics:")
    print(line)
    try:
        df = result.metric_results.to_df()
        for _, row in df[df["Side"] == "both"].iterrows():
            print(f"  {row['Metric']:25s}  {row['Value']:.4f}")
    except Exception:
        print(str(result.metric_results))

    print(separator)
    print(f"Done. All outputs in {output_dir}")


if __name__ == "__main__":
    main()
