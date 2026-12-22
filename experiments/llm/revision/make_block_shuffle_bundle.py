"""Build a content-scrambled control bundle from a frozen fresh bundle.

Motivation
----------
``Delta_ctx,ph`` is interpreted as the value of supplied relational evidence.
A sceptic can object that a delexicalised model need not read the edges at all:
under RAND the gold is better connected than a random type-matched distractor,
so block *size* alone carries signal (the stored-context-count baseline reaches
MRR 0.271 against a 0.180 floor). This script builds the control that separates
content from volume, for a subsequent paired model run.

Modes
-----
size_preserving (default)
    Each candidate keeps a block of exactly its original length, but the edges
    are drawn from the pooled blocks of the *other* candidates in the same
    record. Every volume cue is preserved exactly; every content cue tying a
    block to its own candidate is destroyed. This is the mode that isolates the
    quantity explanation, and it is the one to run first.

permute
    Blocks are moved between candidates as whole units under a derangement, so
    no candidate keeps its own block. Volume cues move with the blocks, so the
    per-candidate count cue is destroyed as well. Useful as a second arm: it
    bounds the combined contribution of content and volume.

In both modes the head block is left untouched, the candidate set, gold
designation, ordering and all other fields are unchanged, and the relabelled
edges are re-centred so that ``center_role`` and ``rendered`` remain internally
consistent with the candidate that now owns the block.

The output is a new immutable bundle directory. Nothing is overwritten. Run the
exposure audit on the result before submitting any model job, then run Flash on
the control bundle with the same adapter, seeds and shuffles as the primary
PH_1HOPCTX arm and compare paired per-qid reciprocal ranks.

Usage
-----
python -m experiments.llm.revision.make_block_shuffle_bundle \
    --source-bundle data/outputs/revision_v2/<bundle-id> \
    --output-dir data/outputs/revision_v2/<bundle-id>_blockshuffle_sizepreserving \
    --mode size_preserving \
    --shuffle-seed 4703
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
from pathlib import Path
from typing import Any

MODES = ("size_preserving", "permute")


def hash_file(path: Path) -> str:
    """Hash a file with SHA-256."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_key(value: object) -> str:
    """Return a canonical JSON encoding for hashing."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def node_pair(value: Any) -> tuple[str, str]:
    """Return a canonical (name, type) key for a serialized node."""
    if isinstance(value, dict):
        if "node_id" in value:
            raw = value["node_id"]
            return (str(raw[0]), str(raw[1]))
        return (str(value["name"]), str(value["type"]))
    return (str(value[0]), str(value[1]))


def recentre(edge: dict[str, Any], owner: tuple[str, str]) -> dict[str, Any]:
    """Return a copy of ``edge`` whose center_role matches its new owner.

    A block moved to a different candidate no longer contains that candidate as
    an endpoint. ``center_role`` would otherwise assert a membership that is
    false. We set it to ``foreign`` so downstream renderers and audits can see
    that the block is a control, rather than silently carrying a stale value.
    """
    moved = copy.deepcopy(edge)
    source = node_pair(edge["source"])
    target = node_pair(edge["target"])
    if owner == source:
        moved["center_role"] = "source"
    elif owner == target:
        moved["center_role"] = "target"
    else:
        moved["center_role"] = "foreign"
    moved["control_origin"] = "block_shuffle"
    return moved


def derangement(count: int, rng: random.Random) -> list[int]:
    """Return a permutation of range(count) with no fixed point."""
    if count < 2:
        message = "A derangement needs at least two elements."
        raise ValueError(message)
    while True:
        order = list(range(count))
        rng.shuffle(order)
        if all(index != value for index, value in enumerate(order)):
            return order


def shuffle_record(
    record: dict[str, Any], *, mode: str, shuffle_seed: int
) -> dict[str, Any]:
    """Return a copy of ``record`` with candidate context blocks scrambled."""
    out = copy.deepcopy(record)
    candidates = out["candidates"]
    count = len(candidates)
    blocks = [list(candidate.get("context_edges", [])) for candidate in candidates]
    owners = [node_pair(candidate) for candidate in candidates]

    seed_material = f"{shuffle_seed}|{record['qid']}|{record['regime']}|{mode}"
    rng = random.Random(
        int(hashlib.sha256(seed_material.encode()).hexdigest()[:12], 16)
    )

    if mode == "permute":
        order = derangement(count, rng)
        new_blocks = [blocks[source] for source in order]
    elif mode == "size_preserving":
        new_blocks = []
        for index in range(count):
            wanted = len(blocks[index])
            pool = [
                edge
                for other, block in enumerate(blocks)
                if other != index
                for edge in block
            ]
            # Deduplicate on the directed triple so a candidate cannot receive
            # the same edge twice; sort first so sampling is reproducible.
            seen: set[tuple[str, str, str, str, str]] = set()
            unique: list[dict[str, Any]] = []
            for edge in sorted(pool, key=stable_key):
                source = node_pair(edge["source"])
                target = node_pair(edge["target"])
                key = (
                    source[0],
                    source[1],
                    str(edge["relation"]),
                    target[0],
                    target[1],
                )
                if key not in seen:
                    seen.add(key)
                    unique.append(edge)
            if wanted > len(unique):
                # Not enough foreign material; keep the deficit explicit rather
                # than padding with the candidate's own edges.
                chosen = list(unique)
            else:
                chosen = rng.sample(unique, wanted)
            new_blocks.append(chosen)
    else:
        message = f"Unknown mode: {mode}"
        raise ValueError(message)

    deficits = 0
    for candidate, owner, block, original in zip(
        candidates, owners, new_blocks, blocks, strict=True
    ):
        candidate["context_edges"] = [recentre(edge, owner) for edge in block]
        if mode == "size_preserving" and len(block) != len(original):
            deficits += 1

    out["control_mode"] = mode
    out["control_shuffle_seed"] = shuffle_seed
    out["control_size_deficits"] = deficits
    out["condition"] = "PH_1HOPCTX_CONTROL"
    out["evidence_edge_hash"] = hashlib.sha256(
        stable_key(
            [
                out["head_context_edges"],
                [
                    [owner[0], owner[1], candidate["context_edges"]]
                    for owner, candidate in sorted(
                        zip(owners, candidates, strict=True), key=lambda item: item[0]
                    )
                ],
            ]
        ).encode()
    ).hexdigest()
    return out


def main() -> None:
    """Write a control bundle beside the source bundle."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-bundle", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, default="size_preserving")
    parser.add_argument("--shuffle-seed", type=int, default=4703)
    parser.add_argument("--glob", default="candidates_seed*_*.jsonl")
    args = parser.parse_args()

    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(
            f"Refusing to write into a non-empty directory: {args.output_dir}"
        )

    paths = sorted(args.source_bundle.glob(args.glob))
    if not paths:
        raise SystemExit(f"No candidate files matching {args.glob!r}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    totals = {"records": 0, "size_deficit_records": 0}

    for path in paths:
        with path.open(encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
        target = args.output_dir / path.name
        with target.open("w", encoding="utf-8") as handle:
            for record in records:
                shuffled = shuffle_record(
                    record, mode=args.mode, shuffle_seed=args.shuffle_seed
                )
                totals["records"] += 1
                if shuffled["control_size_deficits"]:
                    totals["size_deficit_records"] += 1
                handle.write(json.dumps(shuffled, sort_keys=True) + "\n")

    source_manifest = args.source_bundle / "manifest.json"
    manifest = {
        "control_bundle": True,
        "mode": args.mode,
        "shuffle_seed": args.shuffle_seed,
        "generator_sha256": hash_file(Path(__file__)),
        "source_bundle": str(args.source_bundle),
        "source_manifest_sha256": (
            hash_file(source_manifest) if source_manifest.exists() else None
        ),
        "source_sha256": {path.name: hash_file(path) for path in paths},
        "output_sha256": {
            path.name: hash_file(path)
            for path in sorted(args.output_dir.glob("*.jsonl"))
        },
        "totals": totals,
        "note": (
            "Candidate context blocks are scrambled. Head blocks, candidates, "
            "gold designation and ordering are unchanged. Not a scientific "
            "result on its own: pair per-qid against the primary PH_1HOPCTX arm."
        ),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    print(f"mode                 : {args.mode}")
    print(f"records written      : {totals['records']}")
    print(f"size-deficit records : {totals['size_deficit_records']}")
    print(f"output               : {args.output_dir}")
    print("\nNext: run audit_context_exposure.py on this directory, then submit")
    print("the Flash PH_1HOPCTX arm against it with unchanged seeds and shuffles.")


if __name__ == "__main__":
    main()
