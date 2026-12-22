"""Collate the Track B candidate-set audit and relation-selection tables.

This is a pure post-processing step: it reads the frozen Gemini 3.1 Pro Track B
candidate JSONL for each iKraph split and the matching PyKEEN dataset pickle,
then emits the LaTeX rows for ``tab:candidate_audit`` and
``tab:relation_selection`` plus tidy CSV summaries.

No model inference or training is performed.

The candidate JSONL records (one per candidate *set*) carry the fields used here:

- ``regime``: ``RAND`` or ``MIXED``.
- ``relation`` / ``tail_type``: the queried relation and its range type.
- ``head`` / ``gold_tail`` / ``candidates``: each entity is
  ``{"name": ..., "type": ..., "node_id": [name, type], ...}``; candidates also
  carry ``is_gold``.
- ``original_ctx_feasible``: whether a one-hop context render was available.

The "known positive" audit column requires the set of true ``(head, relation,
tail)`` edges, which is read from the PyKEEN dataset pickle
(``training`` + ``validation`` + ``testing`` triples). When that pickle is
absent for a split (e.g. the random split), the column is emitted as ``--``.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

RELATIONS: tuple[str, ...] = ("Biomarker_Disease", "Suppression", "Target_Disease")
SPLITS: tuple[str, ...] = ("2000", "2010", "2020", "random")
REGIME_ORDER: tuple[str, ...] = ("RAND", "MIXED")


def entity_key(name: str, node_type: str) -> str:
    """Build the canonical ``name|type`` entity key.

    Parameters
    ----------
    name
        Entity display name (already includes any source identifier).
    node_type
        Entity type, e.g. ``"Gene"`` or ``"Disease"``.

    Returns
    -------
    str
        The ``"{name}|{type}"`` key used by the PyKEEN entity labels.
    """
    return f"{name}|{node_type}"


def load_positive_set(pkl_path: Path) -> set[tuple[str, str, str]] | None:
    """Load the set of known ``(head, relation, tail)`` edges for a split.

    Parameters
    ----------
    pkl_path
        Path to the split's ``pykeen_dataset.pkl``.

    Returns
    -------
    set of tuple of str or None
        Decoded ``(head_label, relation_label, tail_label)`` triples across the
        training, validation and testing factories, or ``None`` when the pickle
        is missing.

    Notes
    -----
    Entity labels are formatted ``"{name}|{type}"`` and relation labels are the
    bare relation names, matching the candidate-JSONL keys.
    """
    if not pkl_path.is_file():
        return None
    with pkl_path.open("rb") as handle:
        dataset: Any = pickle.load(handle)

    positives: set[tuple[str, str, str]] = set()
    for factory_name in ("training", "validation", "testing"):
        factory: Any = getattr(dataset, factory_name)
        ent: dict[int, str] = factory.entity_id_to_label
        rel: dict[int, str] = factory.relation_id_to_label
        for head_idx, rel_idx, tail_idx in factory.mapped_triples.tolist():
            positives.add((ent[head_idx], rel[rel_idx], ent[tail_idx]))
    return positives


def load_records(jsonl_path: Path) -> list[dict[str, Any]]:
    """Read all candidate-set records from a JSONL file.

    Parameters
    ----------
    jsonl_path
        Path to ``llm_trackb_candidates.jsonl``.

    Returns
    -------
    list of dict
        One decoded record per line.
    """
    records: list[dict[str, Any]] = []
    with jsonl_path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                records.append(json.loads(line))
    return records


@dataclass
class AuditAccumulator:
    """Running audit counts for one ``(split, regime)`` bucket."""

    n: int = 0
    gold_present: int = 0
    nongold_known_positive: int = 0
    duplicate: int = 0
    type_error: int = 0
    context_feasible: int = 0
    has_positives: bool = True

    def as_percentages(self) -> dict[str, float | None]:
        """Return the accumulated counts as percentages.

        Returns
        -------
        dict
            Percentage values keyed by audit column; ``nongold_known_positive``
            is ``None`` when no positive set was available.
        """
        denom = max(self.n, 1)
        kp: float | None = (
            100.0 * self.nongold_known_positive / denom if self.has_positives else None
        )
        return {
            "gold_present": 100.0 * self.gold_present / denom,
            "nongold_known_positive": kp,
            "duplicate": 100.0 * self.duplicate / denom,
            "type_error": 100.0 * self.type_error / denom,
            "context_feasible": 100.0 * self.context_feasible / denom,
        }


def audit_records(
    records: list[dict[str, Any]],
    positives: set[tuple[str, str, str]] | None,
) -> dict[str, AuditAccumulator]:
    """Compute per-regime audit statistics for one split.

    Parameters
    ----------
    records
        Candidate-set records for the split.
    positives
        Known ``(head, relation, tail)`` edges, or ``None`` if unavailable.

    Returns
    -------
    dict
        Mapping ``regime -> AuditAccumulator``.
    """
    buckets: dict[str, AuditAccumulator] = {
        regime: AuditAccumulator(has_positives=positives is not None)
        for regime in REGIME_ORDER
    }

    for rec in records:
        regime = str(rec["regime"])
        acc = buckets.setdefault(
            regime, AuditAccumulator(has_positives=positives is not None)
        )
        acc.n += 1

        tail_type = str(rec["tail_type"])
        relation = str(rec["relation"])
        head = rec["head"]
        head_key = entity_key(str(head["name"]), str(head["type"]))

        candidates: list[dict[str, Any]] = rec["candidates"]
        cand_keys = [entity_key(str(c["name"]), str(c["type"])) for c in candidates]

        if any(bool(c.get("is_gold")) for c in candidates):
            acc.gold_present += 1
        if len(cand_keys) != len(set(cand_keys)):
            acc.duplicate += 1
        if any(str(c["type"]) != tail_type for c in candidates):
            acc.type_error += 1
        if bool(rec.get("original_ctx_feasible")):
            acc.context_feasible += 1

        if positives is not None:
            leaked = any(
                not bool(c.get("is_gold")) and (head_key, relation, key) in positives
                for c, key in zip(candidates, cand_keys, strict=True)
            )
            if leaked:
                acc.nongold_known_positive += 1

    return buckets


@dataclass
class RelationStats:
    """Per-relation support and typing for the relation-selection table."""

    train: int = 0
    valid: int = 0
    test: int = 0
    head_types: Counter[str] = field(default_factory=Counter)
    tail_types: Counter[str] = field(default_factory=Counter)

    @property
    def domain_type(self) -> str:
        """Most common head (domain) type, or ``"--"`` if unseen."""
        return self.head_types.most_common(1)[0][0] if self.head_types else "--"

    @property
    def range_type(self) -> str:
        """Most common tail (range) type, or ``"--"`` if unseen."""
        return self.tail_types.most_common(1)[0][0] if self.tail_types else "--"


def relation_selection(pkl_path: Path) -> dict[str, RelationStats]:
    """Compute support counts and typing for the evaluated relations.

    Parameters
    ----------
    pkl_path
        Path to the split's ``pykeen_dataset.pkl``.

    Returns
    -------
    dict
        Mapping ``relation -> RelationStats`` for the relations in
        :data:`RELATIONS` that occur in the split.

    Notes
    -----
    Entity types are recovered from the ``"{name}|{type}"`` label suffix.
    """
    with pkl_path.open("rb") as handle:
        dataset: Any = pickle.load(handle)

    stats: dict[str, RelationStats] = {rel: RelationStats() for rel in RELATIONS}
    factory_attr = {"train": "training", "valid": "validation", "test": "testing"}
    for split_name, attr in factory_attr.items():
        factory: Any = getattr(dataset, attr)
        ent: dict[int, str] = factory.entity_id_to_label
        rel_label: dict[int, str] = factory.relation_id_to_label
        for head_idx, rel_idx, tail_idx in factory.mapped_triples.tolist():
            relation = rel_label[rel_idx]
            if relation not in stats:
                continue
            entry = stats[relation]
            setattr(entry, split_name, getattr(entry, split_name) + 1)
            entry.head_types[ent[head_idx].rsplit("|", 1)[-1]] += 1
            entry.tail_types[ent[tail_idx].rsplit("|", 1)[-1]] += 1
    return {rel: s for rel, s in stats.items() if (s.train + s.valid + s.test) > 0}


def _fmt_pct(value: float | None) -> str:
    """Format a percentage cell, using ``--`` for missing values."""
    return "--" if value is None else f"{value:.1f}"


def write_audit_table(
    audits: dict[str, dict[str, AuditAccumulator]],
    out_path: Path,
) -> None:
    """Write the LaTeX rows for ``tab:candidate_audit``.

    Parameters
    ----------
    audits
        Mapping ``split -> {regime -> AuditAccumulator}``.
    out_path
        Destination ``.tex`` file.
    """
    lines: list[str] = []
    for split in SPLITS:
        buckets = audits.get(split)
        if not buckets:
            continue
        for regime in REGIME_ORDER:
            acc = buckets.get(regime)
            if acc is None or acc.n == 0:
                continue
            pct = acc.as_percentages()
            lines.append(
                f"iKraph-{split} & {regime} & {acc.n} & "
                f"{_fmt_pct(pct['gold_present'])} & "
                f"{_fmt_pct(pct['nongold_known_positive'])} & "
                f"{_fmt_pct(pct['duplicate'])} & "
                f"{_fmt_pct(pct['type_error'])} & "
                f"{_fmt_pct(pct['context_feasible'])}\\\\"
            )
    lines.append("\\botrule")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_relation_table(
    stats: dict[str, RelationStats],
    split: str,
    out_path: Path,
) -> None:
    """Write the LaTeX rows for ``tab:relation_selection``.

    Parameters
    ----------
    stats
        Mapping ``relation -> RelationStats`` for the chosen split.
    split
        Split label used in the KG column.
    out_path
        Destination ``.tex`` file.
    """
    lines: list[str] = []
    for relation in RELATIONS:
        entry = stats.get(relation)
        if entry is None:
            continue
        rel_disp = relation.replace("_", r"\_")
        lines.append(
            f"iKraph-{split} & {rel_disp} & {entry.domain_type} & "
            f"{entry.range_type} & {entry.train} & {entry.valid} & "
            f"{entry.test}\\\\"
        )
    lines.append("\\botrule")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_audit_csv(
    audits: dict[str, dict[str, AuditAccumulator]],
    out_path: Path,
) -> None:
    """Write the tidy CSV summary of the candidate audit.

    Parameters
    ----------
    audits
        Mapping ``split -> {regime -> AuditAccumulator}``.
    out_path
        Destination ``.csv`` file.
    """
    header = [
        "split",
        "regime",
        "records",
        "gold_present_pct",
        "nongold_known_positive_pct",
        "duplicate_pct",
        "type_error_pct",
        "context_feasible_pct",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for split in SPLITS:
            buckets = audits.get(split)
            if not buckets:
                continue
            for regime in REGIME_ORDER:
                acc = buckets.get(regime)
                if acc is None or acc.n == 0:
                    continue
                pct = acc.as_percentages()
                writer.writerow(
                    [
                        split,
                        regime,
                        acc.n,
                        f"{pct['gold_present']:.4f}",
                        ""
                        if pct["nongold_known_positive"] is None
                        else f"{pct['nongold_known_positive']:.4f}",
                        f"{pct['duplicate']:.4f}",
                        f"{pct['type_error']:.4f}",
                        f"{pct['context_feasible']:.4f}",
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
    parser.add_argument(
        "--trackb-root",
        type=Path,
        default=Path("data/trackb"),
        help="Directory holding the per-split llm_trackb_* candidate folders.",
    )
    parser.add_argument(
        "--kge-root",
        type=Path,
        default=Path("data/kge"),
        help="Directory holding the per-split ikraph_*_kge_rerank folders.",
    )
    parser.add_argument(
        "--tables-dir",
        type=Path,
        default=Path("papers/kg_llm_ood_paper/tables"),
        help="Destination directory for the LaTeX row files.",
    )
    parser.add_argument(
        "--relation-split",
        default="2000",
        help="Split whose triple counts populate tab:relation_selection.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the audit and relation-selection collation."""
    args = parse_args()
    trackb_root: Path = args.trackb_root
    kge_root: Path = args.kge_root
    tables_dir: Path = args.tables_dir
    tables_dir.mkdir(parents=True, exist_ok=True)

    audits: dict[str, dict[str, AuditAccumulator]] = {}
    for split in SPLITS:
        jsonl = (
            trackb_root
            / f"llm_trackb_ikraph_{split}_gemini_3_1_pro_listwise"
            / "llm_trackb_candidates.jsonl"
        )
        if not jsonl.is_file():
            print(f"[skip] no candidate JSONL for split {split}: {jsonl}")
            continue
        positives = load_positive_set(
            kge_root / f"ikraph_{split}_kge_rerank" / "pykeen_dataset.pkl"
        )
        records = load_records(jsonl)
        audits[split] = audit_records(records, positives)
        kp_note = "with positives" if positives is not None else "no positive set"
        print(f"[ok] {split}: {len(records)} records ({kp_note})")

    write_audit_table(audits, tables_dir / "tab_candidate_audit_rows.tex")
    write_audit_csv(audits, trackb_root / "candidate_audit_metrics.csv")

    rel_pkl = (
        kge_root / f"ikraph_{args.relation_split}_kge_rerank" / "pykeen_dataset.pkl"
    )
    if rel_pkl.is_file():
        stats = relation_selection(rel_pkl)
        write_relation_table(
            stats, args.relation_split, tables_dir / "tab_relation_selection_rows.tex"
        )
        print(f"[ok] relation selection from split {args.relation_split}")
    else:
        print(f"[skip] no PyKEEN dataset for relation split {args.relation_split}")

    print(f"[done] wrote tables to {tables_dir}")


if __name__ == "__main__":
    main()
