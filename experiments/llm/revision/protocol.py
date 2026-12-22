"""Deterministic contracts for controlled Track B reranking experiments."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import random
import shutil
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import StrEnum
from importlib import metadata
from statistics import fmean
from typing import TYPE_CHECKING, cast

import yaml

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from pathlib import Path

type JsonValue = (
    None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]
)
type JsonObject = dict[str, JsonValue]

EMPTY_CONTEXT_SENTINEL = "(no training context)"
PROMPT_VERSION = "trackb-revision-v1"
MIN_CANDIDATES = 2
NODE_ID_PARTS = 2
MIN_BREAKPOINT_QUERIES = 4
PAIR_FIELDS = (
    "qid",
    "candidate_set_hash",
    "context_hash",
    "split",
    "relation",
    "regime",
    "candidate_seed",
    "name_mode",
    "context_mode",
    "evidence_scope",
    "relation_graph_scope",
    "missing_context_policy",
    "metric",
)
CANDIDATE_PAIR_FIELDS = (
    "qid",
    "candidate_set_hash",
    "split",
    "relation",
    "regime",
    "candidate_seed",
    "metric",
)


class NameMode(StrEnum):
    """Supported entity-string interventions."""

    CANONICAL = "canonical"
    PLACEHOLDER = "placeholder"
    MATCHED_PSEUDONYM = "matched_pseudonym"
    PERMUTED_NAME = "permuted_name"


class EvidenceScope(StrEnum):
    """Inference-time local evidence supplied per scoring decision."""

    UNION = "union"
    CANDIDATE_SPECIFIC = "candidate_specific"


class RelationGraphScope(StrEnum):
    """Relation graph available to the graph model."""

    LOCAL = "local"
    FULL = "full"


class QuerySelection(StrEnum):
    """Query population used by an estimand."""

    ALL_QUERIES = "all_queries"
    CONTEXT_FEASIBLE = "context_feasible"


class ContextMode(StrEnum):
    """Prompt context condition."""

    NOCTX = "noctx"
    ONE_HOP = "one_hop"


class PairingError(ValueError):
    """Raised when family records do not implement one paired estimand."""


@dataclass(frozen=True, order=True)
class Entity:
    """Typed entity identifier."""

    name: str
    type: str

    @property
    def key(self) -> str:
        """Return a stable typed key."""
        return f"{self.type}\x1f{self.name}"


@dataclass(frozen=True)
class ExperimentConfig:
    """Validated configuration for one controlled Track B estimand."""

    split: str
    relation: str
    candidate_regime: str
    num_candidates: int
    candidate_seed: int
    name_mode: NameMode
    context_mode: ContextMode
    evidence_scope: EvidenceScope
    relation_graph_scope: RelationGraphScope
    head_context_budget: int
    candidate_context_budget: int
    query_selection: QuerySelection
    llm_shuffle_count: int
    context_seed: int
    name_seed: int
    bootstrap_seed: int
    bootstrap_replicates: int
    equivalence_margin_mrr: float
    known_positive_snapshot: str
    prompt_version: str
    llm_model_id: str
    graph_model_id: str
    api_access_date: str | None
    temperature: float
    max_retries: int
    parsing_policy: str
    graph_model_seed: int
    track: str = "B_fixed_candidate_reranking"

    @classmethod
    def from_yaml(cls, path: Path) -> ExperimentConfig:
        """Load and validate a YAML experiment configuration."""
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            message = "Experiment config must be a YAML mapping."
            raise TypeError(message)
        return cls.from_mapping(cast("Mapping[str, object]", raw))

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> ExperimentConfig:
        """Build a validated configuration from primitive values."""
        config = cls(
            split=str(raw["split"]),
            relation=str(raw["relation"]),
            candidate_regime=str(raw["candidate_regime"]).lower(),
            num_candidates=int(cast("int", raw["num_candidates"])),
            candidate_seed=int(cast("int", raw["candidate_seed"])),
            name_mode=NameMode(str(raw["name_mode"])),
            context_mode=ContextMode(str(raw["context_mode"])),
            evidence_scope=EvidenceScope(str(raw["evidence_scope"])),
            relation_graph_scope=RelationGraphScope(str(raw["relation_graph_scope"])),
            head_context_budget=int(cast("int", raw["head_context_budget"])),
            candidate_context_budget=int(cast("int", raw["candidate_context_budget"])),
            query_selection=QuerySelection(str(raw["query_selection"])),
            llm_shuffle_count=int(cast("int", raw["llm_shuffle_count"])),
            context_seed=int(cast("int", raw["context_seed"])),
            name_seed=int(cast("int", raw["name_seed"])),
            bootstrap_seed=int(cast("int", raw["bootstrap_seed"])),
            bootstrap_replicates=int(cast("int", raw["bootstrap_replicates"])),
            equivalence_margin_mrr=float(cast("float", raw["equivalence_margin_mrr"])),
            known_positive_snapshot=str(raw["known_positive_snapshot"]),
            prompt_version=str(raw.get("prompt_version", PROMPT_VERSION)),
            llm_model_id=str(raw["llm_model_id"]),
            graph_model_id=str(raw["graph_model_id"]),
            api_access_date=(
                str(raw["api_access_date"])
                if raw.get("api_access_date") is not None
                else None
            ),
            temperature=float(cast("float", raw["temperature"])),
            max_retries=int(cast("int", raw["max_retries"])),
            parsing_policy=str(raw["parsing_policy"]),
            graph_model_seed=int(cast("int", raw["graph_model_seed"])),
            track=str(raw.get("track", "B_fixed_candidate_reranking")),
        )
        config.validate()
        return config

    def validate(self) -> None:
        """Reject configurations that do not define a valid estimand."""
        if self.num_candidates < MIN_CANDIDATES:
            message = f"num_candidates must be at least {MIN_CANDIDATES}."
            raise ValueError(message)
        if min(self.head_context_budget, self.candidate_context_budget) < 0:
            message = "Context budgets must be non-negative."
            raise ValueError(message)
        if self.llm_shuffle_count < 1 or self.bootstrap_replicates < 1:
            message = "Shuffle and bootstrap counts must be positive."
            raise ValueError(message)
        if not 0 < self.equivalence_margin_mrr < 1:
            message = "equivalence_margin_mrr must lie in (0, 1)."
            raise ValueError(message)
        if self.track != "B_fixed_candidate_reranking":
            message = "Revision protocol cannot merge Track A and Track B."
            raise ValueError(message)

    def to_dict(self) -> JsonObject:
        """Return JSON-serializable configuration values."""
        return cast("JsonObject", json.loads(json.dumps(asdict(self))))


def canonical_json(value: object) -> str:
    """Serialize a value into stable UTF-8 JSON text."""
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def stable_hash(value: object) -> str:
    """Return a SHA-256 hash of canonical JSON bytes."""
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def file_hash(path: Path) -> str:
    """Return the SHA-256 hash of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def entity_from_mapping(value: Mapping[str, object]) -> Entity:
    """Parse an entity from current or legacy candidate JSON."""
    node_id = value.get("node_id")
    if isinstance(node_id, list) and len(node_id) == NODE_ID_PARTS:
        return Entity(str(node_id[0]), str(node_id[1]))
    return Entity(str(value["name"]), str(value["type"]))


def edge_signature(edge: Mapping[str, object]) -> tuple[str, str, str]:
    """Return a canonical typed edge signature."""
    source = entity_from_mapping(cast("Mapping[str, object]", edge["source"]))
    target = entity_from_mapping(cast("Mapping[str, object]", edge["target"]))
    return source.key, str(edge["relation"]), target.key


def _ordered_edges(
    edges: Iterable[Mapping[str, object]], *, seed: int, qid: str, budget: int
) -> list[tuple[str, str, str]]:
    """Deduplicate and deterministically randomize context edges."""
    unique = set(map(edge_signature, edges))
    return sorted(unique, key=lambda edge: stable_hash([seed, qid, edge]))[:budget]


def _words(text: str) -> list[str]:
    return text.split() or [text]


def _matched_pseudonym(entity: Entity, seed: int) -> str:
    """Create a non-biomedical pseudonym matched on characters and words."""
    target_length = max(1, len(entity.name))
    word_count = len(_words(entity.name))
    digest = hashlib.sha256(f"{seed}|{entity.key}".encode()).hexdigest()
    letters = "".join(chr(97 + int(char, 16) % 26) for char in digest)
    available = max(word_count, target_length - (word_count - 1))
    repeated = (letters * math.ceil(available / len(letters)))[:available]
    if word_count == 1:
        return repeated[:target_length]
    slots = [1] * word_count
    for index in range(available - word_count):
        slots[index % word_count] += 1
    parts: list[str] = []
    offset = 0
    for width in slots:
        parts.append(repeated[offset : offset + width])
        offset += width
    return " ".join(parts)[:target_length]


def build_name_map(
    entities: Iterable[Entity], mode: NameMode, *, seed: int
) -> dict[str, str]:
    """Build an injective, type-preserving, order-independent name mapping."""
    ordered = sorted(set(entities))
    if mode is NameMode.CANONICAL:
        return {entity.key: entity.name for entity in ordered}
    if mode is NameMode.PLACEHOLDER:
        return {
            entity.key: f"{entity.type.upper()}_{stable_hash([seed, entity.key])[:12]}"
            for entity in ordered
        }
    if mode is NameMode.MATCHED_PSEUDONYM:
        mapping: dict[str, str] = {}
        used: set[str] = set()
        for entity in ordered:
            attempt = 0
            pseudonym = _matched_pseudonym(entity, seed)
            while pseudonym in used:
                attempt += 1
                pseudonym = _matched_pseudonym(entity, seed + attempt)
            mapping[entity.key] = pseudonym
            used.add(pseudonym)
        return mapping

    by_type: dict[str, list[Entity]] = defaultdict(list)
    for entity in ordered:
        by_type[entity.type].append(entity)
    mapping: dict[str, str] = {}
    for entity_type, members in sorted(by_type.items()):
        if len(members) < MIN_CANDIDATES:
            message = f"Cannot permute singleton entity type {entity_type!r}."
            raise ValueError(message)
        members.sort(
            key=lambda entity: (len(_words(entity.name)), len(entity.name), entity.name)
        )
        shift = 1 + int(stable_hash([seed, entity_type])[:8], 16) % (len(members) - 1)
        for index, entity in enumerate(members):
            mapping[entity.key] = members[(index + shift) % len(members)].name
    return mapping


def validate_name_map(
    entities: Iterable[Entity], mapping: Mapping[str, str], mode: NameMode
) -> None:
    """Validate map coverage, injectivity, and intervention semantics."""
    ordered = sorted(set(entities))
    if set(mapping) != {entity.key for entity in ordered}:
        message = "Name map does not cover exactly the artifact entities."
        raise ValueError(message)
    if len(set(mapping.values())) != len(mapping):
        message = "Name map must be injective."
        raise ValueError(message)
    if mode is NameMode.PERMUTED_NAME:
        for entity in ordered:
            if mapping[entity.key] == entity.name:
                message = "Permuted-name map contains a fixed point."
                raise ValueError(message)


def collect_entities(records: Iterable[Mapping[str, object]]) -> set[Entity]:
    """Collect all query, candidate, and context entities."""
    entities: set[Entity] = set()
    for record in records:
        entities.add(entity_from_mapping(cast("Mapping[str, object]", record["head"])))
        entities.add(
            entity_from_mapping(cast("Mapping[str, object]", record["gold_tail"]))
        )
        for candidate in cast("list[Mapping[str, object]]", record["candidates"]):
            entities.add(entity_from_mapping(candidate))
            for edge in cast(
                "list[Mapping[str, object]]", candidate.get("context_edges", [])
            ):
                entities.add(
                    entity_from_mapping(cast("Mapping[str, object]", edge["source"]))
                )
                entities.add(
                    entity_from_mapping(cast("Mapping[str, object]", edge["target"]))
                )
        for edge in cast(
            "list[Mapping[str, object]]", record.get("head_context_edges", [])
        ):
            entities.add(
                entity_from_mapping(cast("Mapping[str, object]", edge["source"]))
            )
            entities.add(
                entity_from_mapping(cast("Mapping[str, object]", edge["target"]))
            )
    return entities


def _render_entity(key: str, names: Mapping[str, str]) -> str:
    entity_type, _name = key.split("\x1f", maxsplit=1)
    return f"{names[key]} ({entity_type})"


def _render_edge(edge: tuple[str, str, str], names: Mapping[str, str]) -> str:
    return f"{_render_entity(edge[0], names)} -[{edge[1]}]-> {_render_entity(edge[2], names)}"


def _context_for_record(
    record: Mapping[str, object], config: ExperimentConfig
) -> tuple[list[tuple[str, str, str]], dict[str, list[tuple[str, str, str]]]]:
    qid = str(record["qid"])
    head_edges = _ordered_edges(
        cast("list[Mapping[str, object]]", record.get("head_context_edges", [])),
        seed=config.context_seed,
        qid=f"{qid}|head",
        budget=config.head_context_budget,
    )
    candidate_edges: dict[str, list[tuple[str, str, str]]] = {}
    for candidate in cast("list[Mapping[str, object]]", record["candidates"]):
        entity = entity_from_mapping(candidate)
        candidate_edges[entity.key] = _ordered_edges(
            cast("list[Mapping[str, object]]", candidate.get("context_edges", [])),
            seed=config.context_seed,
            qid=f"{qid}|{entity.key}",
            budget=config.candidate_context_budget,
        )
    return head_edges, candidate_edges


def _is_context_feasible(
    head_edges: Sequence[object], candidate_edges: Mapping[str, Sequence[object]]
) -> bool:
    return bool(head_edges) and all(candidate_edges.values())


def _first_present(
    record: Mapping[str, object], fields: Sequence[str]
) -> object | None:
    return next(
        (record[field] for field in fields if record.get(field) is not None), None
    )


def freeze_records(  # noqa: C901, PLR0912
    records: Sequence[Mapping[str, object]], config: ExperimentConfig
) -> tuple[list[JsonObject], JsonObject]:
    """Freeze candidate, context, name, and prompt bytes for one estimand."""
    entities = collect_entities(records)
    names = build_name_map(entities, config.name_mode, seed=config.name_seed)
    validate_name_map(entities, names, config.name_mode)
    frozen: list[JsonObject] = []
    exclusions: dict[str, int] = defaultdict(int)

    for record in records:
        candidates = [
            entity_from_mapping(candidate)
            for candidate in cast("list[Mapping[str, object]]", record["candidates"])
        ]
        if len(candidates) != config.num_candidates:
            exclusions["candidate_count_mismatch"] += 1
            continue
        qid = str(record["qid"])
        head = entity_from_mapping(cast("Mapping[str, object]", record["head"]))
        gold = entity_from_mapping(cast("Mapping[str, object]", record["gold_tail"]))
        if gold not in candidates:
            exclusions["gold_missing"] += 1
            continue
        head_edges, candidate_edges = _context_for_record(record, config)
        feasible = _is_context_feasible(head_edges, candidate_edges)
        if config.query_selection is QuerySelection.CONTEXT_FEASIBLE and not feasible:
            exclusions["context_infeasible"] += 1
            continue
        availability = _first_present(
            record,
            (
                "gold_degree_percentile_rank",
                "tail_degree_percentile_rank",
                "tail_score",
            ),
        )
        raw_degree = _first_present(
            record, ("tail_train_degree", "focus_train_degree", "tail_deg")
        )

        if config.context_mode is ContextMode.NOCTX:
            scoped_context: object = []
        elif config.evidence_scope is EvidenceScope.UNION:
            scoped_context = sorted(
                set(head_edges).union(
                    *(set(edges) for edges in candidate_edges.values())
                )
            )
        else:
            scoped_context = {
                candidate.key: sorted(
                    set(head_edges) | set(candidate_edges[candidate.key])
                )
                for candidate in candidates
            }

        common_lines = [
            f"QUERY: ({_render_entity(head.key, names)}, {config.relation}, ?)",
            f"TAIL TYPE: {gold.type}",
        ]
        prompts: list[str] = []
        if config.evidence_scope is EvidenceScope.UNION:
            lines = [*common_lines, "CANDIDATES:"]
            lines.extend(
                f"{index + 1}. {_render_entity(candidate.key, names)}"
                for index, candidate in enumerate(candidates)
            )
            if config.context_mode is ContextMode.ONE_HOP:
                lines.append("HEAD LOCAL EVIDENCE:")
                lines.extend(
                    [_render_edge(edge, names) for edge in head_edges]
                    or [EMPTY_CONTEXT_SENTINEL]
                )
                for index, candidate in enumerate(candidates):
                    lines.append(f"CANDIDATE {index + 1} LOCAL EVIDENCE:")
                    lines.extend(
                        [
                            _render_edge(edge, names)
                            for edge in candidate_edges[candidate.key]
                        ]
                        or [EMPTY_CONTEXT_SENTINEL]
                    )
            prompts.append("\n".join(lines))
        else:
            context_by_candidate = cast(
                "dict[str, list[tuple[str, str, str]]]", scoped_context
            )
            for candidate in candidates:
                lines = [
                    *common_lines,
                    f"CANDIDATE: {_render_entity(candidate.key, names)}",
                ]
                if config.context_mode is ContextMode.ONE_HOP:
                    lines.append("LOCAL EVIDENCE:")
                    lines.extend(
                        [
                            _render_edge(edge, names)
                            for edge in context_by_candidate[candidate.key]
                        ]
                        or [EMPTY_CONTEXT_SENTINEL]
                    )
                prompts.append("\n".join(lines))

        missing_policy = (
            "require_all_nonempty"
            if config.query_selection is QuerySelection.CONTEXT_FEASIBLE
            else f"explicit_sentinel:{EMPTY_CONTEXT_SENTINEL}"
        )
        frozen.append(
            {
                "record_type": "frozen_trackb_artifact",
                "qid": qid,
                "split": config.split,
                "relation": str(record.get("relation", config.relation)),
                "regime": str(
                    record.get(
                        "regime",
                        record.get("candidate_regime", config.candidate_regime),
                    )
                ).lower(),
                "candidate_seed": int(
                    record.get("candidate_seed", config.candidate_seed)
                ),
                "context_seed": config.context_seed,
                "name_seed": config.name_seed,
                "name_mode": config.name_mode.value,
                "context_mode": config.context_mode.value,
                "evidence_scope": config.evidence_scope.value,
                "relation_graph_scope": config.relation_graph_scope.value,
                "relation_graph_is_model_prior": config.relation_graph_scope
                is RelationGraphScope.FULL,
                "query_selection": config.query_selection.value,
                "missing_context_policy": missing_policy,
                "context_feasible": feasible,
                "head": head.key,
                "gold": gold.key,
                "gold_candidates": sorted(
                    {gold.key}
                    | {
                        entity_from_mapping(candidate).key
                        for candidate in cast(
                            "list[Mapping[str, object]]", record["candidates"]
                        )
                        if candidate.get("is_gold", False)
                    }
                ),
                "candidates": [candidate.key for candidate in candidates],
                "candidate_set_hash": stable_hash(
                    [candidate.key for candidate in candidates]
                ),
                "head_context_hash": stable_hash(head_edges),
                "candidate_context_hashes": {
                    key: stable_hash(edges)
                    for key, edges in sorted(candidate_edges.items())
                },
                "head_context_size": len(head_edges),
                "candidate_context_sizes": {
                    key: len(edges) for key, edges in sorted(candidate_edges.items())
                },
                "context_blocks": {
                    "head": head_edges,
                    "candidates": candidate_edges,
                },
                "context_hash": stable_hash(scoped_context),
                "name_map_hash": stable_hash(names),
                "prompt_version": config.prompt_version,
                "prompts": prompts,
                "prompt_hash": stable_hash(prompts),
                "prompt_bytes": sum(len(prompt.encode()) for prompt in prompts),
                "candidate_name_character_lengths": [
                    len(names[candidate.key]) for candidate in candidates
                ],
                "candidate_name_token_lengths": [
                    len(_words(names[candidate.key])) for candidate in candidates
                ],
                "availability_percentile": (
                    float(availability) if availability is not None else None
                ),
                "raw_degree": int(raw_degree) if raw_degree is not None else None,
                "known_positive_snapshot": config.known_positive_snapshot,
                "metric": f"MRR@{config.num_candidates}",
            }
        )
    return frozen, {
        "input_records": len(records),
        "retained_records": len(frozen),
        "excluded_records": len(records) - len(frozen),
        "exclusion_reasons": dict(sorted(exclusions.items())),
        "name_map_hash": stable_hash(names),
    }


def temporal_negative_pool(
    entities: Sequence[Entity],
    *,
    head: Entity,
    relation: str,
    edges: Iterable[tuple[Entity, str, Entity, str]],
    allowed_splits: frozenset[str],
) -> list[Entity]:
    """Build negatives using positives from declared non-future splits only."""
    positives = {
        tail
        for edge_head, edge_relation, tail, split in edges
        if edge_head == head and edge_relation == relation and split in allowed_splits
    }
    return sorted(entity for entity in entities if entity not in positives)


def assert_paired_records(
    left: Sequence[Mapping[str, object]],
    right: Sequence[Mapping[str, object]],
    *,
    pair_fields: Sequence[str] = PAIR_FIELDS,
) -> list[tuple[Mapping[str, object], Mapping[str, object]]]:
    """Return strictly paired records or fail on any identity mismatch."""
    left_groups: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    right_groups: dict[str, list[Mapping[str, object]]] = defaultdict(list)
    for record in left:
        left_groups[str(record["qid"])].append(record)
    for record in right:
        right_groups[str(record["qid"])].append(record)
    left_by_qid = {qid: records[0] for qid, records in left_groups.items()}
    right_by_qid = {qid: records[0] for qid, records in right_groups.items()}
    if set(left_by_qid) != set(right_by_qid):
        only_left = sorted(set(left_by_qid) - set(right_by_qid))
        only_right = sorted(set(right_by_qid) - set(left_by_qid))
        message = f"Query sets differ: only_left={only_left}, only_right={only_right}"
        raise PairingError(message)
    paired: list[tuple[Mapping[str, object], Mapping[str, object]]] = []
    for qid in sorted(left_by_qid):
        for family_records in (left_groups[qid], right_groups[qid]):
            for field in pair_fields:
                values = {
                    canonical_json(record.get(field)) for record in family_records
                }
                if len(values) != 1:
                    message = f"Within-family mismatch for {qid}: {field}"
                    raise PairingError(message)
        left_record = left_by_qid[qid]
        right_record = right_by_qid[qid]
        mismatches = [
            field
            for field in pair_fields
            if left_record.get(field) != right_record.get(field)
        ]
        if mismatches:
            message = f"Pairing mismatch for {qid}: {', '.join(mismatches)}"
            raise PairingError(message)
        paired.append((left_record, right_record))
    return paired


def paired_bootstrap_difference(
    left: Sequence[Mapping[str, object]],
    right: Sequence[Mapping[str, object]],
    *,
    value_field: str,
    seed: int,
    replicates: int,
    pair_fields: Sequence[str] = PAIR_FIELDS,
) -> JsonObject:
    """Estimate a query-clustered paired mean difference and percentile CI."""
    paired = assert_paired_records(left, right, pair_fields=pair_fields)
    left_values: dict[str, list[float]] = defaultdict(list)
    right_values: dict[str, list[float]] = defaultdict(list)
    for record in left:
        left_values[str(record["qid"])].append(float(record[value_field]))
    for record in right:
        right_values[str(record["qid"])].append(float(record[value_field]))
    left_query_means = [fmean(left_values[str(a["qid"])]) for a, _b in paired]
    right_query_means = [fmean(right_values[str(b["qid"])]) for _a, b in paired]
    differences = [
        left_value - right_value
        for left_value, right_value in zip(
            left_query_means, right_query_means, strict=True
        )
    ]
    rng = random.Random(seed)  # noqa: S311 - deterministic scientific bootstrap
    draws = [
        fmean(differences[rng.randrange(len(differences))] for _ in differences)
        for _ in range(replicates)
    ]
    draws.sort()
    low = draws[max(0, int(0.025 * replicates) - 1)]
    high = draws[min(replicates - 1, int(0.975 * replicates))]
    return {
        "n_queries": len(paired),
        "left_mean": fmean(left_query_means),
        "right_mean": fmean(right_query_means),
        "difference": fmean(differences),
        "ci_low": low,
        "ci_high": high,
        "bootstrap_unit": "query",
        "replicates": replicates,
        "pairing_fields": list(pair_fields),
    }


def equivalence_decision(interval: Mapping[str, object], margin: float) -> str:
    """Apply a pre-specified two-sided MRR equivalence margin."""
    low = float(interval["ci_low"])
    high = float(interval["ci_high"])
    return "equivalent" if low > -margin and high < margin else "not_established"


def benjamini_hochberg(p_values: Sequence[float]) -> list[float]:
    """Return Benjamini-Hochberg adjusted p-values."""
    count = len(p_values)
    order = sorted(range(count), key=p_values.__getitem__)
    adjusted = [1.0] * count
    running = 1.0
    for reverse_rank, index in enumerate(reversed(order), start=1):
        rank = count - reverse_rank + 1
        running = min(running, p_values[index] * count / rank)
        adjusted[index] = running
    return adjusted


def candidate_audit(records: Sequence[Mapping[str, object]]) -> JsonObject:
    """Audit candidate validity, context, name length, and frozen hashes."""
    rows: list[JsonObject] = []
    for record in records:
        candidates = cast("list[str]", record["candidates"])
        rows.append(
            {
                "qid": str(record["qid"]),
                "gold_present": str(record["gold"]) in candidates,
                "gold_count": len(
                    cast("list[str]", record.get("gold_candidates", [record["gold"]]))
                ),
                "duplicates": len(candidates) - len(set(candidates)),
                "candidate_count": len(candidates),
                "candidate_types": sorted(
                    {candidate.split("\x1f", maxsplit=1)[0] for candidate in candidates}
                ),
                "type_error": any(
                    candidate.split("\x1f", maxsplit=1)[0]
                    != str(record["gold"]).split("\x1f", maxsplit=1)[0]
                    for candidate in candidates
                ),
                "context_feasible": bool(record["context_feasible"]),
                "head_context_size": int(record["head_context_size"]),
                "candidate_context_sizes": cast(
                    "JsonValue", record["candidate_context_sizes"]
                ),
                "raw_degree": cast("JsonValue", record["raw_degree"]),
                "availability_percentile": cast(
                    "JsonValue", record["availability_percentile"]
                ),
                "candidate_set_hash": str(record["candidate_set_hash"]),
                "context_hash": str(record["context_hash"]),
                "prompt_hash": str(record["prompt_hash"]),
                "name_character_lengths": cast(
                    "JsonValue", record["candidate_name_character_lengths"]
                ),
                "name_token_lengths": cast(
                    "JsonValue", record["candidate_name_token_lengths"]
                ),
            }
        )
    return {"n_records": len(rows), "records": rows}


def expected_rank_metrics(
    scores: Mapping[str, float], gold: str, *, golds: set[str] | None = None
) -> JsonObject:
    """Average filtered rank metrics over uniform permutations within ties.

    Parameters
    ----------
    scores
        Finite candidate scores; larger is better.
    gold
        Primary gold candidate identifier.
    golds
        All gold identifiers to filter, including the primary gold.

    Returns
    -------
    dict
        Expected rank, reciprocal rank, hit probabilities and tie count.
    """
    gold_set = {gold} if golds is None else golds
    if gold not in gold_set or not gold_set.issubset(scores):
        message = "Gold identifiers must be present in scores and include the primary."
        raise ValueError(message)
    if any(not math.isfinite(value) for value in scores.values()):
        message = "Ranking scores must be finite."
        raise ValueError(message)
    retained = [
        score for key, score in scores.items() if key == gold or key not in gold_set
    ]
    ahead = sum(score > scores[gold] for score in retained)
    tied = sum(score == scores[gold] for score in retained)
    ranks = range(ahead + 1, ahead + tied + 1)
    return {
        "rank": fmean(ranks),
        "reciprocal_rank": fmean(1.0 / rank for rank in ranks),
        "hits_at_1": fmean(rank <= 1 for rank in ranks),
        "hits_at_3": fmean(rank <= 3 for rank in ranks),
        "hits_at_10": fmean(rank <= 10 for rank in ranks),
        "tie_count": tied,
    }


def heuristic_rankings(
    record: Mapping[str, object],
    *,
    seed: int,
    training_degrees: Mapping[str, int] | None = None,
    tie_policy: str = "expected",
) -> JsonObject:
    """Score frozen candidate blocks with explicit degree and tie definitions.

    Parameters
    ----------
    record
        Frozen artifact containing candidates, gold membership and edge blocks.
    seed
        Seed for the gold-blind random score.
    training_degrees
        Optional full training-graph degrees indexed by typed entity key.
        Missing candidates are errors, not inferred zeros.
    tie_policy
        ``expected`` averages metrics within ties. ``canonical`` reproduces the
        historical lexical tie order for sensitivity analysis only.

    Returns
    -------
    dict
        Filtered primary-gold metrics for each named heuristic. Context count
        is the stored edge-block length, not full graph degree.
    """
    if tie_policy not in {"expected", "canonical"}:
        message = f"Unknown tie policy: {tie_policy}"
        raise ValueError(message)
    candidates = cast("list[str]", record["candidates"])
    context_blocks = cast("Mapping[str, object]", record["context_blocks"])
    head_edges = cast("list[list[str] | tuple[str, str, str]]", context_blocks["head"])
    candidate_edges = cast(
        "Mapping[str, list[list[str] | tuple[str, str, str]]]",
        context_blocks["candidates"],
    )
    head = str(record["head"])

    def neighbors(
        edges: Sequence[list[str] | tuple[str, str, str]], node: str
    ) -> set[str]:
        found: set[str] = set()
        for source, _relation, target in edges:
            if source == node:
                found.add(target)
            if target == node:
                found.add(source)
        return found

    head_neighbors = neighbors(head_edges, head)
    score_sets: dict[str, dict[str, float]] = {
        "random": {
            candidate: float(
                int(stable_hash([seed, record["qid"], candidate])[:12], 16)
            )
            for candidate in candidates
        },
        "context_count": {
            candidate: float(len(candidate_edges.get(candidate, [])))
            for candidate in candidates
        },
        "head_neighbor": {
            candidate: float(candidate in head_neighbors) for candidate in candidates
        },
        "one_hop_overlap": {},
        "two_hop_shared_neighbor": {},
    }
    if training_degrees is not None:
        missing = set(candidates) - training_degrees.keys()
        if missing:
            message = f"Missing training degree for candidates: {sorted(missing)!r}"
            raise ValueError(message)
        if any(training_degrees[candidate] < 0 for candidate in candidates):
            message = "Training degrees must be non-negative."
            raise ValueError(message)
        score_sets["training_degree"] = {
            candidate: float(training_degrees[candidate]) for candidate in candidates
        }
    for candidate in candidates:
        candidate_neighbors = neighbors(candidate_edges.get(candidate, []), candidate)
        overlap = len(head_neighbors & candidate_neighbors)
        score_sets["one_hop_overlap"][candidate] = float(overlap)
        score_sets["two_hop_shared_neighbor"][candidate] = float(overlap > 0)

    gold = str(record["gold"])
    golds = set(cast("list[str]", record.get("gold_candidates", [gold])))
    metrics: dict[str, JsonValue] = {}
    for method, scores in score_sets.items():
        if tie_policy == "expected":
            metrics[method] = expected_rank_metrics(scores, gold, golds=golds)
            continue
        ranked = sorted(
            [
                candidate
                for candidate in candidates
                if candidate == gold or candidate not in golds
            ],
            key=lambda candidate, method_scores=scores: (
                -method_scores[candidate],
                candidate,
            ),
        )
        rank = ranked.index(gold) + 1
        metrics[method] = {
            "rank": rank,
            "reciprocal_rank": 1.0 / rank,
            "hits_at_1": float(rank <= 1),
            "hits_at_3": float(rank <= 3),
            "hits_at_10": float(rank <= 10),
        }
    return metrics


def exploratory_breakpoint(
    rows: Sequence[Mapping[str, object]],
    *,
    response_field: str,
    grid_percentiles: Sequence[float],
    seed: int,
    bootstrap_replicates: int,
) -> JsonObject:
    """Profile an exploratory segmented mean breakpoint with query bootstrap.

    Relation and target-type adjustment is performed by centering the
    response within each observed relation/type stratum before
    profiling.
    """
    if len(rows) < MIN_BREAKPOINT_QUERIES:
        return {"status": "insufficient_data", "n_queries": len(rows)}
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row in rows:
        grouped[(str(row["relation"]), str(row["target_type"]))].append(
            float(row[response_field])
        )
    grand_mean = fmean(float(row[response_field]) for row in rows)
    points = [
        (
            float(row["availability_percentile"]),
            float(row[response_field])
            - fmean(grouped[(str(row["relation"]), str(row["target_type"]))])
            + grand_mean,
        )
        for row in rows
    ]

    def fit(sample: Sequence[tuple[float, float]]) -> tuple[float, float]:
        ordered_x = sorted(x for x, _value in sample)
        candidates = [
            ordered_x[min(len(ordered_x) - 1, int(percentile * (len(ordered_x) - 1)))]
            for percentile in grid_percentiles
        ]
        best_threshold = candidates[0]
        best_loss = math.inf
        for threshold in candidates:
            low = [value for x, value in sample if x <= threshold]
            high = [value for x, value in sample if x > threshold]
            if not low or not high:
                continue
            low_mean = fmean(low)
            high_mean = fmean(high)
            loss = sum(
                (value - (low_mean if x <= threshold else high_mean)) ** 2
                for x, value in sample
            )
            if loss < best_loss:
                best_threshold, best_loss = threshold, loss
        return best_threshold, best_loss

    threshold, loss = fit(points)
    n_below_or_equal = sum(x <= threshold for x, _value in points)
    n_above = len(points) - n_below_or_equal
    rng = random.Random(seed)  # noqa: S311 - deterministic scientific bootstrap
    draws = []
    for _ in range(bootstrap_replicates):
        sample = [points[rng.randrange(len(points))] for _point in points]
        draws.append(fit(sample)[0])
    draws.sort()
    return {
        "status": "exploratory",
        "n_queries": len(rows),
        "n_below_or_equal": n_below_or_equal,
        "n_above": n_above,
        "breakpoint_availability_percentile": threshold,
        "ci_low": draws[max(0, int(0.025 * len(draws)) - 1)],
        "ci_high": draws[min(len(draws) - 1, int(0.975 * len(draws)))],
        "profile_loss": loss,
        "grid_percentiles": list(grid_percentiles),
        "bootstrap_unit": "query",
        "candidate_seed_stability": "not_estimable_single_candidate_seed",
        "multiplicity_status": "exploratory_not_confirmatory",
        "interpretation": "No evidence detected is not evidence of absence.",
    }


def selection_audit(
    all_records: Sequence[Mapping[str, object]],
    feasible_records: Sequence[Mapping[str, object]],
) -> JsonObject:
    """Compare degree and availability in retained versus dropped queries."""
    feasible_qids = {str(record["qid"]) for record in feasible_records}
    retained = [record for record in all_records if str(record["qid"]) in feasible_qids]
    dropped = [
        record for record in all_records if str(record["qid"]) not in feasible_qids
    ]

    def summarize(records: Sequence[Mapping[str, object]]) -> JsonObject:
        if not records:
            return {
                "n": 0,
                "n_with_degree": 0,
                "n_with_availability": 0,
                "mean_degree": None,
                "mean_availability": None,
            }
        degrees = [
            float(record["raw_degree"])
            for record in records
            if record.get("raw_degree") is not None
        ]
        availability = [
            float(record["availability_percentile"])
            for record in records
            if record.get("availability_percentile") is not None
        ]
        return {
            "n": len(records),
            "n_with_degree": len(degrees),
            "n_with_availability": len(availability),
            "mean_degree": fmean(degrees) if degrees else None,
            "mean_availability": fmean(availability) if availability else None,
        }

    return {"retained": summarize(retained), "dropped": summarize(dropped)}


def score_fixture_adapter(
    artifacts: Sequence[Mapping[str, object]], *, family: str
) -> list[JsonObject]:
    """Score fixture artifacts with deterministic model-shaped adapters.

    Scores are synthetic contract-test outputs, not scientific
    observations.
    """
    output: list[JsonObject] = []
    for artifact in artifacts:
        candidates = cast("list[str]", artifact["candidates"])
        gold = str(artifact["gold"])
        qid = artifact["qid"]
        name_mode = artifact["name_mode"]
        context_hash = artifact["context_hash"]
        ranked = sorted(
            candidates,
            key=lambda candidate: stable_hash(
                [
                    family,
                    qid,
                    name_mode,
                    context_hash,
                    candidate,
                ]
            ),
        )
        rank = ranked.index(gold) + 1
        record = {field: cast("JsonValue", artifact[field]) for field in PAIR_FIELDS}
        record.update(
            {
                "family": family,
                "fixture_output": True,
                "rank": rank,
                "reciprocal_rank": 1.0 / rank,
                "invalid_output": False,
                "retry_count": 0,
            }
        )
        output.append(record)
    return output


def _git_value(repo_root: Path, args: list[str]) -> str | None:
    git_executable = shutil.which("git")
    if git_executable is None:
        return None
    result = subprocess.run(  # noqa: S603
        [git_executable, "-C", str(repo_root), *args],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def build_manifest(
    *,
    config: ExperimentConfig,
    config_path: Path,
    dataset_path: Path | None,
    artifact_hash: str,
    repo_root: Path,
    fixture: bool,
) -> JsonObject:
    """Build a machine-readable provenance manifest."""
    commit = _git_value(repo_root, ["rev-parse", "HEAD"])
    diff = _git_value(repo_root, ["diff", "--binary", "HEAD"])
    package_names = ("numpy", "pandas", "pydantic", "PyYAML", "scipy", "torch")
    environment: dict[str, JsonValue] = {
        "python": sys.version,
        "platform": platform.platform(),
    }
    for package_name in package_names:
        try:
            environment[package_name] = metadata.version(package_name)
        except metadata.PackageNotFoundError:
            environment[package_name] = None
    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(tz=UTC).isoformat(),
        "repository_commit": commit,
        "working_tree_hash": stable_hash(diff) if diff is not None else None,
        "dataset_snapshot": str(dataset_path)
        if dataset_path
        else "deterministic_fixture",
        "dataset_sha256": file_hash(dataset_path) if dataset_path else artifact_hash,
        "config_path": str(config_path),
        "config_sha256": file_hash(config_path),
        "artifact_sha256": artifact_hash,
        "model_ids": {"llm": config.llm_model_id, "graph": config.graph_model_id},
        "api_access_date": config.api_access_date,
        "seeds": {
            "candidate": config.candidate_seed,
            "context": config.context_seed,
            "name": config.name_seed,
            "bootstrap": config.bootstrap_seed,
            "graph_model": config.graph_model_seed,
        },
        "prompt_version": config.prompt_version,
        "environment": environment,
        "fixture": fixture,
        "fixture_warning": "Synthetic validation output; not a scientific result."
        if fixture
        else None,
        "access_recorded_on": datetime.now(tz=UTC).date().isoformat(),
    }


def read_jsonl(path: Path) -> list[JsonObject]:
    """Read a JSONL file into object records."""
    records: list[JsonObject] = []
    with path.open(encoding="utf-8") as file_handle:
        for line_number, line in enumerate(file_handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                message = f"Expected object at {path}:{line_number}."
                raise TypeError(message)
            records.append(cast("JsonObject", value))
    return records


def write_json(path: Path, value: object) -> None:
    """Write canonical, indented JSON."""
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def write_jsonl(path: Path, records: Iterable[Mapping[str, object]]) -> None:
    """Write records as canonical JSON lines."""
    with path.open("w", encoding="utf-8") as file_handle:
        for record in records:
            file_handle.write(canonical_json(record) + "\n")
