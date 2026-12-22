"""Role-specific, lossless reification converting hyperrelational records into
standard graph edges."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from knowledge_graph.hyper.records import FieldRole, ObservationRecord


@dataclass(frozen=True, order=True)
class RoleBinding:
    """A named slot-value binding in a reified observation."""

    role: str
    value: Any


@dataclass(frozen=True)
class ReifiedFact:
    """A fact node plus explicitly named role edges."""

    fact_id: str
    bindings: tuple[RoleBinding, ...]
    source_record: Mapping[str, Any]

    def value_for(self, role: str) -> Any:
        matches = [binding.value for binding in self.bindings if binding.role == role]
        if len(matches) != 1:
            raise KeyError(
                f"Expected one value for role {role!r}; found {len(matches)}"
            )
        return matches[0]

    def as_edges(self) -> list[tuple[str, str, Any]]:
        return [
            (self.fact_id, binding.role, binding.value) for binding in self.bindings
        ]


def _values(value: Any) -> Iterable[Any]:
    if isinstance(value, (list, tuple, set, frozenset)):
        return value
    return (value,)


def _entity_token(name: str, entity_type: str | None) -> str:
    return f"{entity_type}::{name}" if entity_type else name


def reify_observation(
    observation: ObservationRecord, *, include_administrative: bool = False
) -> ReifiedFact:
    """Reify an observation without relying on qualifier insertion order."""
    bindings = [
        RoleBinding(
            "base:head", _entity_token(observation.head, observation.head_type)
        ),
        RoleBinding("base:relation", observation.relation),
        RoleBinding(
            "base:tail", _entity_token(observation.tail, observation.tail_type)
        ),
    ]
    for qualifier in observation.canonical_qualifiers():
        if qualifier.role is FieldRole.ADMINISTRATIVE and not include_administrative:
            continue
        for value in _values(qualifier.value):
            bindings.append(
                RoleBinding(f"{qualifier.role.value}:{qualifier.name}", value)
            )
    return ReifiedFact(
        observation.observation_id,
        tuple(sorted(bindings, key=lambda item: (item.role, str(item.value)))),
        observation.to_dict(),
    )


def recover_qualifier_values(fact: ReifiedFact) -> dict[str, list[Any]]:
    """Recover named qualifier values from a reified fact for audit tests."""
    recovered: dict[str, list[Any]] = {}
    for binding in fact.bindings:
        if binding.role.startswith("base:"):
            continue
        recovered.setdefault(binding.role, []).append(binding.value)
    return recovered


def recover_observation(fact: ReifiedFact) -> ObservationRecord:
    """Recover the exact source record from the audit sidecar."""
    return ObservationRecord.from_dict(fact.source_record)
