"""PyKEEN adapter for KnowledgeGraph conversion.

Provides :class:`PyKEENDataset` — a dataset wrapper compatible with both the
PyKEEN training/evaluation API and the ULTRA-style rerank pipeline — and
:class:`PyKEENAdapter`, the converter from :class:`~knowledge_graph.core.graph.KnowledgeGraph`.

Entity names (without type suffix) are used as keys in ``entity_to_idx``, with
types stored separately in ``idx_to_type``.  This matches the convention used by
:class:`~knowledge_graph.io.adapters.ultra.ULTRAAdapter` and is required by the
rerank pipeline (``map_entity`` looks up names and checks types independently).

This module supersedes ``knowledge_graph.convert.pykeen``.
"""

from __future__ import annotations

import random as _random
from typing import TYPE_CHECKING, Any

import torch
from torch_geometric.data import Data

if TYPE_CHECKING:
    from knowledge_graph.core.graph import KnowledgeGraph


def _normalize_split_label(raw: object) -> str:
    """Map raw split labels to canonical ``train`` / ``validation`` /
    ``test``."""
    if raw is None:
        return "train"
    label = str(raw).strip().lower()
    if label == "train":
        return "train"
    if label in {"validation", "valid", "val"}:
        return "validation"
    if label in {"test", "testing"}:
        return "test"
    # Unrecognised labels default to train (same behaviour as convert.pykeen)
    return "train"


class PyKEENDataset:
    """Dataset wrapper compatible with both PyKEEN and the ULTRA rerank
    pipeline.

    Attributes
    ----------
    training : TriplesFactory
        PyKEEN ``TriplesFactory`` for the training split.
    validation : TriplesFactory
        PyKEEN ``TriplesFactory`` for the validation split.
    testing : TriplesFactory
        PyKEEN ``TriplesFactory`` for the test split.
    entity_to_idx : dict[str, int]
        Maps entity *name* (not ``name_type``) to integer index.
    idx_to_type : dict[int, str]
        Maps integer index to entity type string.
    relation_to_idx : dict[str, int]
        Maps relation name to integer index.
    train_data : Data
        PyG ``Data`` with ``target_edge_index`` and ``target_edge_type`` for
        training triples — the format expected by the rerank audit helpers.
    valid_data : Data
        Same for validation triples.
    test_data : Data
        Same for test triples.
    _data : Data
        Same for the deduplicated union of all triples (used for full-set leakage
        audit in the rerank pipeline).
    """

    def __init__(
        self,
        training: Any,  # noqa: ANN401
        validation: Any,  # noqa: ANN401
        testing: Any,  # noqa: ANN401
        entity_to_idx: dict[str, int],
        idx_to_type: dict[int, str],
        relation_to_idx: dict[str, int],
    ) -> None:
        """Build a PyKEENDataset from pre-built TriplesFactory objects and
        vocab dicts."""
        self.training = training
        self.validation = validation
        self.testing = testing

        self.entity_to_idx = entity_to_idx
        self.idx_to_type = idx_to_type
        self.relation_to_idx = relation_to_idx

        # ULTRA-compatible split views
        self.train_data = self._tf_to_pyg(training)
        self.valid_data = self._tf_to_pyg(validation)
        self.test_data = self._tf_to_pyg(testing)

        # Full dataset: deduplicated union of all splits
        all_triples = torch.cat(
            [
                training.mapped_triples,
                validation.mapped_triples,
                testing.mapped_triples,
            ],
            dim=0,
        )
        all_triples = torch.unique(all_triples, dim=0)
        self._data = self._tensor_to_pyg(all_triples)

    @staticmethod
    def _tf_to_pyg(tf: Any) -> Data:  # noqa: ANN401
        return PyKEENDataset._tensor_to_pyg(tf.mapped_triples)

    @staticmethod
    def _tensor_to_pyg(triples: torch.Tensor) -> Data:
        """Convert a ``(N, 3)`` ``[h, r, t]`` tensor to a PyG ``Data`` object.

        The result carries ``target_edge_index`` (shape ``(2, N)``) and
        ``target_edge_type`` (shape ``(N,)``), matching what
        ``triples_from_target()`` and ``build_train_adjacency()`` in the rerank
        pipeline expect.
        """
        if triples.shape[0] == 0:
            return Data(
                target_edge_index=torch.empty((2, 0), dtype=torch.long),
                target_edge_type=torch.empty((0,), dtype=torch.long),
            )
        h = triples[:, 0]
        r = triples[:, 1]
        t = triples[:, 2]
        return Data(
            target_edge_index=torch.stack([h, t], dim=0),
            target_edge_type=r,
        )


class PyKEENAdapter:
    """Converts a :class:`~knowledge_graph.core.graph.KnowledgeGraph` to a
    :class:`PyKEENDataset`."""

    @staticmethod
    def to_dataset(  # noqa: C901
        kg: KnowledgeGraph,
        validation_split: float = 0.1,
        test_split: float = 0.1,
        random_state: int | None = None,
    ) -> PyKEENDataset:
        """Convert a KnowledgeGraph to a :class:`PyKEENDataset`.

        If any edge carries a ``split`` attribute, per-edge labels are used.
        Recognised labels: ``train``, ``valid`` / ``val`` / ``validation``,
        ``test`` / ``testing``.  Unrecognised or missing labels default to
        ``train``.

        If no edge has a ``split`` attribute, falls back to ratio-based
        splitting using ``validation_split`` and ``test_split``.

        Parameters
        ----------
        kg : KnowledgeGraph
            The source knowledge graph.
        validation_split : float
            Fraction for validation (ratio-based mode only).
        test_split : float
            Fraction for testing (ratio-based mode only).
        random_state : int or None
            Seed for the ratio-based shuffle.

        Returns
        -------
        PyKEENDataset

        Raises
        ------
        ValueError
            If ``validation_split + test_split >= 1.0`` in ratio-based mode.
        """
        from pykeen.triples import TriplesFactory  # noqa: PLC0415

        # Build entity vocab: "name|type" → idx, idx → type
        # Using name|type keys ensures entities of the same name but different types
        # receive distinct embeddings in PyKEEN (which has no built-in type system).
        entity_to_idx: dict[str, int] = {}
        idx_to_type: dict[int, str] = {}
        for node in kg.nodes():
            key = f"{node.name}|{node.type}"
            if key not in entity_to_idx:
                idx = len(entity_to_idx)
                entity_to_idx[key] = idx
                idx_to_type[idx] = node.type

        # Build relation vocab
        relation_to_idx: dict[str, int] = {}
        for _, _, data in kg.edges(data=True):
            rel = str(data.get("type", ""))
            if rel not in relation_to_idx:
                relation_to_idx[rel] = len(relation_to_idx)

        # Partition triples into splits
        any_split_attr = any("split" in data for _, _, data in kg.edges(data=True))
        train_triples: list[list[int]] = []
        val_triples: list[list[int]] = []
        test_triples: list[list[int]] = []

        if any_split_attr:
            for u, v, data in kg.edges(data=True):
                h = entity_to_idx[f"{u.name}|{u.type}"]
                r = relation_to_idx[str(data.get("type", ""))]
                t = entity_to_idx[f"{v.name}|{v.type}"]
                label = _normalize_split_label(data.get("split"))
                if label == "train":
                    train_triples.append([h, r, t])
                elif label == "validation":
                    val_triples.append([h, r, t])
                else:
                    test_triples.append([h, r, t])
        else:
            if validation_split + test_split >= 1.0:
                msg = "Sum of validation and test splits must be less than 1.0"
                raise ValueError(msg)
            all_raw: list[list[int]] = []
            for u, v, data in kg.edges(data=True):
                h = entity_to_idx[f"{u.name}|{u.type}"]
                r = relation_to_idx[str(data.get("type", ""))]
                t = entity_to_idx[f"{v.name}|{v.type}"]
                all_raw.append([h, r, t])
            rng = _random.Random(random_state)  # noqa: S311
            rng.shuffle(all_raw)
            n = len(all_raw)
            n_test = max(1, int(n * test_split))
            n_val = max(1, int(n * validation_split))
            test_triples = all_raw[:n_test]
            val_triples = all_raw[n_test : n_test + n_val]
            train_triples = all_raw[n_test + n_val :]

        def _make_tf(triples_list: list[list[int]]) -> Any:  # noqa: ANN401
            tensor = (
                torch.tensor(triples_list, dtype=torch.long)
                if triples_list
                else torch.empty((0, 3), dtype=torch.long)
            )
            return TriplesFactory(
                mapped_triples=tensor,
                entity_to_id=entity_to_idx,
                relation_to_id=relation_to_idx,
            )

        training = _make_tf(train_triples)
        validation = _make_tf(val_triples)
        testing = _make_tf(test_triples)

        return PyKEENDataset(
            training=training,
            validation=validation,
            testing=testing,
            entity_to_idx=entity_to_idx,
            idx_to_type=idx_to_type,
            relation_to_idx=relation_to_idx,
        )
