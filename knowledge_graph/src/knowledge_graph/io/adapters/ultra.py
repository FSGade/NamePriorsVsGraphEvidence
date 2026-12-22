"""ULTRA conversion module."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, TypeVar, cast

import torch
from torch_geometric.data import Data, InMemoryDataset
from torch_scatter import scatter_add
from tqdm.autonotebook import tqdm

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from torch_geometric.transforms import BaseTransform

    from knowledge_graph.core.graph import KnowledgeGraph

T = TypeVar("T")
PREVIEW_LIMIT = 20


class ProgressBar(Protocol):
    """Progress bar protocol used by adapter helper methods."""

    def set_description(self, desc: str) -> None:
        """Update displayed progress description."""

    def update(self, n: int = 1) -> None:
        """Advance progress by `n` units."""

    def close(self) -> None:
        """Close and finalize progress display."""


def build_relation_graph(graph: Data) -> Data:
    """Build the relation graph expected by ULTRA.

    Expects `graph.edge_index` / `graph.edge_type` to already contain inverse edges.
    """
    edge_index, edge_type = graph.edge_index, graph.edge_type
    num_nodes, num_rels = graph.num_nodes, graph.num_relations
    device = edge_index.device

    eh = torch.vstack([edge_index[0], edge_type]).T.unique(dim=0)
    dh = scatter_add(torch.ones_like(eh[:, 1]), eh[:, 0])
    eh_t = torch.sparse_coo_tensor(
        torch.flip(eh, dims=[1]).T,
        torch.ones(eh.shape[0], device=device) / dh[eh[:, 0]],
        (num_rels, num_nodes),
    )
    eh = torch.sparse_coo_tensor(
        eh.T, torch.ones(eh.shape[0], device=device), (num_nodes, num_rels)
    )

    et = torch.vstack([edge_index[1], edge_type]).T.unique(dim=0)
    dt = scatter_add(torch.ones_like(et[:, 1]), et[:, 0])
    if (dt[et[:, 0]] == 0).any():
        msg = "Found zero degree while building relation graph"
        raise ValueError(msg)
    et_t = torch.sparse_coo_tensor(
        torch.flip(et, dims=[1]).T,
        torch.ones(et.shape[0], device=device) / dt[et[:, 0]],
        (num_rels, num_nodes),
    )
    et = torch.sparse_coo_tensor(
        et.T, torch.ones(et.shape[0], device=device), (num_nodes, num_rels)
    )

    warnings.filterwarnings("ignore", ".*Sparse CSR tensor support is in beta state.*")
    ahh = torch.sparse.mm(eh_t, eh).coalesce()
    att = torch.sparse.mm(et_t, et).coalesce()
    aht = torch.sparse.mm(eh_t, et).coalesce()
    ath = torch.sparse.mm(et_t, eh).coalesce()

    hh_edges = torch.cat(
        [
            ahh.indices().T,
            torch.zeros(ahh.indices().T.shape[0], 1, dtype=torch.long).fill_(0),
        ],
        dim=1,
    )
    tt_edges = torch.cat(
        [
            att.indices().T,
            torch.zeros(att.indices().T.shape[0], 1, dtype=torch.long).fill_(1),
        ],
        dim=1,
    )
    ht_edges = torch.cat(
        [
            aht.indices().T,
            torch.zeros(aht.indices().T.shape[0], 1, dtype=torch.long).fill_(2),
        ],
        dim=1,
    )
    th_edges = torch.cat(
        [
            ath.indices().T,
            torch.zeros(ath.indices().T.shape[0], 1, dtype=torch.long).fill_(3),
        ],
        dim=1,
    )

    rel_graph = Data(
        edge_index=torch.cat(
            [
                hh_edges[:, [0, 1]].T,
                tt_edges[:, [0, 1]].T,
                ht_edges[:, [0, 1]].T,
                th_edges[:, [0, 1]].T,
            ],
            dim=1,
        ),
        edge_type=torch.cat(
            [hh_edges[:, 2], tt_edges[:, 2], ht_edges[:, 2], th_edges[:, 2]],
            dim=0,
        ),
        num_nodes=num_rels,
        num_relations=4,
    )
    graph.relation_graph = rel_graph
    return graph


class CustomULTRADataset(InMemoryDataset):  # type: ignore[misc]
    """Custom dataset class for ULTRA compatibility.

    For transductive datasets, `entity_to_idx` / `idx_to_type` are populated.

    For GraIL-style inductive datasets, the entity space is split:
    - `base_entity_to_idx`
    - `ind_entity_to_idx`

    In that case, `entity_to_idx` / `idx_to_type` are also populated with the base-space
    mapping for backward compatibility.
    """

    TRAIN_INDEX: ClassVar[int] = 0
    VALID_INDEX: ClassVar[int] = 1
    TEST_INDEX: ClassVar[int] = 2

    def __init__(
        self,
        train_data: Data,
        valid_data: Data,
        test_data: Data,
        full_data: Data | None,
        relation_to_idx: dict[str, int],
        entity_to_idx: dict[str, int] | None = None,
        idx_to_type: dict[int, str] | None = None,
        base_entity_to_idx: dict[str, int] | None = None,
        ind_entity_to_idx: dict[str, int] | None = None,
        base_idx_to_type: dict[int, str] | None = None,
        ind_idx_to_type: dict[int, str] | None = None,
        extra_data: dict[str, Data] | None = None,
        root: str | None = None,
        transform: BaseTransform | None = None,
        pre_transform: BaseTransform | None = None,
    ) -> None:
        """Initialize ULTRA split dataset and auxiliary entity mappings."""
        super().__init__(root, transform, pre_transform)

        self.train_data = train_data
        self.valid_data = valid_data
        self.test_data = test_data

        self.entity_to_idx = entity_to_idx or {}
        self.idx_to_type = idx_to_type or {}

        self.base_entity_to_idx = base_entity_to_idx or self.entity_to_idx
        self.ind_entity_to_idx = ind_entity_to_idx or {}
        self.base_idx_to_type = base_idx_to_type or self.idx_to_type
        self.ind_idx_to_type = ind_idx_to_type or {}

        self.relation_to_idx = relation_to_idx
        self.extra_data = extra_data or {}
        self.is_inductive = len(self.ind_entity_to_idx) > 0

        self._data = full_data if full_data is not None else Data()
        self.data, self.slices = self.collate([train_data, valid_data, test_data])

    def __getitem__(self, idx: int | slice | torch.Tensor) -> Data:
        """Return one of train/valid/test `Data` splits by index."""
        if isinstance(idx, int):
            if idx == self.TRAIN_INDEX:
                return self.train_data
            if idx == self.VALID_INDEX:
                return self.valid_data
            if idx == self.TEST_INDEX:
                return self.test_data
            msg = f"Index {idx} out of range"
            raise IndexError(msg)
        return cast("Data", super().__getitem__(idx))

    def __len__(self) -> int:
        """Return number of primary split datasets."""
        return 3


class ULTRAAdapter:
    """Adapter for converting `KnowledgeGraph` to ULTRA-compatible datasets."""

    SIMPLE_SPLITS: ClassVar[set[str]] = {"train", "valid", "test", "excluded"}
    COMPOUND_SPLITS: ClassVar[set[str]] = {
        "base_train",
        "base_valid",
        "base_test",
        "ind_train",
        "ind_valid",
        "ind_test",
        "excluded",
    }

    @staticmethod
    def _progress_wrapper(
        iterable: Iterable[T],
        *,
        show_progress: bool,
        desc: str,
        total: int | None = None,
    ) -> Iterable[T]:
        if show_progress:
            if total is not None:
                return cast("Iterable[T]", tqdm(iterable, desc=desc, total=total))
            return cast("Iterable[T]", tqdm(iterable, desc=desc))
        return iterable

    @staticmethod
    def _create_progress_bar(
        *, show_progress: bool, total: int, desc: str
    ) -> ProgressBar | None:
        if show_progress:
            return cast("ProgressBar", tqdm(total=total, desc=desc))
        return None

    @staticmethod
    def _update_progress(pbar: ProgressBar | None, desc: str | None = None) -> None:
        if pbar is not None:
            if desc:
                pbar.set_description(desc)
            pbar.update(1)

    @staticmethod
    def _close_progress(pbar: ProgressBar | None) -> None:
        if pbar is not None:
            pbar.close()

    @staticmethod
    def _normalize_split_label(raw: object) -> str | None:
        if raw is None:
            return None
        label = str(raw).lower()
        if label == "val":
            return "valid"
        if label == "base_val":
            return "base_valid"
        if label == "ind_val":
            return "ind_valid"
        return label

    @staticmethod
    def _get_relation_name(data: dict[str, object], relation_attr: str = "type") -> str:
        if relation_attr in data:
            return str(data[relation_attr])
        if "type" in data:
            return str(data["type"])
        if "rel" in data:
            return str(data["rel"])
        msg = (
            f"Could not find relation attribute '{relation_attr}' "
            "or fallback keys 'type'/'rel'."
        )
        raise KeyError(msg)

    @staticmethod
    def _encode_triplets(
        triplets: list[tuple[str, str, str]],
        entity_to_idx: dict[str, int],
        relation_to_idx: dict[str, int],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not triplets:
            return (
                torch.empty((2, 0), dtype=torch.long),
                torch.empty((0,), dtype=torch.long),
            )

        edge_index = torch.tensor(
            [[entity_to_idx[h], entity_to_idx[t]] for h, r, t in triplets],
            dtype=torch.long,
        ).t()
        edge_type = torch.tensor(
            [relation_to_idx[r] for h, r, t in triplets],
            dtype=torch.long,
        )
        return edge_index, edge_type

    @staticmethod
    def _concat_edge_parts(
        edge_indices: list[torch.Tensor],
        edge_types: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        valid_idx = [x for x in edge_indices if x.numel() > 0]
        valid_type = [x for x in edge_types if x.numel() > 0]

        if not valid_idx:
            return (
                torch.empty((2, 0), dtype=torch.long),
                torch.empty((0,), dtype=torch.long),
            )

        return torch.cat(valid_idx, dim=1), torch.cat(valid_type, dim=0)

    @staticmethod
    def _make_fact_graph(
        idx_tensor: torch.Tensor,
        type_tensor: torch.Tensor,
        num_relations: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if idx_tensor.numel() == 0:
            return (
                torch.empty((2, 0), dtype=torch.long),
                torch.empty((0,), dtype=torch.long),
            )
        bi_idx = torch.cat([idx_tensor, idx_tensor.flip(0)], dim=1)
        bi_type = torch.cat([type_tensor, type_tensor + num_relations])
        return bi_idx, bi_type

    @staticmethod
    def _to_dataset_from_compound_split(  # noqa: C901, PLR0912, PLR0915
        kg: KnowledgeGraph,
        root_dir: str | None = None,
        *,
        show_progress: bool = True,
        subgraph_of: KnowledgeGraph | None = None,
        split_attr: str = "split",
        relation_attr: str = "type",
        default_split_if_missing: str | None = "excluded",
        merge_inductive_valid_test: bool = True,
    ) -> CustomULTRADataset:
        """Convert a KG with GraIL-style compound inductive labels.

        Expected labels:
        - `base_train`, `base_valid`, `base_test`
        - `ind_train`, `ind_valid`, `ind_test`
        - `excluded`

        Produced dataset semantics match `GrailInductiveDataset`:
        - `train_data`: fact graph = `base_train`, targets = `base_train`
        - `valid_data`: fact graph = `base_train`, targets = `base_valid`
        - `test_data`:  fact graph = `ind_train`, targets =
            - `ind_valid + ind_test` if `merge_inductive_valid_test=True`
            - `ind_test` otherwise
        """
        if show_progress:
            print("Processing compound inductive split...")

        schema_kg = kg if subgraph_of is None else subgraph_of

        node_type_by_name: dict[str, str | None] = {}
        for node in schema_kg.nodes():
            node_type_by_name[node.name] = getattr(node, "type", None)
        for node in kg.nodes():
            node_type_by_name.setdefault(node.name, getattr(node, "type", None))

        buckets: dict[str, list[tuple[str, str, str]]] = {
            "base_train": [],
            "base_valid": [],
            "base_test": [],
            "ind_train": [],
            "ind_valid": [],
            "ind_test": [],
        }

        base_nodes = set()
        ind_nodes = set()
        base_relations = set()
        ind_relations = set()

        num_edges = len(kg.edges())
        pbar = ULTRAAdapter._create_progress_bar(
            show_progress=show_progress,
            total=num_edges,
            desc="Reading compound split edges",
        )

        for h, t, data in kg.edges(data=True):
            raw = data.get(split_attr, None)
            if raw is None:
                if default_split_if_missing is None:
                    msg = (
                        f"Edge ({h.name}, {t.name}) is missing split attribute "
                        f"'{split_attr}'"
                    )
                    raise ValueError(msg)
                label = default_split_if_missing
            else:
                normalized = ULTRAAdapter._normalize_split_label(raw)
                if normalized is None:
                    label = (
                        default_split_if_missing
                        if default_split_if_missing is not None
                        else "excluded"
                    )
                else:
                    label = normalized

            if label is None:
                msg = f"Edge ({h.name}, {t.name}) could not be assigned a split label"
                raise ValueError(msg)

            if label not in ULTRAAdapter.COMPOUND_SPLITS:
                if default_split_if_missing is None:
                    msg = f"Edge ({h.name}, {t.name}) has invalid split label '{raw}'"
                    raise ValueError(msg)
                label = (
                    default_split_if_missing
                    if default_split_if_missing is not None
                    else "excluded"
                )

            if label == "excluded":
                ULTRAAdapter._update_progress(pbar)
                continue

            r = ULTRAAdapter._get_relation_name(data, relation_attr)
            buckets[label].append((h.name, r, t.name))

            if label.startswith("base_"):
                base_nodes.add(h.name)
                base_nodes.add(t.name)
                base_relations.add(r)
            elif label.startswith("ind_"):
                ind_nodes.add(h.name)
                ind_nodes.add(t.name)
                ind_relations.add(r)

            ULTRAAdapter._update_progress(pbar)

        ULTRAAdapter._close_progress(pbar)

        overlap = base_nodes & ind_nodes
        if overlap:
            preview = sorted(overlap)[:PREVIEW_LIMIT]
            suffix = " ..." if len(overlap) > PREVIEW_LIMIT else ""
            msg = (
                "Base and inductive entity sets must be disjoint, but overlap was found: "
                f"{preview}{suffix}"
            )
            raise ValueError(msg)

        missing_ind_relations = ind_relations - base_relations
        if missing_ind_relations:
            msg = (
                "Inductive relations must be a subset of base relations. "
                f"Missing base relations for: {sorted(missing_ind_relations)}"
            )
            raise ValueError(msg)

        schema_relations = sorted(schema_kg.schema.get_edge_types())
        ordered_relations = [r for r in schema_relations if r in base_relations]
        missing_base_relations = sorted(base_relations - set(ordered_relations))
        ordered_relations.extend(missing_base_relations)

        relation_to_idx = {r: i for i, r in enumerate(ordered_relations)}
        num_relations = len(relation_to_idx)

        base_entities = sorted(base_nodes)
        ind_entities = sorted(ind_nodes)

        base_entity_to_idx = {e: i for i, e in enumerate(base_entities)}
        ind_entity_to_idx = {e: i for i, e in enumerate(ind_entities)}

        base_idx_to_type = {
            idx: node_type_by_name.get(name, "Entity") or "Entity"
            for name, idx in base_entity_to_idx.items()
        }
        ind_idx_to_type = {
            idx: node_type_by_name.get(name, "Entity") or "Entity"
            for name, idx in ind_entity_to_idx.items()
        }

        if show_progress:
            print("Encoding split triplets...")

        base_train_index, base_train_type = ULTRAAdapter._encode_triplets(
            buckets["base_train"], base_entity_to_idx, relation_to_idx
        )
        base_valid_index, base_valid_type = ULTRAAdapter._encode_triplets(
            buckets["base_valid"], base_entity_to_idx, relation_to_idx
        )
        base_test_index, base_test_type = ULTRAAdapter._encode_triplets(
            buckets["base_test"], base_entity_to_idx, relation_to_idx
        )

        ind_train_index, ind_train_type = ULTRAAdapter._encode_triplets(
            buckets["ind_train"], ind_entity_to_idx, relation_to_idx
        )
        ind_valid_index, ind_valid_type = ULTRAAdapter._encode_triplets(
            buckets["ind_valid"], ind_entity_to_idx, relation_to_idx
        )
        ind_test_index, ind_test_type = ULTRAAdapter._encode_triplets(
            buckets["ind_test"], ind_entity_to_idx, relation_to_idx
        )

        base_fact_index, base_fact_type = ULTRAAdapter._make_fact_graph(
            base_train_index, base_train_type, num_relations
        )
        ind_fact_index, ind_fact_type = ULTRAAdapter._make_fact_graph(
            ind_train_index, ind_train_type, num_relations
        )

        if merge_inductive_valid_test:
            test_target_edge_index, test_target_edge_type = (
                ULTRAAdapter._concat_edge_parts(
                    [ind_valid_index, ind_test_index],
                    [ind_valid_type, ind_test_type],
                )
            )
        else:
            test_target_edge_index, test_target_edge_type = (
                ind_test_index,
                ind_test_type,
            )

        train_data = Data(
            edge_index=base_fact_index,
            edge_type=base_fact_type,
            target_edge_index=base_train_index,
            target_edge_type=base_train_type,
            num_nodes=len(base_entity_to_idx),
            num_relations=num_relations * 2,
        )

        valid_data = Data(
            edge_index=base_fact_index,
            edge_type=base_fact_type,
            target_edge_index=base_valid_index,
            target_edge_type=base_valid_type,
            num_nodes=len(base_entity_to_idx),
            num_relations=num_relations * 2,
        )

        test_data = Data(
            edge_index=ind_fact_index,
            edge_type=ind_fact_type,
            target_edge_index=test_target_edge_index,
            target_edge_type=test_target_edge_type,
            num_nodes=len(ind_entity_to_idx),
            num_relations=num_relations * 2,
        )

        base_all_index, base_all_type = ULTRAAdapter._concat_edge_parts(
            [base_train_index, base_valid_index, base_test_index],
            [base_train_type, base_valid_type, base_test_type],
        )
        ind_all_index, ind_all_type = ULTRAAdapter._concat_edge_parts(
            [ind_train_index, ind_valid_index, ind_test_index],
            [ind_train_type, ind_valid_type, ind_test_type],
        )

        full_data = Data(
            num_relations=num_relations * 2,
            base_num_nodes=len(base_entity_to_idx),
            ind_num_nodes=len(ind_entity_to_idx),
            base_target_edge_index=base_all_index,
            base_target_edge_type=base_all_type,
            ind_target_edge_index=ind_all_index,
            ind_target_edge_type=ind_all_type,
        )

        if show_progress:
            print("Building relation graphs...")
        train_data = build_relation_graph(train_data)
        valid_data = build_relation_graph(valid_data)
        test_data = build_relation_graph(test_data)

        extra_data: dict[str, Data] = {}

        if base_test_index.size(1) > 0:
            warnings.warn(
                "`base_test` edges are ignored in dataset[0:3] to match "
                "`GrailInductiveDataset` semantics. They are stored in "
                "`dataset.extra_data['base_test']`.",
                stacklevel=2,
            )
            extra_base_test = Data(
                edge_index=base_fact_index,
                edge_type=base_fact_type,
                target_edge_index=base_test_index,
                target_edge_type=base_test_type,
                num_nodes=len(base_entity_to_idx),
                num_relations=num_relations * 2,
            )
            extra_data["base_test"] = build_relation_graph(extra_base_test)

        if not merge_inductive_valid_test and ind_valid_index.size(1) > 0:
            extra_ind_valid = Data(
                edge_index=ind_fact_index,
                edge_type=ind_fact_type,
                target_edge_index=ind_valid_index,
                target_edge_type=ind_valid_type,
                num_nodes=len(ind_entity_to_idx),
                num_relations=num_relations * 2,
            )
            extra_data["ind_valid"] = build_relation_graph(extra_ind_valid)

        return CustomULTRADataset(
            train_data=train_data,
            valid_data=valid_data,
            test_data=test_data,
            full_data=full_data,
            relation_to_idx=relation_to_idx,
            entity_to_idx=base_entity_to_idx,
            idx_to_type=base_idx_to_type,
            base_entity_to_idx=base_entity_to_idx,
            ind_entity_to_idx=ind_entity_to_idx,
            base_idx_to_type=base_idx_to_type,
            ind_idx_to_type=ind_idx_to_type,
            extra_data=extra_data,
            root=root_dir,
        )

    @staticmethod
    def to_dataset(  # noqa: C901, PLR0912, PLR0915
        kg: KnowledgeGraph,
        root_dir: str | None = None,
        *,
        show_progress: bool = True,
        subgraph_of: KnowledgeGraph | None = None,
        split_attr: str = "split",
        default_split_if_missing: str | None = "excluded",
        relation_attr: str = "type",
        merge_inductive_valid_test: bool = True,
        edge_feature_fn: Callable[[Mapping[str, Any]], float] | None = None,
        edge_features_fn: Callable[[Mapping[str, Any]], Sequence[float]] | None = None,
    ) -> CustomULTRADataset:
        """Convert `KnowledgeGraph` to ULTRA format.

        Supported split styles:

        1. Simple / transductive:
           `split ∈ {train, valid, test, excluded}`

        2. Compound / GraIL-style inductive:
           `split ∈ {base_train, base_valid, base_test, ind_train, ind_valid, ind_test, excluded}`
        """
        observed_labels = set()
        for _, _, data in kg.edges(data=True):
            raw = data.get(split_attr, None)
            label = (
                ULTRAAdapter._normalize_split_label(raw) if raw is not None else None
            )
            if label is not None:
                observed_labels.add(label)

        has_compound = bool(
            observed_labels
            & {
                "base_train",
                "base_valid",
                "base_test",
                "ind_train",
                "ind_valid",
                "ind_test",
            }
        )
        has_simple = bool(observed_labels & {"train", "valid", "test"})

        if has_compound and has_simple:
            msg = (
                "Detected a mixture of simple and compound split labels. "
                "Please use either only {train, valid, test, excluded} "
                "or only {base_train, base_valid, base_test, ind_train, ind_valid, ind_test, excluded}."
            )
            raise ValueError(msg)

        if has_compound:
            return ULTRAAdapter._to_dataset_from_compound_split(
                kg=kg,
                root_dir=root_dir,
                show_progress=show_progress,
                subgraph_of=subgraph_of,
                split_attr=split_attr,
                relation_attr=relation_attr,
                default_split_if_missing=default_split_if_missing,
                merge_inductive_valid_test=merge_inductive_valid_test,
            )

        # ---------- simple / transductive fallback ----------
        entity_to_idx: dict[str, int] = {}
        relation_to_idx: dict[str, int] = {}
        idx_to_type: dict[int, str] = {}

        if show_progress:
            print("Processing schema...")

        schema_kg = kg if subgraph_of is None else subgraph_of

        node_idx_counter = 0
        for node in schema_kg.nodes():
            if node.name not in entity_to_idx:
                entity_to_idx[node.name] = node_idx_counter
                idx_to_type[node_idx_counter] = node.type
                node_idx_counter += 1

        relation_to_idx = {
            r: i for i, r in enumerate(sorted(schema_kg.schema.get_edge_types()))
        }

        num_edges = len(kg.edges())
        try:
            schema_num_edges = sum(kg.schema.get_edge_type_usage().values())
            if schema_num_edges != num_edges:
                print(
                    f"[WARNING]: The number of edges in the graph ({num_edges}) "
                    f"is not the same as registered in the schema ({schema_num_edges})"
                )
        except (AttributeError, TypeError):
            print("[WARNING]: Unable to compare graph edge count against schema usage")

        if show_progress:
            print("Converting edges to tensor format...")

        pbar = ULTRAAdapter._create_progress_bar(
            show_progress=show_progress,
            total=num_edges,
            desc="Converting edge indices",
        )

        edge_list = []
        edge_type_list = []
        attr_scalar_list: list[float] = []
        attr_vector_list: list[Sequence[float]] = []
        attr_train_idx: list[int] = []
        attr_valid_idx: list[int] = []
        attr_test_idx: list[int] = []

        for idx_counter, (h, t, data) in enumerate(kg.edges(data=True)):
            try:
                h_idx = entity_to_idx[h.name]
                t_idx = entity_to_idx[t.name]
            except KeyError as e:
                msg = (
                    f"Entity '{e.args[0]}' not found in mapping. "
                    "Ensure 'subgraph_of' includes all entities you want to index, or omit 'subgraph_of'."
                )
                raise KeyError(msg) from e

            r_name = ULTRAAdapter._get_relation_name(data, relation_attr)
            r_idx = relation_to_idx[r_name]

            edge_list.append([h_idx, t_idx])
            edge_type_list.append(r_idx)
            if edge_feature_fn is not None:
                attr_scalar_list.append(float(edge_feature_fn(data)))
            if edge_features_fn is not None:
                attr_vector_list.append(edge_features_fn(data))

            raw = data.get(split_attr, None)
            if raw is None:
                if default_split_if_missing is None:
                    msg = (
                        f"Edge ({h.name}, {t.name}, type={r_name}) "
                        f"is missing split attribute '{split_attr}'"
                    )
                    raise ValueError(msg)
                split_label = default_split_if_missing
            else:
                normalized = ULTRAAdapter._normalize_split_label(raw)
                if normalized is None:
                    split_label = (
                        default_split_if_missing
                        if default_split_if_missing is not None
                        else "excluded"
                    )
                else:
                    split_label = normalized

            if split_label is None:
                msg = f"Edge ({h.name}, {t.name}, type={r_name}) could not be assigned a split label"
                raise ValueError(msg)

            if split_label not in ULTRAAdapter.SIMPLE_SPLITS:
                if default_split_if_missing is None:
                    msg = f"Edge ({h.name}, {t.name}, type={r_name}) has invalid split '{raw}'"
                    raise ValueError(msg)
                split_label = (
                    default_split_if_missing
                    if default_split_if_missing is not None
                    else "excluded"
                )

            if split_label == "train":
                attr_train_idx.append(idx_counter)
            elif split_label == "valid":
                attr_valid_idx.append(idx_counter)
            elif split_label == "test":
                attr_test_idx.append(idx_counter)

            ULTRAAdapter._update_progress(pbar)

        ULTRAAdapter._close_progress(pbar)

        edge_index = torch.tensor(edge_list, dtype=torch.long).t()
        edge_type = torch.tensor(edge_type_list, dtype=torch.long)

        if show_progress:
            print("Collecting train/valid/test targets from split attributes...")

        train_idx = torch.tensor(attr_train_idx, dtype=torch.long)
        valid_idx = torch.tensor(attr_valid_idx, dtype=torch.long)
        test_idx = torch.tensor(attr_test_idx, dtype=torch.long)

        train_edge_index = edge_index[:, train_idx]
        train_edge_type = edge_type[train_idx]
        valid_edge_index = edge_index[:, valid_idx]
        valid_edge_type = edge_type[valid_idx]
        test_edge_index = edge_index[:, test_idx]
        test_edge_type = edge_type[test_idx]

        if show_progress:
            print("Creating fact graphs for transductive split...")

        num_relations = len(relation_to_idx)

        train_fact_index, train_fact_type = ULTRAAdapter._make_fact_graph(
            train_edge_index, train_edge_type, num_relations
        )
        valid_fact_index, valid_fact_type = train_fact_index, train_fact_type
        test_fact_index, test_fact_type = train_fact_index, train_fact_type

        if show_progress:
            print("Creating data objects...")

        train_data = Data(
            edge_index=train_fact_index,
            edge_type=train_fact_type,
            target_edge_index=train_edge_index,
            target_edge_type=train_edge_type,
            num_nodes=len(entity_to_idx),
            num_relations=num_relations * 2,
        )

        valid_data = Data(
            edge_index=valid_fact_index,
            edge_type=valid_fact_type,
            target_edge_index=valid_edge_index,
            target_edge_type=valid_edge_type,
            num_nodes=len(entity_to_idx),
            num_relations=num_relations * 2,
        )

        test_data = Data(
            edge_index=test_fact_index,
            edge_type=test_fact_type,
            target_edge_index=test_edge_index,
            target_edge_type=test_edge_type,
            num_nodes=len(entity_to_idx),
            num_relations=num_relations * 2,
        )

        full_data = Data(
            target_edge_index=edge_index,
            target_edge_type=edge_type,
            num_nodes=len(entity_to_idx),
            num_relations=num_relations * 2,
        )

        if show_progress:
            print("Building relation graphs...")
        train_data = build_relation_graph(train_data)
        valid_data = build_relation_graph(valid_data)
        test_data = build_relation_graph(test_data)

        if edge_feature_fn is not None:
            # Per-fact-edge message-passing weight, aligned with `_make_fact_graph`
            # which appends inverse edges as cat([orig, orig.flip(0)]).
            edge_scalar = torch.tensor(attr_scalar_list, dtype=torch.float)
            train_scalar = edge_scalar[train_idx]
            fact_weight = torch.cat([train_scalar, train_scalar])
            train_data.edge_weight = fact_weight
            valid_data.edge_weight = fact_weight
            test_data.edge_weight = fact_weight

        if edge_features_fn is not None:
            # (num_fact_edges, feature_dim), inverse edges inheriting their
            # forward edge's features to match `_make_fact_graph`.
            edge_matrix = torch.tensor(attr_vector_list, dtype=torch.float)
            train_matrix = edge_matrix[train_idx]
            fact_features = torch.cat([train_matrix, train_matrix], dim=0)
            train_data.edge_features = fact_features
            valid_data.edge_features = fact_features
            test_data.edge_features = fact_features

        if show_progress:
            print("Creating final dataset...")

        dataset = CustomULTRADataset(
            train_data=train_data,
            valid_data=valid_data,
            test_data=test_data,
            full_data=full_data,
            entity_to_idx=entity_to_idx,
            idx_to_type=idx_to_type,
            relation_to_idx=relation_to_idx,
            root=root_dir,
        )

        if show_progress:
            print("Dataset creation completed!")

        return dataset
