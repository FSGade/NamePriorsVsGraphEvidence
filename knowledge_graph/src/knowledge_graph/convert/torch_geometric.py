"""Graph conversion utilities for transforming NetworkX graphs to PyTorch
Geometric formats.

This module provides functionality to convert NetworkX graph objects into PyTorch
Geometric's HeteroData format, maintaining node and edge attributes, types, and
structure. It supports heterogeneous graphs with different node and edge types.

Functions
---------
from_hetero_networkx(G, node_type_attribute, edge_type_attribute=None, ...)
    Convert a NetworkX graph to a PyTorch Geometric HeteroData object.

Private Functions
----------------
_get_edge_attributes(G, edge_indexes, edge_attrs=None)
    Collect attributes of graph edges in a dictionary.

_get_node_attributes(G, nodes, expected_node_attrs=None)
    Collect attributes of graph nodes in a dictionary.

Examples
--------
>>> import networkx as nx
>>> from graph_convert import from_hetero_networkx

# Create a heterogeneous NetworkX graph
>>> G = nx.Graph()
>>> G.add_node(1, type='user', feature=torch.tensor([1.0]))
>>> G.add_node(2, type='item', feature=torch.tensor([0.5]))
>>> G.add_edge(1, 2, type='rates', weight=5.0)

# Convert to PyG HeteroData
>>> data = from_hetero_networkx(G,
...                            node_type_attribute='type',
...                            edge_type_attribute='type')

Notes
-----
- Requires both PyTorch Geometric and NetworkX installations
- Node types are required and must be specified for all nodes
- Edge types are optional (defaults to "to" if not specified)
- Supports automatic feature collation through group_node_attrs and group_edge_attrs
- Handles both directed and undirected input graphs (converts to directed internally)

Dependencies
-----------
- torch
- torch_geometric
- networkx
- collections.defaultdict
- typing

See Also
--------
torch_geometric.data.HeteroData : https://pytorch-geometric.com/
networkx : https://pypi.org/project/networkx/

Author
------
Frederik S. Gade <fstga@dtu.dk>
Simon Popelier (from_hetero_networkx())

Version
-------
1.0.0
"""

from __future__ import annotations

import contextlib
import re
from collections import defaultdict
from copy import deepcopy
from typing import TYPE_CHECKING, Literal, cast

import networkx as nx
import torch
from torch_geometric.data import HeteroData

if TYPE_CHECKING:
    from collections.abc import Iterable

    from knowledge_graph.core.graph import KnowledgeGraph


NodeId = object
AttributeMap = dict[str, object]
EdgeDataTuple = tuple[NodeId, NodeId, AttributeMap]


def edges_iter(graph: nx.Graph, *, with_rev: bool = False) -> Iterable[EdgeDataTuple]:
    """Yield graph edges and optionally synthetic reverse edges."""
    for edge in graph.edges(data=True):
        node_a, node_b, edge_payload = edge
        yield node_a, node_b, edge_payload
        if with_rev:
            rev_edge_data = dict(edge_payload)
            edge_type = rev_edge_data.get("type")
            if not isinstance(edge_type, str):
                msg = f"Expected edge type str, got {type(edge_type).__name__}"
                raise TypeError(msg)
            rev_edge_data["type"] = f"rev_{edge_type}"
            yield node_b, node_a, rev_edge_data


# Stolen from https://pytorch-geometric.com/
def to_hetero_torch_geometric(  # noqa: C901, PLR0912, PLR0915
    graph: KnowledgeGraph,
    node_type_attribute: str = "type",
    edge_type_attribute: str | None = "type",
    graph_attrs: Iterable[str] | None = None,
    nodes: list[NodeId] | None = None,
    group_node_attrs: list[str] | Literal["all"] | None = None,
    group_node_attrs_exclude: list[str] | None = None,
    group_edge_attrs: list[str] | Literal["all"] | None = None,
    group_edge_attrs_exclude: list[str] | None = None,
    *,
    add_reverse: bool = False,
) -> HeteroData:
    """Convert a KnowledgeGraph into PyG HeteroData.

    Parameters
    ----------
    graph : KnowledgeGraph
        Input graph.
    node_type_attribute : str
        Node attribute storing node type.
    edge_type_attribute : str | None
        Edge attribute storing edge type. Uses "to" when None.
    graph_attrs : Iterable[str] | None
        Graph-level attributes to copy.
    nodes : list[object] | None
        Optional node subset.
    group_node_attrs : list[str] | Literal["all"] | None
        Node attributes concatenated into x.
    group_node_attrs_exclude : list[str] | None
        Node attributes excluded from concatenation.
    group_edge_attrs : list[str] | Literal["all"] | None
        Edge attributes concatenated into edge_attr.
    group_edge_attrs_exclude : list[str] | None
        Edge attributes excluded from concatenation.
    add_reverse : bool
        Whether to synthesize reverse edges. Keyword-only.

    Returns
    -------
    HeteroData
        Converted heterogeneous graph.
    """
    graph = _prep_kg_for_heterodata(graph)
    graph = graph.to_directed() if not nx.is_directed(graph) else graph

    if nodes is not None:
        graph = nx.subgraph(graph, nodes)

    hetero_data_dict = {}

    node_to_group_id = {}
    node_to_group = {}
    group_to_nodes = defaultdict(list)
    group_to_edges = defaultdict(list)

    for node, node_data in graph.nodes(data=True):
        if node_type_attribute not in node_data:
            msg = f"Given node_type_attribute: {node_type_attribute} \
                missing from node {node}."
            raise KeyError(msg)
        node_type = str(node_data[node_type_attribute])
        group_to_nodes[node_type].append(node)
        node_to_group_id[node] = len(group_to_nodes[node_type]) - 1
        node_to_group[node] = node_type

    graph_edges = list(edges_iter(graph, with_rev=add_reverse))

    for i, (node_a, node_b, edge_data) in enumerate(graph_edges):
        if edge_type_attribute is not None:
            if edge_type_attribute not in edge_data:
                msg = f"Given edge_type_attribute: {edge_type_attribute} \
                    missing from edge {(node_a, node_b)}."
                raise KeyError(msg)
            # node_type_a, edge_type, node_type_b = edge_data[
            #    edge_type_attribute]

            node_type_a = node_to_group[node_a]
            node_type_b = node_to_group[node_b]
            edge_type_value = edge_data[edge_type_attribute]
            edge_type = str(edge_type_value)

            if (
                node_to_group[node_a] != node_type_a
                or node_to_group[node_b] != node_type_b
            ):
                msg = f"Edge {node_a}-{node_b} of type\
                        {edge_data[edge_type_attribute]} joins nodes of types\
                        {node_to_group[node_a]} and {node_to_group[node_b]}."
                raise ValueError(msg)
        else:
            edge_type = "to"
        group_to_edges[
            (node_to_group[node_a], edge_type, node_to_group[node_b])
        ].append(i)

    for group, group_nodes in group_to_nodes.items():
        hetero_data_dict[str(group)] = {
            k: v
            for k, v in _get_node_attributes(graph, nodes=group_nodes).items()
            if k != node_type_attribute
        }

    for edge_group, group_edges in group_to_edges.items():
        group_name = "__".join(edge_group)
        hetero_data_dict[group_name] = {
            k: v
            for k, v in _get_edge_attributes(
                graph_edges, edge_indexes=group_edges
            ).items()
            if k != edge_type_attribute
        }
        global_edge_index = [graph_edges[edge][:2] for edge in group_edges]
        group_edge_index = [
            (node_to_group_id[node_a], node_to_group_id[node_b])
            for node_a, node_b in global_edge_index
        ]
        hetero_data_dict[group_name]["edge_index"] = (
            torch.tensor(group_edge_index, dtype=torch.long)
            .t()
            .contiguous()
            .view(2, -1)
        )
    graph_items = graph.graph
    if graph_attrs is not None:
        graph_items = {k: v for k, v in graph_items.items() if k in graph_attrs}
    for key, value in graph_items.items():
        hetero_data_dict[str(key)] = value

    for group, group_dict in hetero_data_dict.items():
        if isinstance(group_dict, dict):
            xs = []
            is_edge_group = group in ["__".join(k) for k in group_to_edges]
            if is_edge_group:
                group_attrs = group_edge_attrs
                group_attrs_exclude = group_edge_attrs_exclude
            else:
                group_attrs = group_node_attrs
                group_attrs_exclude = group_node_attrs_exclude
            for key, value in group_dict.items():
                if isinstance(value, (tuple, list)) and any(
                    isinstance(_value, torch.Tensor) for _value in value
                ):
                    value_0 = next(
                        (x for x in value if isinstance(x, torch.Tensor)), None
                    )
                    value_zero_imputed = [
                        (
                            v
                            if isinstance(v, torch.Tensor)
                            else torch.zeros_like(value_0)
                        )
                        for v in value
                    ]
                    hetero_data_dict[group][key] = torch.stack(
                        value_zero_imputed, dim=0
                    )
                    print("Stack tensors:", group, key)
                else:
                    tensor_conversion_successful = False
                    try:
                        hetero_data_dict[group][key] = torch.tensor(value)
                        print("To tensor:", group, key)
                        tensor_conversion_successful = True
                    except (ValueError, TypeError, RuntimeError) as e:
                        print("Torch error:", group, key)
                        print(e)
                    if not tensor_conversion_successful:
                        try:
                            # hetero_data_dict[group][key] = np.asarray(value)
                            # print("To numpy array:", group, key)
                            group_payload = cast("dict[str, object]", group_dict)
                            group_payload[key] = None
                        except (ValueError, TypeError, RuntimeError) as e:
                            # print("Numpy error:", group, key)
                            print(e)
                if (
                    group_attrs is not None
                    and (
                        key in group_attrs
                        or (group_attrs == "all" and key not in ("name", "type"))
                    )
                    and (group_attrs_exclude is None or key not in group_attrs_exclude)
                ):
                    _x = value
                    print("Type of", key, "in group", group, "is", type(_x))
                    # print(group, key, len(_x) if not isinstance(_x, torch.Tensor) else _x.shape, _x)
                    if isinstance(_x, torch.Tensor) and key != "edge_index":
                        _x = _x.unsqueeze(1) if _x.dim() == 1 else _x
                        print("Unsqueeze and append", group, key)
                        xs.append(_x)  # .view(-1, 1))
            if group_attrs is not None:
                if len(group_attrs) != len(xs) and group_attrs != "all":
                    # print(group_attrs, xs)
                    msg = f"Missing required attribute in group: {group}"
                    raise KeyError(msg)
                if is_edge_group:
                    hetero_data_dict[group]["edge_attr"] = torch.cat(xs, dim=1)
                else:
                    for _x in xs:
                        print(_x.shape if isinstance(_x, torch.Tensor) else len(_x))
                    hetero_data_dict[group]["x"] = torch.cat(xs, dim=1)
        else:
            value = group_dict
            if isinstance(value, (tuple, list)) and isinstance(value[0], torch.Tensor):
                hetero_data_dict[group] = torch.stack(value, dim=0)
            else:
                with contextlib.suppress(ValueError, TypeError):
                    hetero_data_dict[group] = torch.tensor(value)

        hetero_data_groups = list(hetero_data_dict.keys())
        for hetero_data_group in hetero_data_groups:
            hetero_data_keys = list(hetero_data_dict[hetero_data_group].keys())
            for key in hetero_data_keys:
                if hetero_data_dict[hetero_data_group][key] is None:
                    del hetero_data_dict[hetero_data_group][key]

    return HeteroData(**hetero_data_dict)


def _prep_kg_for_heterodata(kg: KnowledgeGraph) -> KnowledgeGraph:
    """Prepare a knowledge graph for conversion to PyG HeteroData format.

    This function modifies the input graph in-place to make it compatible with
    the from_hetero_networkx conversion function. It performs the following operations:
    1. Converts tuple node identifiers (id, type) into separate node attributes
    2. Relabels nodes to use only their ID component
    3. Removes any 'group' attributes that might interfere with conversion
    4. Sanitizes node and edge types by removing non-alphanumeric characters
       and replacing dashes/spaces with underscores

    Parameters
    ----------
    kg : KnowledgeGraph
        Input knowledge graph where nodes are tuples of (id, type).
        The graph is modified in-place.

    Notes
    -----
    - Assumes nodes are stored as tuples of (id, type)
    - Modifies the graph in-place
    - Removes 'group' attributes if present
    """

    def sanitize_type(type_str: object) -> str:
        # Replace dashes and spaces with underscores
        intermediate = re.sub(r"[-\s]", "_", str(type_str))
        # Remove any character that isn't alphanumeric or underscore
        return re.sub(r"[^\w]", "", intermediate)

    _kg = deepcopy(kg)

    # Create dictionary of node attributes from tuple identifiers with sanitized types
    kg_type_dict = {
        entity: {"x": i, "type": sanitize_type(entity.type)}
        for (i, entity) in enumerate(_kg.nodes)
    }

    # Set node attributes
    nx.set_node_attributes(_kg, kg_type_dict)

    # Sanitize edge types
    for edge in _kg.edges(data=True):
        if "type" in edge[2]:
            edge[2]["type"] = sanitize_type(edge[2]["type"])

    # Remove any 'group' attributes
    for _, d in _kg.nodes(data=True):
        if "group" in d:
            del d["group"]

    return _kg


# def _prep_kg_for_heterodata(kg: KnowledgeGraph):
#     """
#     Prepare a knowledge graph for conversion to PyG HeteroData format.

#     This function modifies the input graph in-place to make it compatible with
#     the from_hetero_networkx conversion function. It performs the following operations:
#     1. Converts tuple node identifiers (id, type) into separate node attributes
#     2. Relabels nodes to use only their ID component
#     3. Removes any 'group' attributes that might interfere with conversion

#     Parameters
#     ----------
#     G : KnowledgeGraph
#         Input knowledge graph where nodes are tuples of (id, type).
#         The graph is modified in-place.

#     Notes
#     -----
#     - Assumes nodes are stored as tuples of (id, type)
#     - Modifies the graph in-place
#     - Removes 'group' attributes if present
#     """
#     _kg = deepcopy(kg)

#     # Create dictionary of node attributes from tuple identifiers
#     kg_type_dict = {
#         entity: {"x": i, "type": entity.type}
#         for (i, entity) in enumerate(_kg.nodes)
#     }
#     # Set node attributes
#     nx.set_node_attributes(_kg, kg_type_dict)
#     # Relabel nodes to use only ID component
#     # nx.relabel_nodes(_kg, lambda x: x[0], copy=True)
#     # Remove any 'group' attributes
#     for _, d in _kg.nodes(data=True):
#         if "group" in d:
#             del d["group"]

#     return _kg


def _get_edge_attributes(
    edge_to_data: list[EdgeDataTuple],
    edge_indexes: Iterable[int],
    edge_attrs: Iterable[str] | None = None,
) -> dict[str, list[object]]:
    """Collect attributes for selected edges.

    Parameters
    ----------
    edge_to_data : list[EdgeDataTuple]
        Edge list with attribute payload.
    edge_indexes : Iterable[int]
        Indices of edges to collect.
    edge_attrs : Iterable[str] | None
        Expected edge attributes. If None, infer union from selected edges.
    """
    data: defaultdict[str, list[object]] = defaultdict(list)

    expected_attrs = set(edge_attrs) if edge_attrs is not None else set()

    for edge_index in edge_indexes:
        _, _, feat_dict = edge_to_data[edge_index]
        expected_attrs.update(feat_dict.keys())

    for edge_index in edge_indexes:
        _, _, feat_dict = edge_to_data[edge_index]
        for feat in expected_attrs - set(feat_dict.keys()):
            feat_dict[feat] = None
        for key, value in feat_dict.items():
            data[str(key)].append(value)

    return data


def _get_node_attributes(
    kg: KnowledgeGraph,
    nodes: Iterable[NodeId],
    _expected_node_attrs: Iterable[str] | None = None,
) -> dict[str, list[object]]:
    """Collect attributes for selected nodes.

    Parameters
    ----------
    kg : KnowledgeGraph
        Source graph.
    nodes : Iterable[object]
        Node ids to collect.
    _expected_node_attrs : Iterable[str] | None
        Placeholder for API compatibility with earlier signature.
    """
    data: defaultdict[str, list[object]] = defaultdict(list)

    node_to_data = kg.nodes(data=True)

    node_attrs = set()

    for node in nodes:
        feat_dict = node_to_data[node]
        node_attrs.update(feat_dict.keys())

    for node in nodes:
        feat_dict = node_to_data[node]
        for feat in set(node_attrs) - set(feat_dict.keys()):
            feat_dict[feat] = None
        for key, value in feat_dict.items():
            data[str(key)].append(value)

    return data
