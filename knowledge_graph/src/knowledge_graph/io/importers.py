"""Import operations for knowledge graphs."""

from __future__ import annotations

import gc
import json
import pickle
from pathlib import Path

import networkx as nx
import pandas as pd

from knowledge_graph.core.schema import KnowledgeGraphSchema


class GraphImporter:
    """Base class for importing graphs from various formats."""

    @staticmethod
    def import_json(
        file_path: Path, kg_class: type[nx.MultiDiGraph], **_kwargs: object
    ) -> nx.MultiDiGraph:
        """Import graph from JSON format."""
        with file_path.open(encoding="utf-8") as f:
            data = json.load(f)

        # Create schema from data
        schema = KnowledgeGraphSchema(
            node_types=set(data.get("schema", {}).get("node_types", [])),
            edge_types=set(data.get("schema", {}).get("edge_types", [])),
            frozen=data.get("schema", {}).get("frozen", False),
        )

        # Create new knowledge graph
        kg = kg_class(schema=schema)

        # Add nodes and edges
        for node_data in data.get("nodes", []):
            node_name = node_data.pop("name")
            node_type = node_data.pop("type")
            kg.add_typed_node(node_name, node_type, **node_data)

        for edge_data in data.get("edges", []):
            source = edge_data.pop("source")
            target = edge_data.pop("target")
            edge_type = edge_data.pop("type", None)
            if edge_type:
                source_node = kg.get_node_by_id(source)
                target_node = kg.get_node_by_id(target)
                if source_node and target_node:
                    kg.add_typed_edge(
                        source_node.name,
                        source_node.type,
                        target_node.name,
                        target_node.type,
                        edge_type,
                        **edge_data,
                    )

        return kg

    @staticmethod
    def import_csv(
        file_path: Path, kg_class: type[nx.MultiDiGraph], **kwargs: object
    ) -> nx.MultiDiGraph:
        """Import graph from CSV files."""
        frozen = bool(kwargs.get("frozen", False))
        base_path = file_path.with_suffix("")

        # Read CSV files
        nodes_df = pd.read_csv(f"{base_path}_nodes.csv")
        edges_df = pd.read_csv(f"{base_path}_edges.csv")

        # Create schema
        node_types = set(nodes_df["type"].unique())
        edge_types = set(edges_df["type"].unique())

        schema = KnowledgeGraphSchema(
            node_types=node_types,
            edge_types=edge_types,
            frozen=frozen,
        )

        # Create new knowledge graph
        kg = kg_class(schema=schema)

        # Add nodes and edges
        for _, row in nodes_df.iterrows():
            node_data = row.to_dict()
            node_name = node_data.pop("name")
            node_type = node_data.pop("type")
            kg.add_typed_node(node_name, node_type, **node_data)

        for _, row in edges_df.iterrows():
            edge_data = row.to_dict()
            source = edge_data.pop("source")
            target = edge_data.pop("target")
            edge_type = edge_data.pop("type")
            source_node = kg.get_node_by_id(source)
            target_node = kg.get_node_by_id(target)
            if source_node and target_node:
                kg.add_typed_edge(
                    source_node.name,
                    source_node.type,
                    target_node.name,
                    target_node.type,
                    edge_type,
                    **edge_data,
                )

        return kg

    @staticmethod
    def import_pickle(
        file_path: Path, kg_class: type[nx.MultiDiGraph], **_kwargs: object
    ) -> nx.MultiDiGraph:
        """Load a KnowledgeGraph from a binary pickle file.

        Parameters
        ----------
        file_path : str or Path
            Path to the binary pickled graph file
        kg_class : type[nx.MultiDiGraph]
            Expected graph class for the loaded object
        **_kwargs : object
            Extra keyword arguments for interface compatibility

        Returns
        -------
        KnowledgeGraph
            The loaded knowledge graph object
        """
        file_path = Path(file_path)

        if not file_path.exists():
            msg = f"No file found at {file_path}"
            raise FileNotFoundError(msg)

        if file_path.stat().st_size == 0:
            msg = f"File at {file_path} is empty"
            raise ValueError(msg)

        graph: nx.MultiDiGraph

        try:
            gc.disable()
            with file_path.open("rb") as f:
                graph = pickle.load(f)
        except pickle.UnpicklingError as exc:
            msg = f"Error unpickling file at {file_path}: {exc!s}"
            raise pickle.UnpicklingError(msg) from exc
        except OSError as exc:
            msg = f"Error reading file at {file_path}: {exc!s}"
            raise OSError(msg) from exc
        finally:
            gc.enable()

        if not isinstance(graph, kg_class):
            msg = f"Loaded object is not a {kg_class}. Got {type(graph)} instead."
            raise TypeError(msg)

        return graph

    @staticmethod
    def import_gexf(
        file_path: Path, kg_class: type[nx.MultiDiGraph], **kwargs: object
    ) -> nx.MultiDiGraph:
        """Import graph from NetworkX supported formats."""
        read_kwargs = dict(kwargs)
        frozen = bool(read_kwargs.pop("frozen", False))

        # Import using NetworkX function
        graph = nx.read_gexf(file_path, **read_kwargs)

        # Create schema from imported graph
        node_types = {data.get("type", "Entity") for _, data in graph.nodes(data=True)}
        edge_types = {
            data.get("type", "RELATES_TO") for _, _, data in graph.edges(data=True)
        }

        schema = KnowledgeGraphSchema(
            node_types=node_types,
            edge_types=edge_types,
            frozen=frozen,
        )

        # Create new knowledge graph
        kg = kg_class(schema=schema)

        for node_id, data in graph.nodes(data=True):
            node_data = dict(data)
            name = node_data.pop("name", str(node_id))
            node_type = node_data.pop("type", "Entity")
            kg.add_typed_node(name, node_type, **node_data)

        for u, v, data in graph.edges(data=True):
            edge_data = dict(data)
            edge_type = edge_data.pop("type", "RELATES_TO")
            source_node = kg.get_node_by_id(str(u))
            target_node = kg.get_node_by_id(str(v))
            if source_node and target_node:
                kg.add_typed_edge(
                    source_node.name,
                    source_node.type,
                    target_node.name,
                    target_node.type,
                    edge_type,
                    **edge_data,
                )

        return kg

    @staticmethod
    def import_gml(
        file_path: Path, kg_class: type[nx.MultiDiGraph], **kwargs: object
    ) -> nx.MultiDiGraph:
        """Import graph from NetworkX supported formats."""
        read_kwargs = dict(kwargs)
        frozen = bool(read_kwargs.pop("frozen", False))

        # Import using NetworkX function
        graph = nx.read_gml(file_path, **read_kwargs)

        # Create schema from imported graph
        node_types = {data.get("type", "Entity") for _, data in graph.nodes(data=True)}
        edge_types = {
            data.get("type", "RELATES_TO") for _, _, data in graph.edges(data=True)
        }

        schema = KnowledgeGraphSchema(
            node_types=node_types,
            edge_types=edge_types,
            frozen=frozen,
        )

        # Create new knowledge graph
        kg = kg_class(schema=schema)

        for node_id, data in graph.nodes(data=True):
            node_data = dict(data)
            name = node_data.pop("name", str(node_id))
            node_type = node_data.pop("type", "Entity")
            kg.add_typed_node(name, node_type, **node_data)

        for u, v, data in graph.edges(data=True):
            edge_data = dict(data)
            edge_type = edge_data.pop("type", "RELATES_TO")
            source_node = kg.get_node_by_id(str(u))
            target_node = kg.get_node_by_id(str(v))
            if source_node and target_node:
                kg.add_typed_edge(
                    source_node.name,
                    source_node.type,
                    target_node.name,
                    target_node.type,
                    edge_type,
                    **edge_data,
                )

        return kg

    @staticmethod
    def import_graphml(
        file_path: Path, kg_class: type[nx.MultiDiGraph], **kwargs: object
    ) -> nx.MultiDiGraph:
        """Import graph from NetworkX supported formats."""
        read_kwargs = dict(kwargs)
        frozen = bool(read_kwargs.pop("frozen", False))

        # Import using NetworkX function
        graph = nx.read_graphml(file_path, **read_kwargs)

        # Create schema from imported graph
        node_types = {data.get("type", "Entity") for _, data in graph.nodes(data=True)}
        edge_types = {
            data.get("type", "RELATES_TO") for _, _, data in graph.edges(data=True)
        }

        schema = KnowledgeGraphSchema(
            node_types=node_types,
            edge_types=edge_types,
            frozen=frozen,
        )

        # Create new knowledge graph
        kg = kg_class(schema=schema)

        for node_id, data in graph.nodes(data=True):
            node_data = dict(data)
            name = node_data.pop("name", str(node_id))
            node_type = node_data.pop("type", "Entity")
            kg.add_typed_node(name, node_type, **node_data)

        for u, v, data in graph.edges(data=True):
            edge_data = dict(data)
            edge_type = edge_data.pop("type", "RELATES_TO")
            source_node = kg.get_node_by_id(str(u))
            target_node = kg.get_node_by_id(str(v))
            if source_node and target_node:
                kg.add_typed_edge(
                    source_node.name,
                    source_node.type,
                    target_node.name,
                    target_node.type,
                    edge_type,
                    **edge_data,
                )

        return kg
