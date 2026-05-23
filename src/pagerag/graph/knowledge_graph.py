from __future__ import annotations

from collections import defaultdict

from pagerag.core.embeddings import Embedder, cosine, create_embedder
from pagerag.core.models import Edge, EdgeType, Node
from pagerag.core.text import estimate_tokens, stable_slug


class KnowledgeGraph:
    def __init__(self) -> None:
        self.nodes: dict[str, Node] = {}
        self.edges: list[Edge] = []
        self._outgoing: dict[str, list[Edge]] = defaultdict(list)

    def add_node(self, node: Node) -> None:
        self.nodes[node.node_id] = node

    def add_edge(self, edge: Edge) -> None:
        self.edges.append(edge)
        self._outgoing[edge.source_id].append(edge)

    def neighbors(self, node_id: str, edge_types: set[EdgeType] | None = None) -> list[Edge]:
        edges = self._outgoing.get(node_id, [])
        if edge_types is None:
            return list(edges)
        return [edge for edge in edges if edge.edge_type in edge_types]

    def chunk_nodes(self) -> list[Node]:
        return [node for node in self.nodes.values() if node.kind == "chunk"]


class GraphBuilder:
    def __init__(
        self,
        *,
        embedder: Embedder | None = None,
        semantic_neighbors: int = 3,
        semantic_threshold: float = 0.22,
    ) -> None:
        self.embedder = embedder or create_embedder()
        self.semantic_neighbors = semantic_neighbors
        self.semantic_threshold = semantic_threshold

    def build(self, chunks: list[Node]) -> KnowledgeGraph:
        graph = KnowledgeGraph()
        sections: dict[str, Node] = {}

        for chunk in chunks:
            graph.add_node(chunk)
            section_title = chunk.section_title or "Untitled"
            section_id = f"{chunk.document_id}:section:{stable_slug(section_title)}"
            if section_id not in sections:
                sections[section_id] = Node(
                    node_id=section_id,
                    document_id=chunk.document_id,
                    text=section_title,
                    kind="section",
                    index=-1,
                    section_title=section_title,
                    metadata={"token_count": estimate_tokens(section_title)},
                )
                graph.add_node(sections[section_id])
            chunk.parent_id = section_id

        self._add_sequential_edges(graph, chunks)
        self._add_hierarchical_edges(graph, chunks)
        self._add_semantic_edges(graph, chunks)
        return graph

    def _add_sequential_edges(self, graph: KnowledgeGraph, chunks: list[Node]) -> None:
        for chunk in chunks:
            if chunk.prev_node_id:
                graph.add_edge(
                    Edge(
                        source_id=chunk.node_id,
                        target_id=chunk.prev_node_id,
                        edge_type=EdgeType.SEQUENTIAL,
                        weight=0.92,
                        metadata={"direction": "previous"},
                    )
                )
            if chunk.next_node_id:
                graph.add_edge(
                    Edge(
                        source_id=chunk.node_id,
                        target_id=chunk.next_node_id,
                        edge_type=EdgeType.SEQUENTIAL,
                        weight=0.96,
                        metadata={"direction": "next"},
                    )
                )

    def _add_hierarchical_edges(self, graph: KnowledgeGraph, chunks: list[Node]) -> None:
        for chunk in chunks:
            if not chunk.parent_id:
                continue
            graph.add_edge(
                Edge(
                    source_id=chunk.node_id,
                    target_id=chunk.parent_id,
                    edge_type=EdgeType.HIERARCHICAL,
                    weight=0.45,
                    metadata={"direction": "parent"},
                )
            )
            graph.add_edge(
                Edge(
                    source_id=chunk.parent_id,
                    target_id=chunk.node_id,
                    edge_type=EdgeType.HIERARCHICAL,
                    weight=0.65,
                    metadata={"direction": "child"},
                )
            )

    def _add_semantic_edges(self, graph: KnowledgeGraph, chunks: list[Node]) -> None:
        vectors = {chunk.node_id: self.embedder.embed(chunk.text) for chunk in chunks}
        for chunk in chunks:
            scores: list[tuple[str, float]] = []
            for other in chunks:
                if other.node_id == chunk.node_id:
                    continue
                if abs(other.index - chunk.index) <= 1:
                    continue
                score = cosine(vectors[chunk.node_id], vectors[other.node_id])
                if score >= self.semantic_threshold:
                    scores.append((other.node_id, score))
            for target_id, score in sorted(scores, key=lambda item: item[1], reverse=True)[
                : self.semantic_neighbors
            ]:
                graph.add_edge(
                    Edge(
                        source_id=chunk.node_id,
                        target_id=target_id,
                        edge_type=EdgeType.SEMANTIC,
                        weight=score,
                    )
                )
