from __future__ import annotations

from collections import deque

from pagerag.core.embeddings import cosine
from pagerag.core.models import Candidate, Edge, EdgeType, QueryPlan, TraversalHit
from pagerag.core.text import estimate_tokens
from pagerag.graph import KnowledgeGraph
from pagerag.retrieval.indexes import BM25Index, LocalVectorIndex


class RecursiveTraversalEngine:
    def __init__(
        self,
        graph: KnowledgeGraph,
        vector_index: LocalVectorIndex,
        bm25_index: BM25Index,
        *,
        hop_decay: float = 0.78,
    ) -> None:
        self.graph = graph
        self.vector_index = vector_index
        self.bm25_index = bm25_index
        self.hop_decay = hop_decay

    def traverse(self, plan: QueryPlan, seeds: list[Candidate]) -> list[TraversalHit]:
        hits: dict[str, TraversalHit] = {}
        queue: deque[tuple[str, int, float, tuple[str, ...]]] = deque()
        token_count = 0

        for seed in seeds:
            if seed.node_id not in self.graph.nodes:
                continue
            hit = TraversalHit(seed.node_id, seed.score, 0, (seed.node_id,), ("seed",))
            hits[seed.node_id] = hit
            queue.append((seed.node_id, 0, seed.score, (seed.node_id,)))
            token_count += self._node_tokens(seed.node_id)

        while queue and token_count < plan.token_budget:
            node_id, hop, base_score, path = queue.popleft()
            if hop >= plan.max_hops:
                continue
            for edge in self._ordered_edges(node_id):
                target = self.graph.nodes.get(edge.target_id)
                if target is None:
                    continue
                if edge.target_id in path:
                    continue

                next_hop = hop + 1
                score, reasons = self._score_neighbor(plan, edge, base_score, path[-1])
                if score < plan.relevance_threshold:
                    continue
                if self._topic_drifted(plan, path[-1], edge.target_id, edge):
                    continue

                previous = hits.get(edge.target_id)
                if previous and previous.score >= score:
                    continue

                next_path = (*path, edge.target_id)
                hits[edge.target_id] = TraversalHit(edge.target_id, score, next_hop, next_path, reasons)
                if target.kind == "chunk":
                    token_count += self._node_tokens(edge.target_id)
                queue.append((edge.target_id, next_hop, score, next_path))
                if token_count >= plan.token_budget:
                    break

        return sorted(hits.values(), key=lambda hit: (hit.hop, -hit.score))

    def _ordered_edges(self, node_id: str) -> list[Edge]:
        priority = {
            EdgeType.SEQUENTIAL: 0,
            EdgeType.SEMANTIC: 1,
            EdgeType.HIERARCHICAL: 2,
            EdgeType.REFERENCE: 3,
        }
        return sorted(
            self.graph.neighbors(node_id),
            key=lambda edge: (priority.get(edge.edge_type, 99), -edge.weight),
        )

    def _score_neighbor(
        self, plan: QueryPlan, edge: Edge, base_score: float, previous_node_id: str
    ) -> tuple[float, tuple[str, ...]]:
        target = self.graph.nodes[edge.target_id]
        if target.kind == "section":
            bridge_score = max(0.12, base_score * self.hop_decay * edge.weight)
            return bridge_score, ("hierarchy-bridge",)

        dense = self.vector_index.similarity(plan.query, edge.target_id)
        sparse = self.bm25_index.term_overlap(plan.query, edge.target_id)
        continuity = self._continuity(previous_node_id, edge.target_id)
        graph_score = edge.weight
        score = (
            0.43 * dense
            + 0.24 * sparse
            + 0.18 * graph_score
            + 0.15 * continuity
        )
        score = max(score, base_score * self.hop_decay * min(edge.weight, 1.0) * 0.55)
        reasons = (
            f"edge:{edge.edge_type.value}",
            f"dense:{dense:.3f}",
            f"sparse:{sparse:.3f}",
            f"continuity:{continuity:.3f}",
        )
        return score, reasons

    def _continuity(self, previous_node_id: str, target_node_id: str) -> float:
        previous = self.graph.nodes.get(previous_node_id)
        target = self.graph.nodes.get(target_node_id)
        if not previous or not target:
            return 0.0
        score = 0.0
        if previous.document_id == target.document_id:
            score += 0.25
        if previous.section_title and previous.section_title == target.section_title:
            score += 0.55
        if previous.next_node_id == target.node_id or previous.prev_node_id == target.node_id:
            score += 0.20
        return min(score, 1.0)

    def _topic_drifted(
        self, plan: QueryPlan, previous_node_id: str, target_node_id: str, edge: Edge
    ) -> bool:
        if edge.edge_type in {EdgeType.HIERARCHICAL, EdgeType.REFERENCE}:
            return False
        previous_vector = self.vector_index.vectors.get(previous_node_id, {})
        target_vector = self.vector_index.vectors.get(target_node_id, {})
        relatedness = cosine(previous_vector, target_vector)
        return relatedness < plan.topic_drift_threshold and edge.edge_type == EdgeType.SEMANTIC

    def _node_tokens(self, node_id: str) -> int:
        node = self.graph.nodes.get(node_id)
        if not node:
            return 0
        return int(node.metadata.get("token_count") or estimate_tokens(node.text))
