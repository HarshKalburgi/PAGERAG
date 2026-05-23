from __future__ import annotations

from pagerag.graph import KnowledgeGraph
from pagerag.core.models import ContextBundle, Node, TraversalHit
from pagerag.core.text import content_terms, estimate_tokens


class ContextPlanner:
    def __init__(self, graph: KnowledgeGraph) -> None:
        self.graph = graph

    def build(self, query: str, hits: list[TraversalHit], token_budget: int) -> ContextBundle:
        hit_by_node = {hit.node_id: hit for hit in hits}
        query_terms = set(content_terms(query))
        chunk_hits = [
            hit for hit in hits if self.graph.nodes.get(hit.node_id) and self.graph.nodes[hit.node_id].kind == "chunk"
        ]
        ranked_hits = sorted(
            chunk_hits,
            key=lambda hit: self._context_rank(query_terms, hit),
            reverse=True,
        )

        selected: list[Node] = []
        seen_text: set[str] = set()
        token_count = 0
        max_chunks = self._max_chunks(token_budget)
        for hit in ranked_hits:
            node = self.graph.nodes[hit.node_id]
            rank = self._context_rank(query_terms, hit)
            if selected and rank < 0.26:
                continue
            if self._mostly_visual(node.text) and self._title_overlap(query_terms, node) < 0.75:
                continue
            fingerprint = " ".join(node.text.lower().split()[:24])
            if fingerprint in seen_text:
                continue
            node_tokens = int(node.metadata.get("token_count") or estimate_tokens(node.text))
            if selected and token_count + node_tokens > token_budget:
                continue
            selected.append(node)
            seen_text.add(fingerprint)
            token_count += node_tokens
            if len(selected) >= max_chunks:
                break

        selected.sort(key=lambda node: (node.document_id, node.index))

        text = self._format_context(selected, hit_by_node)
        return ContextBundle(query=query, nodes=selected, hits=hits, text=text, token_count=token_count)

    def _format_context(self, nodes: list[Node], hit_by_node: dict[str, TraversalHit]) -> str:
        parts: list[str] = []
        for node in nodes:
            hit = hit_by_node[node.node_id]
            section = node.section_title or "Untitled"
            parts.append(
                "\n".join(
                    [
                        f"[{node.node_id} | section={section} | hop={hit.hop} | score={hit.score:.3f}]",
                        node.text,
                    ]
                )
            )
        return "\n\n---\n\n".join(parts)

    def _context_rank(self, query_terms: set[str], hit: TraversalHit) -> float:
        node = self.graph.nodes[hit.node_id]
        title_overlap = self._title_overlap(query_terms, node)
        text_overlap = self._text_overlap(query_terms, node)
        return hit.score + title_overlap * 0.9 + text_overlap * 0.35 - hit.hop * 0.08

    def _title_overlap(self, query_terms: set[str], node: Node) -> float:
        if not query_terms:
            return 0.0
        title_terms = set(content_terms(node.section_title or ""))
        return len(query_terms & title_terms) / len(query_terms)

    def _text_overlap(self, query_terms: set[str], node: Node) -> float:
        if not query_terms:
            return 0.0
        node_terms = set(content_terms("\n".join([node.section_title or "", node.text])))
        return len(query_terms & node_terms) / len(query_terms)

    def _max_chunks(self, token_budget: int) -> int:
        if token_budget <= 1200:
            return 6
        if token_budget <= 2200:
            return 9
        return 12

    def _mostly_visual(self, text: str) -> bool:
        if "```" not in text:
            return False
        visual_chars = sum(1 for char in text if char in "┌┐└┘├┤─│▼↓↑→←+")
        alpha_chars = sum(1 for char in text if char.isalpha())
        return visual_chars > alpha_chars * 0.25
