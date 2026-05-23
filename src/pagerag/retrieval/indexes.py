from __future__ import annotations

import math
from collections import Counter, defaultdict

from pagerag.core.embeddings import Embedder, SparseVector, cosine, create_embedder
from pagerag.core.models import Candidate, Node
from pagerag.core.text import content_terms


class LocalVectorIndex:
    def __init__(self, nodes: list[Node], embedder: Embedder | None = None) -> None:
        self.embedder = embedder or create_embedder()
        self.nodes = [node for node in nodes if node.kind == "chunk"]
        self.node_by_id = {node.node_id: node for node in self.nodes}
        self.vectors: dict[str, SparseVector] = {
            node.node_id: self.embedder.embed(search_text(node)) for node in self.nodes
        }

    def search(self, query: str, limit: int = 8) -> list[Candidate]:
        query_vector = self.embedder.embed(query)
        scored = [
            Candidate(
                node_id=node.node_id,
                score=cosine(query_vector, self.vectors.get(node.node_id, {})),
                source="vector",
            )
            for node in self.nodes
        ]
        return [
            candidate
            for candidate in sorted(scored, key=lambda item: item.score, reverse=True)[:limit]
            if candidate.score > 0
        ]

    def similarity(self, query: str, node_id: str) -> float:
        return cosine(self.embedder.embed(query), self.vectors.get(node_id, {}))


class BM25Index:
    def __init__(self, nodes: list[Node], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.nodes = [node for node in nodes if node.kind == "chunk"]
        self.node_by_id = {node.node_id: node for node in self.nodes}
        self.k1 = k1
        self.b = b
        self.term_frequencies: dict[str, Counter[str]] = {}
        self.doc_lengths: dict[str, int] = {}
        self.inverted: dict[str, set[str]] = defaultdict(set)

        for node in self.nodes:
            terms = content_terms(search_text(node))
            frequencies = Counter(terms)
            self.term_frequencies[node.node_id] = frequencies
            self.doc_lengths[node.node_id] = len(terms)
            for term in frequencies:
                self.inverted[term].add(node.node_id)

        self.average_doc_length = (
            sum(self.doc_lengths.values()) / len(self.doc_lengths) if self.doc_lengths else 0.0
        )

    def search(self, query: str, limit: int = 8) -> list[Candidate]:
        query_terms = content_terms(query)
        candidate_ids: set[str] = set()
        for term in query_terms:
            candidate_ids.update(self.inverted.get(term, set()))

        scored = [
            Candidate(node_id=node_id, score=self.score_terms(query_terms, node_id), source="bm25")
            for node_id in candidate_ids
        ]
        return [
            candidate
            for candidate in sorted(scored, key=lambda item: item.score, reverse=True)[:limit]
            if candidate.score > 0
        ]

    def score(self, query: str, node_id: str) -> float:
        return self.score_terms(content_terms(query), node_id)

    def score_terms(self, query_terms: list[str], node_id: str) -> float:
        frequencies = self.term_frequencies.get(node_id)
        if not frequencies or not self.average_doc_length:
            return 0.0

        score = 0.0
        total_docs = max(len(self.nodes), 1)
        doc_length = self.doc_lengths.get(node_id, 0)
        for term in query_terms:
            term_frequency = frequencies.get(term, 0)
            if not term_frequency:
                continue
            doc_frequency = len(self.inverted.get(term, ()))
            idf = math.log(1 + (total_docs - doc_frequency + 0.5) / (doc_frequency + 0.5))
            denominator = term_frequency + self.k1 * (
                1 - self.b + self.b * doc_length / self.average_doc_length
            )
            score += idf * (term_frequency * (self.k1 + 1)) / denominator
        return score

    def term_overlap(self, query: str, node_id: str) -> float:
        query_terms = set(content_terms(query))
        if not query_terms:
            return 0.0
        node_terms = set(self.term_frequencies.get(node_id, {}))
        return len(query_terms & node_terms) / len(query_terms)

    def title_overlap(self, query_terms: set[str], node_id: str) -> float:
        if not query_terms:
            return 0.0
        node = self.node_by_id.get(node_id)
        if not node:
            return 0.0
        title_terms = set(content_terms(node.section_title or ""))
        return len(query_terms & title_terms) / len(query_terms)


def search_text(node: Node) -> str:
    section = node.section_title or ""
    document_heading = str(node.metadata.get("document_heading") or "")
    heading_boost = [document_heading, document_heading] if node.index == 0 else []
    return "\n".join([*heading_boost, section, section, node.text])
