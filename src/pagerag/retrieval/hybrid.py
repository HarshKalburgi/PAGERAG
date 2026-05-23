from __future__ import annotations

from pagerag.core.embeddings import cosine
from pagerag.core.models import Candidate, QueryPlan
from pagerag.core.text import content_terms, expand_query
from pagerag.retrieval.indexes import BM25Index, LocalVectorIndex


class QueryPlanner:
    def plan(self, query: str) -> QueryPlan:
        lowered = query.lower().strip()
        expanded_query = expand_query(query)
        intent = self._intent(lowered)
        if intent == "fact":
            return QueryPlan(expanded_query, intent, 5, 1, 1200, 0.16, 0.05)
        if intent == "comparison":
            return QueryPlan(expanded_query, intent, 8, 2, 2200, 0.13, 0.04)
        if intent == "summary":
            return QueryPlan(expanded_query, intent, 8, 2, 2600, 0.11, 0.03)
        return QueryPlan(expanded_query, intent, 7, 2, 2000, 0.13, 0.04)

    def _intent(self, lowered_query: str) -> str:
        if any(word in lowered_query for word in ("compare", "comparison", "difference", "versus", " vs ")):
            return "comparison"
        if any(word in lowered_query for word in ("summarize", "summary", "overview", "brief")):
            return "summary"
        if lowered_query.startswith(("what is", "who is", "when", "where", "define")):
            return "fact"
        if lowered_query.startswith(("how", "why", "explain", "describe")):
            return "explanation"
        return "explanation"


class HybridRetriever:
    def __init__(
        self,
        vector_index: LocalVectorIndex,
        bm25_index: BM25Index,
        *,
        vector_weight: float = 0.35,
        sparse_weight: float = 0.65,
        mmr_lambda: float = 0.7,
    ) -> None:
        self.vector_index = vector_index
        self.bm25_index = bm25_index
        self.vector_weight = vector_weight
        self.sparse_weight = sparse_weight
        self.mmr_lambda = mmr_lambda

    def retrieve(self, plan: QueryPlan) -> list[Candidate]:
        dense = self.vector_index.search(plan.query, limit=plan.seed_limit * 3)
        sparse = self.bm25_index.search(plan.query, limit=plan.seed_limit * 3)
        query_terms = set(content_terms(plan.query))
        max_dense = max((candidate.score for candidate in dense), default=1.0)
        max_sparse = max((candidate.score for candidate in sparse), default=1.0)

        combined: dict[str, Candidate] = {}
        for candidate in dense:
            normalized = candidate.score / max_dense if max_dense else 0.0
            current = combined.setdefault(
                candidate.node_id,
                Candidate(candidate.node_id, 0.0, "hybrid", {"vector": 0.0, "bm25": 0.0}),
            )
            current.details["vector"] = normalized
            current.score += normalized * self.vector_weight

        for candidate in sparse:
            normalized = candidate.score / max_sparse if max_sparse else 0.0
            current = combined.setdefault(
                candidate.node_id,
                Candidate(candidate.node_id, 0.0, "hybrid", {"vector": 0.0, "bm25": 0.0}),
            )
            current.details["bm25"] = normalized
            current.score += normalized * self.sparse_weight

        for candidate in combined.values():
            title_overlap = self.bm25_index.title_overlap(query_terms, candidate.node_id)
            candidate.details["title"] = title_overlap
            candidate.score += title_overlap * 0.45

        ranked = sorted(combined.values(), key=lambda item: item.score, reverse=True)
        return self._select_diverse_seeds(ranked, plan.seed_limit)

    def _select_diverse_seeds(
        self, ranked: list[Candidate], seed_limit: int
    ) -> list[Candidate]:
        if len(ranked) <= seed_limit:
            return ranked

        selected: list[Candidate] = [ranked[0]]
        ranked[0].details["mmr"] = ranked[0].score
        pool = ranked[1:]

        while pool and len(selected) < seed_limit:
            best_index = 0
            best_mmr = float("-inf")
            for index, candidate in enumerate(pool):
                similarity = self._max_similarity_to_selected(candidate, selected)
                mmr_score = (
                    self.mmr_lambda * candidate.score
                    - (1.0 - self.mmr_lambda) * similarity
                )
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_index = index
            chosen = pool.pop(best_index)
            chosen.details["mmr"] = best_mmr
            selected.append(chosen)

        return selected

    def _max_similarity_to_selected(
        self, candidate: Candidate, selected: list[Candidate]
    ) -> float:
        candidate_vector = self.vector_index.vectors.get(candidate.node_id, {})
        if not candidate_vector:
            return 0.0
        highest = 0.0
        for picked in selected:
            picked_vector = self.vector_index.vectors.get(picked.node_id, {})
            if not picked_vector:
                continue
            similarity = cosine(candidate_vector, picked_vector)
            if similarity > highest:
                highest = similarity
        return highest
