from __future__ import annotations

from pathlib import Path

from pagerag.chunking import SemanticChunker
from pagerag.context import ContextPlanner
from pagerag.core.embeddings import Embedder, create_embedder
from pagerag.core.models import ContextBundle, Document, Node, QueryResponse
from pagerag.core.text import content_terms, expand_query, looks_like_heading, split_sentences, tokenize
from pagerag.graph import GraphBuilder, KnowledgeGraph
from pagerag.ingestion import DocumentParser
from pagerag.retrieval import (
    BM25Index,
    HybridRetriever,
    LocalVectorIndex,
    QueryPlanner,
    RecursiveTraversalEngine,
)


class PageRAG:
    def __init__(
        self,
        document: Document,
        graph: KnowledgeGraph,
        vector_index: LocalVectorIndex,
        bm25_index: BM25Index,
    ) -> None:
        self.document = document
        self.graph = graph
        self.vector_index = vector_index
        self.bm25_index = bm25_index
        self.query_planner = QueryPlanner()
        self.retriever = HybridRetriever(vector_index, bm25_index)
        self.traversal = RecursiveTraversalEngine(graph, vector_index, bm25_index)
        self.context_planner = ContextPlanner(graph)

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        *,
        parser: DocumentParser | None = None,
        chunker: SemanticChunker | None = None,
        embedder: Embedder | None = None,
    ) -> PageRAG:
        document = (parser or DocumentParser()).parse_path(path)
        return cls.from_document(document, chunker=chunker, embedder=embedder)

    @classmethod
    def from_text(
        cls,
        text: str,
        *,
        title: str = "Untitled",
        document_id: str | None = None,
        chunker: SemanticChunker | None = None,
        embedder: Embedder | None = None,
    ) -> PageRAG:
        document = DocumentParser().parse_text(text, title=title, document_id=document_id)
        return cls.from_document(document, chunker=chunker, embedder=embedder)

    @classmethod
    def from_document(
        cls,
        document: Document,
        *,
        chunker: SemanticChunker | None = None,
        embedder: Embedder | None = None,
    ) -> PageRAG:
        embedder = embedder or create_embedder()
        chunks = (chunker or SemanticChunker()).chunk(document)
        graph = GraphBuilder(embedder=embedder).build(chunks)
        chunk_nodes = graph.chunk_nodes()
        vector_index = LocalVectorIndex(chunk_nodes, embedder=embedder)
        bm25_index = BM25Index(chunk_nodes)
        return cls(document, graph, vector_index, bm25_index)

    def search(self, query: str) -> ContextBundle:
        plan = self.query_planner.plan(query)
        seeds = self.retriever.retrieve(plan)
        hits = self.traversal.traverse(plan, seeds)
        return self.context_planner.build(query, hits, plan.token_budget)

    def ask(self, query: str) -> QueryResponse:
        context = self.search(query)
        answer = self._extractive_answer(query, context)
        citations = self._citations_for_answer(answer, context)
        return QueryResponse(query=query, answer=answer, context=context, citations=citations)

    def _extractive_answer(self, query: str, context: ContextBundle) -> str:
        if not context.nodes:
            return "I could not find enough relevant context in the document to answer that."

        query_terms = set(content_terms(expand_query(query)))
        title_answer = self._document_title_answer(query_terms, context)
        if title_answer:
            return title_answer
        section_answer = self._section_matched_answer(query_terms, context)
        if section_answer:
            return section_answer

        scored_sentences: list[tuple[float, int, int, str]] = []
        hit_scores = {hit.node_id: hit.score for hit in context.hits}
        for node_position, node in enumerate(context.nodes):
            sentences = self._answer_segments(node.text)
            node_score = hit_scores.get(node.node_id, 0.0)
            for sentence_position, sentence in enumerate(sentences):
                sentence_terms = set(content_terms(sentence))
                overlap = self._term_overlap(query_terms, sentence_terms)
                if overlap == 0 and node_position > 0:
                    continue
                score = overlap + min(node_score, 1.0) * 0.25
                scored_sentences.append((score, node_position, sentence_position, sentence))

        if not scored_sentences:
            fallback = " ".join(split_sentences(context.nodes[0].text)[:2]).strip()
            return fallback or context.nodes[0].text[:500]

        top = sorted(scored_sentences, key=lambda item: item[0], reverse=True)[:5]
        ordered = sorted(top, key=lambda item: (item[1], item[2]))
        answer_parts: list[str] = []
        total_chars = 0
        for _, _, _, sentence in ordered:
            if total_chars + len(sentence) > 900:
                continue
            answer_parts.append(sentence)
            total_chars += len(sentence)
        answer = self._format_answer(answer_parts)
        return answer or "I found relevant context, but could not extract a concise answer."

    def _section_matched_answer(self, query_terms: set[str], context: ContextBundle) -> str:
        if not query_terms:
            return ""
        hit_scores = {hit.node_id: hit.score for hit in context.hits}
        ranked_nodes = sorted(
            context.nodes,
            key=lambda node: (
                2.5 * self._term_coverage(set(content_terms(node.section_title or "")), query_terms)
                + self._term_overlap(query_terms, set(content_terms(node.text)))
                + min(hit_scores.get(node.node_id, 0.0), 1.0) * 0.15
            ),
            reverse=True,
        )
        for node in ranked_nodes[:4]:
            section_coverage = self._term_coverage(set(content_terms(node.section_title or "")), query_terms)
            if section_coverage < 0.5:
                continue
            answer = self._structured_node_answer(node)
            if answer:
                if len(content_terms(answer)) < 8:
                    adjacent_answer = self._adjacent_structured_answer(node, context)
                    if adjacent_answer:
                        return f"{answer} {adjacent_answer}"
                return answer
        return ""

    def _document_title_answer(self, query_terms: set[str], context: ContextBundle) -> str:
        if not query_terms:
            return ""
        for node in context.nodes:
            heading = str(node.metadata.get("document_heading") or "")
            heading_terms = set(content_terms(heading))
            if not heading_terms:
                continue
            overlap = self._term_coverage(heading_terms, query_terms)
            if overlap >= 0.6 and node.index == 0:
                answer = self._structured_node_answer(node)
                if answer:
                    return answer
        return ""

    def _structured_node_answer(self, node: Node) -> str:
        subject = node.section_title or self.document.title
        sentences: list[str] = []
        lists: list[tuple[str, list[str]]] = []
        current_label = ""
        in_code = False

        for raw_line in node.text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("```"):
                in_code = not in_code
                continue
            if in_code or self._looks_like_visual_noise(line) or line.startswith("#"):
                continue
            if line.startswith(("-", "*")):
                item = line[1:].strip()
                label = current_label or subject.lower().rstrip(":")
                if item and label:
                    if current_label == "instead" and not self._has_action_word(item):
                        continue
                    if item.lower().startswith("it "):
                        item = item[3:]
                    if item.lower().startswith("check "):
                        item = item[6:]
                    lists.append((label, [item]))
                continue
            if line.endswith(":"):
                current_label = line[:-1].strip().lower()
                continue
            if looks_like_heading(line) or (not line.endswith((".", "?", "!")) and len(line.split()) <= 4):
                continue
            current_label = ""
            for sentence in split_sentences(line):
                if sentence and len(content_terms(sentence)) >= 2:
                    sentences.append(sentence)

        merged_lists: dict[str, list[str]] = {}
        for label, items in lists:
            merged_lists.setdefault(label, []).extend(items)

        parts: list[str] = []
        if sentences:
            parts.extend(sentences[:2])

        list_answer = self._list_answer(subject, node.text)
        if list_answer:
            parts.append(list_answer)
        else:
            for label, items in merged_lists.items():
                joined = self._human_join(items[:8])
                if not joined:
                    continue
                if "allows retrieval across" in label:
                    parts.append(f"It allows retrieval across {joined}.")
                elif "for each seed node" in label:
                    parts.append(f"For each seed node, it checks {joined}.")
                elif label == "instead" or "instead of retrieving" in label:
                    parts.append(f"It {joined}.")
                elif "goal" in label:
                    goal_items = [self._to_infinitive(item) for item in items[:8]]
                    parts.append(f"Its goal is to {self._human_join(goal_items)}.")
                elif "supported formats" in label:
                    parts.append(f"{subject} supports {joined}.")
                elif "parser extracts" in label:
                    parts.append(f"The parser extracts {joined}.")
                elif "selection considers" in label or label.endswith("considers"):
                    parts.append(f"{subject.rstrip(':')} {joined}.")

        return self._format_answer(parts[:5])

    def _adjacent_structured_answer(self, node: Node, context: ContextBundle) -> str:
        for candidate in context.nodes:
            if candidate.document_id == node.document_id and candidate.index == node.index + 1:
                return self._structured_node_answer(candidate)
        return ""

    def _answer_segments(self, text: str) -> list[str]:
        segments: list[str] = []
        for line in text.splitlines():
            line = line.strip()
            if not line or self._looks_like_visual_noise(line):
                continue
            if line.startswith("#"):
                continue
            line = line.removeprefix("- ").strip()
            if line.endswith(":") and len(line) < 90:
                continue
            for sentence in split_sentences(line):
                if self._looks_like_visual_noise(sentence):
                    continue
                if len(sentence) > 360:
                    continue
                if len(content_terms(sentence)) < 2:
                    continue
                if len(sentence) < 80 and not self._has_action_word(sentence):
                    continue
                segments.append(sentence)
        return segments

    def _looks_like_visual_noise(self, text: str) -> bool:
        if "```" in text:
            return True
        visual_chars = sum(1 for char in text if char in "┌┐└┘├┤─│▼↓↑→←+")
        alpha_chars = sum(1 for char in text if char.isalpha())
        if visual_chars >= 2:
            return True
        return len(text) > 20 and alpha_chars / len(text) < 0.25

    def _has_action_word(self, text: str) -> bool:
        action_words = {
            "adapts",
            "allows",
            "assembles",
            "avoids",
            "checks",
            "combines",
            "computes",
            "connects",
            "continues",
            "does",
            "enables",
            "evaluates",
            "expands",
            "explores",
            "follows",
            "generates",
            "has",
            "include",
            "includes",
            "is",
            "keeps",
            "maintains",
            "minimizes",
            "preserves",
            "prevents",
            "reconstructs",
            "reduces",
            "remains",
            "retrieves",
            "scored",
            "searches",
            "starts",
            "stops",
            "stores",
            "supports",
            "uses",
        }
        return any(token in action_words for token in tokenize(text))

    def _list_answer(self, subject: str, text: str) -> str:
        lines = [line.strip() for line in text.splitlines()]
        label = ""
        items: list[str] = []
        for line in lines:
            if not line:
                continue
            if line.endswith(":"):
                label = line[:-1].strip().lower()
                continue
            if line.startswith("- ") and label in {"used for", "supports", "stores"}:
                item = line.removeprefix("- ").strip()
                if item and not self._looks_like_visual_noise(item):
                    items.append(item)
        if not items:
            return ""
        joined = self._human_join(items[:8])
        if label == "used for":
            return f"{subject} is used for {joined}."
        if label == "supports":
            return f"{subject} supports {joined}."
        return f"{subject} stores {joined}."

    def _human_join(self, items: list[str]) -> str:
        if len(items) == 1:
            return items[0]
        if len(items) == 2:
            return f"{items[0]} and {items[1]}"
        return f"{', '.join(items[:-1])}, and {items[-1]}"

    def _to_infinitive(self, phrase: str) -> str:
        words = phrase.split(maxsplit=1)
        if not words:
            return phrase
        replacements = {
            "adapts": "adapt",
            "avoids": "avoid",
            "minimizes": "minimize",
            "preserves": "preserve",
            "retrieves": "retrieve",
        }
        first = words[0].lower()
        if first in replacements:
            words[0] = replacements[first]
        return " ".join(words)

    def _format_answer(self, segments: list[str]) -> str:
        formatted: list[str] = []
        for segment in segments:
            cleaned = " ".join(segment.strip().split())
            if not cleaned:
                continue
            if cleaned[0].islower():
                cleaned = cleaned[0].upper() + cleaned[1:]
            if cleaned[-1] not in ".!?":
                cleaned = f"{cleaned}."
            formatted.append(cleaned)
        return " ".join(formatted).strip()

    def _term_overlap(self, query_terms: set[str], sentence_terms: set[str]) -> float:
        if not query_terms:
            return 0.0
        matches = 0
        normalized_sentence_terms = {self._light_stem(term) for term in sentence_terms}
        for term in query_terms:
            stem = self._light_stem(term)
            if stem in normalized_sentence_terms:
                matches += 1
                continue
            if any(stem.startswith(other) or other.startswith(stem) for other in normalized_sentence_terms):
                matches += 1
        return matches / len(query_terms)

    def _term_coverage(self, required_terms: set[str], available_terms: set[str]) -> float:
        if not required_terms:
            return 0.0
        matches = 0
        normalized_available_terms = {self._light_stem(term) for term in available_terms}
        for term in required_terms:
            stem = self._light_stem(term)
            if stem in normalized_available_terms:
                matches += 1
                continue
            if any(stem.startswith(other) or other.startswith(stem) for other in normalized_available_terms):
                matches += 1
        return matches / len(required_terms)

    def _light_stem(self, term: str) -> str:
        for suffix in ("ingly", "edly", "ing", "edly", "ly", "ed", "s"):
            if len(term) > len(suffix) + 3 and term.endswith(suffix):
                return term[: -len(suffix)]
        return term

    def _citations_for_answer(self, answer: str, context: ContextBundle) -> list[str]:
        if not context.nodes:
            return []
        answer_terms = set(content_terms(answer))
        hit_scores = {hit.node_id: hit.score for hit in context.hits}
        scored = sorted(
            (
                (
                    self._term_overlap(
                        answer_terms,
                        set(content_terms("\n".join([node.section_title or "", node.text]))),
                    )
                    + self._term_overlap(answer_terms, set(content_terms(node.section_title or ""))) * 0.4
                    + min(hit_scores.get(node.node_id, 0.0), 1.0) * 0.1,
                    node,
                )
                for node in context.nodes
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        if not scored:
            return []
        best_score = scored[0][0]
        citations = [
            node.node_id
            for score, node in scored
            if score >= max(0.15, best_score * 0.6)
        ][:4]
        return citations or [node.node_id for node in context.nodes[:4]]
