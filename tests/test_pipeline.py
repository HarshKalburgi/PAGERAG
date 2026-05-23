from __future__ import annotations

import unittest

from pagerag import PageRAG
from pagerag.core import EdgeType, HashingEmbedder, create_embedder


SAMPLE_DOCUMENT = """
# Adaptive Recursive GraphRAG System

Adaptive recursive retrieval starts with seed nodes found by hybrid search.
The system then explores previous chunks, next chunks, semantic neighbors, and hierarchy links.
Each hop is rescored so irrelevant branches stop early.

## Context Reconstruction

Context reconstruction assembles connected evidence in reading order.
It removes duplicates, keeps important definitions, and respects the token budget.
The final context should explain the concept completely enough for an answer.

## Sparse Retrieval

Sparse retrieval is useful for exact keywords, numbers, formulas, and identifiers.
It complements dense vector search when a query contains rare terms.

## Semantic Edges

Chunks with similar meaning are connected.
This allows retrieval across:

- related sections
- repeated concepts
- distributed explanations

## Reference Edges

Used for:

- citations
- references
- figures

## Document Parsing

Supported formats:

- PDF
- DOCX
- TXT

The parser extracts:

- raw text
- page information
- headings
- sections

## Seed Node Selection

The best candidate nodes are selected.

#### Selection considers:

- semantic similarity
- keyword matching
- metadata relevance
- structural position
"""


class PageRAGPipelineTest(unittest.TestCase):
    def test_default_embedder_is_local_hashing_provider(self) -> None:
        embedder = create_embedder("hash", dimensions=64)

        self.assertIsInstance(embedder, HashingEmbedder)
        self.assertLessEqual(max(embedder.embed("semantic retrieval").keys()), 63)

    def test_builds_graph_with_sequential_and_hierarchical_edges(self) -> None:
        engine = PageRAG.from_text(SAMPLE_DOCUMENT, title="Architecture")
        edge_types = {edge.edge_type for edge in engine.graph.edges}

        self.assertGreaterEqual(len(engine.graph.chunk_nodes()), 2)
        self.assertIn(EdgeType.SEQUENTIAL, edge_types)
        self.assertIn(EdgeType.HIERARCHICAL, edge_types)

    def test_retrieves_recursive_traversal_context(self) -> None:
        engine = PageRAG.from_text(SAMPLE_DOCUMENT, title="Architecture")
        response = engine.ask("How does recursive retrieval expand context?")

        self.assertIn("seed nodes", response.context.text)
        self.assertTrue(response.citations)
        self.assertGreater(response.context.token_count, 0)

    def test_sparse_terms_can_find_exact_identifier_context(self) -> None:
        engine = PageRAG.from_text(SAMPLE_DOCUMENT, title="Architecture")
        response = engine.ask("What is sparse retrieval useful for formulas?")

        self.assertIn("formulas", response.context.text.lower())
        self.assertIn("Sparse retrieval", response.answer)

    def test_section_title_query_prefers_matching_section(self) -> None:
        engine = PageRAG.from_text(SAMPLE_DOCUMENT, title="Architecture")
        response = engine.ask("What are semantic edges used for?")

        self.assertIn("similar meaning", response.answer)
        self.assertIn("related sections", response.answer)
        self.assertNotIn("citations", response.answer.lower())

    def test_list_style_section_is_answered_cleanly(self) -> None:
        engine = PageRAG.from_text(SAMPLE_DOCUMENT, title="Architecture")
        response = engine.ask("What does document parsing extract?")

        self.assertIn("raw text", response.answer)
        self.assertIn("page information", response.answer)
        self.assertIn("Document Parsing supports", response.answer)

    def test_adjacent_detail_section_can_complete_short_answer(self) -> None:
        engine = PageRAG.from_text(SAMPLE_DOCUMENT, title="Architecture")
        response = engine.ask("What is seed node selection?")

        self.assertIn("best candidate nodes", response.answer)
        self.assertIn("semantic similarity", response.answer)

    def test_supported_documents_phrase_maps_to_supported_formats(self) -> None:
        engine = PageRAG.from_text(SAMPLE_DOCUMENT, title="Architecture")
        response = engine.ask("can you get me the supported documents")

        self.assertIn("PDF", response.answer)
        self.assertIn("DOCX", response.answer)
        self.assertIn("TXT", response.answer)
        self.assertIn("Document Parsing", response.answer)

    def test_document_title_query_returns_core_system_summary(self) -> None:
        engine = PageRAG.from_text(SAMPLE_DOCUMENT, title="Architecture")
        response = engine.ask("Adaptive Recursive GraphRAG System?")

        self.assertIn("Adaptive recursive retrieval", response.answer)
        self.assertNotIn("This is the core intelligence layer", response.answer)


if __name__ == "__main__":
    unittest.main()
