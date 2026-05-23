from __future__ import annotations

from dataclasses import dataclass

from pagerag.core.models import Document, Node
from pagerag.core.text import (
    clean_heading,
    estimate_tokens,
    looks_like_heading,
    split_paragraphs,
    split_sentences,
)


@dataclass(slots=True)
class SemanticChunker:
    target_tokens: int = 220
    max_tokens: int = 360
    overlap_sentences: int = 1

    def chunk(self, document: Document) -> list[Node]:
        paragraphs = split_paragraphs(document.text)
        chunks: list[Node] = []
        section_title = document.title
        document_heading = document.metadata.get("document_heading") or document.title
        buffer: list[str] = []
        buffer_is_only_overlap = False

        def flush(*, keep_overlap: bool = True) -> None:
            nonlocal buffer, buffer_is_only_overlap
            text = "\n\n".join(buffer).strip()
            if not text:
                return
            index = len(chunks)
            chunks.append(
                Node(
                    node_id=f"{document.document_id}:chunk:{index:04d}",
                    document_id=document.document_id,
                    text=text,
                    kind="chunk",
                    index=index,
                    section_title=section_title,
                    metadata={
                        "token_count": estimate_tokens(text),
                        "document_heading": document_heading,
                    },
                )
            )
            overlap = self._overlap_text(text) if keep_overlap else ""
            buffer = [overlap] if overlap else []
            buffer_is_only_overlap = bool(overlap)

        for paragraph in paragraphs:
            if looks_like_heading(paragraph):
                if buffer and not buffer_is_only_overlap:
                    flush(keep_overlap=False)
                    buffer = []
                    buffer_is_only_overlap = False
                heading = clean_heading(paragraph)
                if document_heading == document.title:
                    document_heading = heading
                section_title = heading
                continue

            projected = estimate_tokens("\n\n".join([*buffer, paragraph]))
            if buffer and projected > self.max_tokens:
                flush()
            buffer.append(paragraph)
            buffer_is_only_overlap = False
            if estimate_tokens("\n\n".join(buffer)) >= self.target_tokens:
                flush()

        if buffer and not buffer_is_only_overlap:
            flush(keep_overlap=False)

        for index, node in enumerate(chunks):
            if index:
                node.prev_node_id = chunks[index - 1].node_id
            if index < len(chunks) - 1:
                node.next_node_id = chunks[index + 1].node_id
        return chunks

    def _overlap_text(self, text: str) -> str:
        if self.overlap_sentences <= 0:
            return ""
        sentences = split_sentences(text)
        return " ".join(sentences[-self.overlap_sentences :])
