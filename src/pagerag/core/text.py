from __future__ import annotations

import re
from html.parser import HTMLParser

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+(?:[-'][A-Za-z0-9_]+)?")
SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "does",
    "for",
    "from",
    "get",
    "has",
    "have",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "system",
    "that",
    "the",
    "this",
    "to",
    "use",
    "used",
    "uses",
    "using",
    "me",
    "please",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "you",
}


def normalize_whitespace(text: str) -> str:
    return re.sub(r"[ \t]+", " ", text.replace("\r\n", "\n").replace("\r", "\n")).strip()


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_RE.finditer(text)]


def content_terms(text: str) -> list[str]:
    return [token for token in tokenize(text) if token not in STOPWORDS and len(token) > 1]


def expand_query(text: str) -> str:
    """Add lightweight retrieval synonyms for user phrasing.

    This keeps v0.1 dependency-free while avoiding brittle exact-word matching.
    """

    terms = set(tokenize(text))
    expanded = [text]
    wants_supported_documents = (
        any(term.startswith("support") for term in terms)
        and any(term in terms for term in {"document", "documents", "doc", "docs", "file", "files"})
    )
    if wants_supported_documents:
        expanded.append("supported formats supported file types document parsing PDF DOCX TXT Markdown HTML")

    if any(term in terms for term in {"format", "formats", "file", "files", "type", "types"}):
        expanded.append("supported formats document parsing")

    if {"adaptive", "recursive"} & terms and ("graphrag" in terms or "rag" in terms):
        expanded.append(
            "Adaptive Recursive GraphRAG System Core Vision complete system idea development vision"
        )

    return " ".join(expanded)


def estimate_tokens(text: str) -> int:
    return len(tokenize(text))


def split_sentences(text: str) -> list[str]:
    text = normalize_whitespace(text)
    if not text:
        return []
    return [part.strip() for part in SENTENCE_END_RE.split(text) if part.strip()]


def split_paragraphs(text: str) -> list[str]:
    text = normalize_whitespace(text)
    if not text:
        return []

    blocks: list[str] = []
    buffer: list[str] = []
    code_buffer: list[str] = []
    in_code = False

    def flush_buffer() -> None:
        if buffer:
            blocks.append("\n".join(buffer).strip())
            buffer.clear()

    def flush_code() -> None:
        if code_buffer:
            blocks.append("\n".join(code_buffer).strip())
            code_buffer.clear()

    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if line.startswith("```"):
            if in_code:
                code_buffer.append(line)
                flush_code()
                in_code = False
            else:
                flush_buffer()
                code_buffer.append(line)
                in_code = True
            continue

        if in_code:
            code_buffer.append(line)
            continue

        if not line:
            flush_buffer()
            continue

        if line in {"---", "***", "___"}:
            flush_buffer()
            continue

        if _is_heading_line(line):
            flush_buffer()
            blocks.append(line)
            continue

        buffer.append(line)

    flush_buffer()
    flush_code()
    return [block for block in blocks if block]


def looks_like_heading(paragraph: str) -> bool:
    stripped = paragraph.strip()
    if not stripped:
        return False
    if "\n" in stripped:
        return False
    if stripped.startswith(("-", "*", "+", "```", "│", "┌", "└", "▼")):
        return False
    if _is_heading_line(stripped):
        return True
    if len(stripped) > 90 or stripped.endswith((".", ":", ";", ",")):
        return False
    if re.match(r"^\d+(?:\.\d+)*\.?\s+[A-Z]", stripped):
        return True
    words = stripped.split()
    if 1 <= len(words) <= 10:
        alpha_words = [word for word in words if any(char.isalpha() for char in word)]
        titleish = sum(1 for word in alpha_words if word[:1].isupper())
        return bool(alpha_words) and titleish / len(alpha_words) >= 0.6
    return False


def _is_heading_line(line: str) -> bool:
    return bool(
        re.match(r"^#{1,6}\s+\S+", line)
        or re.match(r"^\d+(?:\.\d+)*\.?\s+[A-Z]", line)
    )


def clean_heading(paragraph: str) -> str:
    paragraph = re.sub(r"^#{1,6}\s+", "", paragraph.strip())
    paragraph = re.sub(r"^\d+(?:\.\d+)*\.?\s+", "", paragraph)
    return paragraph.strip()


def stable_slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "untitled"


class _TextHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript"}:
            self._skip_depth += 1
        if tag in {"p", "br", "div", "section", "article", "h1", "h2", "h3", "h4", "li"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript"} and self._skip_depth:
            self._skip_depth -= 1
        if tag in {"p", "div", "section", "article", "h1", "h2", "h3", "h4", "li"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextHTMLParser()
    parser.feed(html)
    return normalize_whitespace(" ".join(parser.parts))
