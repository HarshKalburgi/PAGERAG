from __future__ import annotations

from pathlib import Path

from pagerag.core.models import Document
from pagerag.core.text import html_to_text, normalize_whitespace, stable_slug


class DocumentParser:
    def parse_path(self, path: str | Path, document_id: str | None = None) -> Document:
        source = Path(path)
        suffix = source.suffix.lower()
        if suffix == ".pdf":
            text = self._parse_pdf(source)
        elif suffix in {".html", ".htm"}:
            text = html_to_text(source.read_text(encoding="utf-8"))
        elif suffix in {".txt", ".md", ".markdown"}:
            text = source.read_text(encoding="utf-8")
        else:
            raise ValueError(f"Unsupported document format: {suffix or '<none>'}")

        title = source.stem.replace("_", " ").replace("-", " ").strip() or "Untitled"
        return Document(
            document_id=document_id or stable_slug(source.stem),
            source=source,
            title=title,
            text=normalize_whitespace(text),
            metadata={"format": suffix.lstrip("."), "path": str(source)},
        )

    def parse_text(
        self,
        text: str,
        *,
        title: str = "Untitled",
        document_id: str | None = None,
        source: str = "memory",
    ) -> Document:
        return Document(
            document_id=document_id or stable_slug(title),
            source=source,
            title=title,
            text=normalize_whitespace(text),
            metadata={"format": "text"},
        )

    def _parse_pdf(self, path: Path) -> str:
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError(
                "PDF parsing requires the optional dependency 'pypdf'. "
                "Install with: pip install 'pagerag[pdf]'"
            ) from exc

        reader = PdfReader(str(path))
        pages: list[str] = []
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages.append(f"\n\n[Page {page_number}]\n{page_text}")
        return "\n".join(pages)
