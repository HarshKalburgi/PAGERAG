from __future__ import annotations

from pagerag.app import PageRAG
from pagerag.core import create_embedder


def create_app():
    try:
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel
    except ImportError as exc:  # pragma: no cover - optional dependency boundary
        raise RuntimeError(
            "The API requires optional dependencies. Install with: pip install 'pagerag[api]'"
        ) from exc

    class IngestRequest(BaseModel):
        path: str
        embedding_provider: str | None = None
        embedding_model: str | None = None
        embedding_base_url: str | None = None
        embedding_dimensions: int | None = None

    class QueryRequest(BaseModel):
        document_id: str
        query: str

    app = FastAPI(title="PageRAG API", version="0.1.0")
    engines: dict[str, PageRAG] = {}

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ingest")
    def ingest(request: IngestRequest) -> dict[str, str | int]:
        try:
            embedder = create_embedder(
                request.embedding_provider,
                model=request.embedding_model,
                base_url=request.embedding_base_url,
                dimensions=request.embedding_dimensions,
            )
            engine = PageRAG.from_path(request.path, embedder=embedder)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        engines[engine.document.document_id] = engine
        return {
            "document_id": engine.document.document_id,
            "title": engine.document.title,
            "chunks": len(engine.graph.chunk_nodes()),
        }

    @app.post("/query")
    def query(request: QueryRequest) -> dict[str, object]:
        engine = engines.get(request.document_id)
        if engine is None:
            raise HTTPException(status_code=404, detail="Document not ingested")
        response = engine.ask(request.query)
        return {
            "query": response.query,
            "answer": response.answer,
            "citations": response.citations,
            "context": response.context.text,
            "context_tokens": response.context.token_count,
        }

    return app
