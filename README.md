# PageRAG

PageRAG is a local prototype of an **Adaptive Recursive GraphRAG** system. Instead of only returning top-k chunks, it retrieves seed chunks with hybrid search and then expands through a document graph to reconstruct connected context.

The current version is `v0.1`: a single-document local foundation with no hosted service requirement.

## What It Does

- Parses Markdown, TXT, HTML, and optionally PDF files.
- Creates semantic chunks with section metadata.
- Builds an in-memory graph with sequential, semantic, and hierarchical edges.
- Supports pluggable embeddings: local hash fallback, OpenAI, Ollama, and sentence-transformers.
- Selects seed nodes, then recursively expands through graph neighbors.
- Assembles ordered context and returns a simple extractive answer with citations.

## Project Layout

```text
src/pagerag/
  app/          Orchestration engine
  chunking/     Semantic chunk creation
  context/      Context planning and assembly
  core/         Shared models, text helpers, embeddings
  graph/        Knowledge graph construction
  ingestion/    Document parsing
  interfaces/   CLI and API entrypoints
  retrieval/    Hybrid retrieval, indexes, traversal

knowledge_base/  Architecture and project notes
tests/           Unit tests
```

## Setup

From the project root:

```bash
cd /home/harsh/projects/pagerag
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For cleaner imports and the `pagerag` console command:

```bash
pip install -e .
```

The core CLI can also run without editable install by setting `PYTHONPATH=src`.

## Run With CLI

Ask a question against a document:

```bash
PYTHONPATH=src python -m pagerag.interfaces.cli ask knowledge_base/architectures.md "What is recursive graph traversal?"
```

Show the assembled retrieval context too:

```bash
PYTHONPATH=src python -m pagerag.interfaces.cli ask knowledge_base/architectures.md "What is sparse retrieval used for?" --show-context
```

Only retrieve context, without answer extraction:

```bash
PYTHONPATH=src python -m pagerag.interfaces.cli search knowledge_base/architectures.md "hybrid retrieval"
```

If you installed the project with `pip install -e .`, you can use:

```bash
pagerag ask knowledge_base/architectures.md "What is recursive graph traversal?"
```

## Embedding Providers

The default provider is `hash`, a deterministic local fallback. It is useful for development, but real embedding models should improve retrieval quality.

### Local Hash Fallback

```bash
PYTHONPATH=src python -m pagerag.interfaces.cli ask knowledge_base/architectures.md \
  "What does document parsing extract?" \
  --embed-provider hash
```

### OpenAI Embeddings

Set your API key:

```bash
export OPENAI_API_KEY="your_api_key"
```

Run with OpenAI:

```bash
PYTHONPATH=src python -m pagerag.interfaces.cli ask knowledge_base/architectures.md \
  "What does document parsing extract?" \
  --embed-provider openai \
  --embed-model text-embedding-3-small
```

You can also use environment variables:

```bash
export PAGERAG_EMBED_PROVIDER=openai
export PAGERAG_EMBED_MODEL=text-embedding-3-small
```

For OpenAI-compatible endpoints:

```bash
export PAGERAG_EMBED_BASE_URL="https://your-compatible-endpoint/v1"
```

### Ollama Embeddings

Start Ollama and make sure an embedding model is available, for example:

```bash
ollama pull nomic-embed-text
```

Run with Ollama:

```bash
PYTHONPATH=src python -m pagerag.interfaces.cli ask knowledge_base/architectures.md \
  "What does document parsing extract?" \
  --embed-provider ollama \
  --embed-model nomic-embed-text
```

Optional environment variables:

```bash
export PAGERAG_EMBED_PROVIDER=ollama
export PAGERAG_EMBED_MODEL=nomic-embed-text
export PAGERAG_EMBED_BASE_URL=http://localhost:11434
```

### Sentence Transformers

Use a local Hugging Face/sentence-transformers model:

```bash
PYTHONPATH=src python -m pagerag.interfaces.cli ask knowledge_base/architectures.md \
  "What does document parsing extract?" \
  --embed-provider sentence-transformers \
  --embed-model sentence-transformers/all-MiniLM-L6-v2
```

Optional environment variable:

```bash
export PAGERAG_SENTENCE_TRANSFORMERS_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

## Run The API

Install requirements first, then start FastAPI:

```bash
PYTHONPATH=src uvicorn "pagerag.interfaces.api:create_app" --factory --reload
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Ingest a document:

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"path":"knowledge_base/architectures.md"}'
```

Ingest using a specific embedding provider:

```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"path":"knowledge_base/architectures.md","embedding_provider":"ollama","embedding_model":"nomic-embed-text"}'
```

Query the ingested document:

```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"document_id":"architectures","query":"What is recursive graph traversal?"}'
```

## Run Tests

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -m unittest discover -s tests -v
```

## Current Status

See [REPO_STATUS.md](REPO_STATUS.md) for the version roadmap and development log.

## Notes

- PDF parsing requires `pypdf`, included in `requirements.txt`.
- The default embedding provider is a deterministic local fallback for development.
- LLM answer generation, Qdrant persistence, stronger reranking, and multi-document retrieval are planned for later versions.
