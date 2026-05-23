from __future__ import annotations

import hashlib
import json
import math
import os
import urllib.error
import urllib.request
from collections import Counter
from typing import Protocol

from pagerag.core.text import content_terms

SparseVector = dict[int, float]


class Embedder(Protocol):
    def embed(self, text: str) -> SparseVector:
        ...


class HashingEmbedder:
    """Small deterministic embedding fallback for local development.

    This is not a replacement for production embeddings. It gives v0.1 a
    zero-dependency semantic-ish signal so the graph traversal can be tested.
    """

    def __init__(self, dimensions: int = 512) -> None:
        self.dimensions = dimensions

    def embed(self, text: str) -> SparseVector:
        terms = content_terms(text)
        features = terms + [f"{left}_{right}" for left, right in zip(terms, terms[1:])]
        counts = Counter(self._bucket(feature) for feature in features)
        norm = math.sqrt(sum(value * value for value in counts.values()))
        if not norm:
            return {}
        return {bucket: value / norm for bucket, value in counts.items()}

    def _bucket(self, value: str) -> int:
        digest = hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self.dimensions


class OpenAIEmbedder:
    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("OpenAI embeddings require: pip install openai") from exc

        self.model = (
            model
            or os.getenv("PAGERAG_OPENAI_MODEL")
            or os.getenv("PAGERAG_EMBED_MODEL")
            or "text-embedding-3-small"
        )
        kwargs: dict[str, str] = {}
        if api_key or os.getenv("OPENAI_API_KEY"):
            kwargs["api_key"] = api_key or os.environ["OPENAI_API_KEY"]
        configured_base_url = (
            base_url or os.getenv("PAGERAG_OPENAI_BASE_URL") or os.getenv("PAGERAG_EMBED_BASE_URL")
        )
        if configured_base_url:
            kwargs["base_url"] = configured_base_url
        self.client = OpenAI(**kwargs)

    def embed(self, text: str) -> SparseVector:
        response = self.client.embeddings.create(model=self.model, input=text)
        return dense_to_sparse(response.data[0].embedding)


class OllamaEmbedder:
    def __init__(
        self,
        *,
        model: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.model = (
            model
            or os.getenv("PAGERAG_OLLAMA_MODEL")
            or os.getenv("PAGERAG_EMBED_MODEL")
            or "nomic-embed-text"
        )
        self.base_url = (
            base_url
            or os.getenv("PAGERAG_OLLAMA_URL")
            or os.getenv("PAGERAG_EMBED_BASE_URL")
            or "http://localhost:11434"
        ).rstrip("/")
        self.timeout = timeout

    def embed(self, text: str) -> SparseVector:
        try:
            data = self._post_json("/api/embed", {"model": self.model, "input": text})
            embeddings = data.get("embeddings")
            if embeddings:
                return dense_to_sparse(embeddings[0])
        except RuntimeError:
            pass

        data = self._post_json("/api/embeddings", {"model": self.model, "prompt": text})
        embedding = data.get("embedding")
        if not embedding:
            raise RuntimeError("Ollama did not return an embedding vector.")
        return dense_to_sparse(embedding)

    def _post_json(self, path: str, payload: dict[str, str]) -> dict[str, object]:
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Could not reach Ollama at {self.base_url}. "
                "Start Ollama and make sure the embedding model is available."
            ) from exc


class SentenceTransformerEmbedder:
    def __init__(self, *, model: str | None = None) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers embeddings require: pip install sentence-transformers"
            ) from exc

        self.model_name = (
            model
            or os.getenv("PAGERAG_SENTENCE_TRANSFORMERS_MODEL")
            or os.getenv("PAGERAG_EMBED_MODEL")
            or "sentence-transformers/all-MiniLM-L6-v2"
        )
        self.model = SentenceTransformer(self.model_name)

    def embed(self, text: str) -> SparseVector:
        vector = self.model.encode(text, normalize_embeddings=True)
        return dense_to_sparse(vector.tolist() if hasattr(vector, "tolist") else vector)


def create_embedder(
    provider: str | None = None,
    *,
    model: str | None = None,
    base_url: str | None = None,
    dimensions: int | None = None,
) -> Embedder:
    provider_name = (provider or os.getenv("PAGERAG_EMBED_PROVIDER") or "hash").lower()
    provider_name = provider_name.replace("_", "-")

    if provider_name in {"hash", "hashing", "local"}:
        return HashingEmbedder(dimensions=dimensions or int(os.getenv("PAGERAG_HASH_DIMENSIONS", "512")))
    if provider_name == "openai":
        return OpenAIEmbedder(model=model, base_url=base_url)
    if provider_name == "ollama":
        return OllamaEmbedder(model=model, base_url=base_url)
    if provider_name in {"sentence-transformers", "sentence-transformer", "sbert"}:
        return SentenceTransformerEmbedder(model=model)
    raise ValueError(
        "Unknown embedding provider. Use one of: hash, openai, ollama, sentence-transformers."
    )


def dense_to_sparse(values: list[float] | tuple[float, ...]) -> SparseVector:
    norm = math.sqrt(sum(float(value) * float(value) for value in values))
    if not norm:
        return {}
    return {index: float(value) / norm for index, value in enumerate(values) if value}


def cosine(left: SparseVector, right: SparseVector) -> float:
    if not left or not right:
        return 0.0
    if len(left) > len(right):
        left, right = right, left
    return sum(value * right.get(index, 0.0) for index, value in left.items())
