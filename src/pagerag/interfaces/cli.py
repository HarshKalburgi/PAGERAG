from __future__ import annotations

import argparse
import sys

from pagerag.app import PageRAG
from pagerag.core import create_embedder


def add_embedding_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--embed-provider",
        choices=["hash", "openai", "ollama", "sentence-transformers"],
        help="Embedding provider. Defaults to PAGERAG_EMBED_PROVIDER or hash.",
    )
    parser.add_argument("--embed-model", help="Embedding model name for OpenAI, Ollama, or sentence-transformers.")
    parser.add_argument("--embed-base-url", help="Provider base URL, useful for Ollama or OpenAI-compatible APIs.")
    parser.add_argument("--embed-dimensions", type=int, help="Hashing embedder dimensions.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pagerag", description="Local PageRAG prototype CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ask_parser = subparsers.add_parser("ask", help="Ask a question against one document")
    ask_parser.add_argument("path", help="Path to a TXT, Markdown, HTML, or optional PDF document")
    ask_parser.add_argument("query", help="Question to ask")
    ask_parser.add_argument("--show-context", action="store_true", help="Print assembled context")
    add_embedding_args(ask_parser)

    search_parser = subparsers.add_parser("search", help="Show retrieved context without answer extraction")
    search_parser.add_argument("path", help="Path to a TXT, Markdown, HTML, or optional PDF document")
    search_parser.add_argument("query", help="Search query")
    add_embedding_args(search_parser)

    args = parser.parse_args(argv)

    try:
        embedder = create_embedder(
            args.embed_provider,
            model=args.embed_model,
            base_url=args.embed_base_url,
            dimensions=args.embed_dimensions,
        )
        engine = PageRAG.from_path(args.path, embedder=embedder)
        if args.command == "ask":
            response = engine.ask(args.query)
            print(response.answer)
            print()
            print("Citations:")
            for citation in response.citations:
                print(f"- {citation}")
            if args.show_context:
                print()
                print("Context:")
                print(response.context.text)
            return 0

        if args.command == "search":
            context = engine.search(args.query)
            print(context.text)
            return 0
    except Exception as exc:  # pragma: no cover - CLI boundary
        print(f"pagerag: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
