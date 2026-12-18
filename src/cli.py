from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Optional

from .config import Settings
from .service import RAGService


def _common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data-dir", help="Directory containing PDF files")
    parser.add_argument(
        "--storage-dir",
        help="Root directory for the unified corpus, summaries and manifest",
    )
    parser.add_argument("--log-level", help="Logging level, e.g. INFO or DEBUG")


def _settings_from_args(args: argparse.Namespace) -> Settings:
    settings = Settings.from_env()
    updates = {}
    if getattr(args, "data_dir", None):
        updates["data_dir"] = Path(args.data_dir)
    if getattr(args, "storage_dir", None):
        root = Path(args.storage_dir)
        updates.update(
            {
                "storage_dir": root,
                "corpus_dir": root / "corpus",
                "summaries_dir": root / "summaries",
                "corpus_manifest": root / "corpus_manifest.json",
            }
        )
    if getattr(args, "log_level", None):
        updates["log_level"] = args.log_level
    return settings.model_copy(update=updates)


def cmd_ingest(args: argparse.Namespace) -> None:
    settings = _settings_from_args(args)
    records = RAGService.build_index(settings, force=args.force)
    if not records:
        print(f"No PDFs found under {settings.data_dir}")
        return
    print(f"Built unified corpus from {len(records)} PDF(s).")
    print(f"Corpus index: {settings.corpus_dir}")
    print(f"Summaries: {settings.summaries_dir}")


def cmd_ask(args: argparse.Namespace) -> None:
    service = RAGService(_settings_from_args(args))
    answer = asyncio.run(service.ask(args.question, args.max_iterations))
    print(f"Route: {answer.route}")
    print(answer.answer)
    if answer.sources:
        print("\nSources: " + ", ".join(answer.sources))
    print(f"Elapsed: {answer.elapsed_ms} ms")


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run(
        "src.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(prog="project_pdfs_RAG")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser(
        "ingest", help="Build the unified corpus index and summaries"
    )
    _common_args(ingest_parser)
    ingest_parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild the index and regenerate all summaries",
    )
    ingest_parser.set_defaults(handler=cmd_ingest)

    ask_parser = subparsers.add_parser("ask", help="Ask one question")
    _common_args(ask_parser)
    ask_parser.add_argument("--question", required=True)
    ask_parser.add_argument("--max-iterations", type=int, default=None)
    ask_parser.set_defaults(handler=cmd_ask)

    serve_parser = subparsers.add_parser("serve", help="Start the FastAPI service")
    _common_args(serve_parser)
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8001)
    serve_parser.add_argument("--reload", action="store_true")
    serve_parser.set_defaults(handler=cmd_serve)

    args = parser.parse_args(argv)
    args.handler(args)


if __name__ == "__main__":
    main()
