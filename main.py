"""CLI entry point for the refactored GroundTruth starter project."""
from __future__ import annotations

import argparse
from pathlib import Path

from app.generator import format_retrieval_results, local_answer, openai_answer
from app.retriever import build_index, load_index, retrieve


def cmd_build(args: argparse.Namespace) -> None:
    """Handle the build subcommand."""
    build_index(
        docs_dir=Path(args.docs_dir),
        out_path=Path(args.index_path),
        chunk_size=args.chunk_size,
        overlap=args.overlap,
    )


def cmd_query(args: argparse.Namespace) -> None:
    """Handle the query subcommand."""
    index_obj = load_index(Path(args.index_path))
    retrieved = retrieve(index_obj, args.question, top_k=args.top_k)
    answer = (
        openai_answer(args.question, retrieved, model=args.model)
        if args.use_openai
        else local_answer(args.question, retrieved)
    )
    print(format_retrieval_results(args.question, retrieved, answer))


def build_parser() -> argparse.ArgumentParser:
    """Create the GroundTruth CLI parser."""
    parser = argparse.ArgumentParser(description="GroundTruth CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser_ = subparsers.add_parser("build", help="Build a local TF-IDF retrieval index from PDFs")
    build_parser_.add_argument("--docs_dir", required=True, help="Folder containing course PDFs")
    build_parser_.add_argument("--index_path", default="./artifacts/groundtruth_index.pkl")
    build_parser_.add_argument("--chunk_size", type=int, default=250)
    build_parser_.add_argument("--overlap", type=int, default=40)
    build_parser_.set_defaults(func=cmd_build)

    query_parser = subparsers.add_parser("query", help="Query the local retrieval index")
    query_parser.add_argument("--index_path", default="./artifacts/groundtruth_index.pkl")
    query_parser.add_argument("--question", required=True)
    query_parser.add_argument("--top_k", type=int, default=3)
    query_parser.add_argument(
        "--use_openai",
        action="store_true",
        help="Use GPT-4o-mini if OPENAI_API_KEY is set",
    )
    query_parser.add_argument("--model", default="gpt-4o-mini")
    query_parser.set_defaults(func=cmd_query)

    return parser


if __name__ == "__main__":
    cli = build_parser()
    cli_args = cli.parse_args()
    cli_args.func(cli_args)
