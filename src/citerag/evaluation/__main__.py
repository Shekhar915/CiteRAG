import argparse
import sys
from pathlib import Path

from citerag.agent.pipeline import QAPipeline
from citerag.core.config import Settings, get_settings
from citerag.evaluation.dataset import load_golden
from citerag.evaluation.runner import HashingEmbedder, evaluate, passes_gate
from citerag.retrieval.bm25 import BM25Index
from citerag.retrieval.hybrid import hybrid_search
from citerag.retrieval.vectorstore import InMemoryVectorStore


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrieval on the golden set.")
    parser.add_argument("--corpus", type=Path, default=Path("evals/corpus"))
    parser.add_argument("--golden", type=Path, default=Path("evals/golden.jsonl"))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--min-hit-rate", type=float, default=0.8)
    parser.add_argument("--min-mrr", type=float, default=0.6)
    parser.add_argument("--output", type=Path, help="also write the report as JSON to this file")
    parser.add_argument("--gemini", action="store_true", help="use real Gemini embeddings")
    args = parser.parse_args(argv)
    if args.k < 1:
        print("error: --k must be at least 1")
        return 2

    if args.gemini:
        from citerag.retrieval.embeddings import build_embedder

        settings = get_settings()
        embedder = build_embedder(settings)
    else:
        settings = Settings(_env_file=None)
        embedder = HashingEmbedder()

    pipeline = QAPipeline(
        embedder=embedder, store=InMemoryVectorStore(), bm25=BM25Index(), llm=None, settings=settings
    )
    if not args.corpus.is_dir():
        print(f"error: corpus folder not found: {args.corpus}")
        return 2
    for path in sorted(args.corpus.iterdir()):
        if not path.is_file():
            continue
        try:
            pipeline.ingest(path)
        except ValueError as exc:
            print(f"skipped {path.name}: {exc}")

    def retrieve(question: str, k: int):
        return hybrid_search(question, pipeline.embedder, pipeline.store, pipeline.bm25, top_k=k)

    if not args.golden.is_file():
        print(f"error: golden file not found: {args.golden}")
        return 2
    report = evaluate(retrieve, load_golden(args.golden), k=args.k)
    print(report.format())
    if args.output:
        args.output.write_text(report.to_json(), encoding="utf-8")
    if not passes_gate(report, args.min_hit_rate, args.min_mrr):
        print("FAIL: below the regression threshold")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
