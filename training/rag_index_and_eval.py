"""Reproducible CLI for ROADGUARD Group B B8–B16 (Chunking, Embedding, Indexing & Evaluation).

Usage:
    python -B -m training.rag_index_and_eval [--rebuild]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.rag.retrieval import (  # noqa: E402
    KnowledgeRetriever,
    build_or_update_knowledge_index,
    run_retrieval_evaluation,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run ROADGUARD B8-B16 Chunking, Embedding, Qdrant Indexing, and Retrieval Evaluation."
    )
    parser.add_argument("--rebuild", action="store_true", help="Recompute embeddings and recreate Qdrant collection from scratch.")
    parser.add_argument("--skip-eval", action="store_true", help="Run chunking/embedding/indexing only.")
    args = parser.parse_args()

    index_res = build_or_update_knowledge_index(rebuild=bool(args.rebuild))
    print("=== B8-B12 CHUNKING, EMBEDDING & INDEXING ===")
    print(json.dumps(index_res, indent=2))

    if not args.skip_eval:
        with KnowledgeRetriever() as retriever:
            eval_res = run_retrieval_evaluation(retriever)
        print("=== B16 RETRIEVAL EVALUATION (SEMANTIC VS HYBRID) ===")
        print(json.dumps({
            "semantic_only": eval_res["semantic_only"]["metrics"],
            "hybrid_rrf": eval_res["hybrid_rrf"]["metrics"],
            "metadata_filtering": eval_res["metadata_filtering_verification"],
        }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
