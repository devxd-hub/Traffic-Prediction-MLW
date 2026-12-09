"""Vector Storage, Semantic/Hybrid Retrieval, Metadata Filtering, and Evaluation (B11–B16)."""

from .evaluation import (
    DEFAULT_RETRIEVAL_EVAL_JSON,
    DEFAULT_RETRIEVAL_EVAL_MD,
    RETRIEVAL_EVAL_BENCHMARK,
    RetrievalEvalCase,
    evaluate_retrieval_mode,
    run_retrieval_evaluation,
    verify_metadata_filtering,
)
from .retriever import (
    BM25LexicalIndex,
    KnowledgeRetriever,
    MetadataFilter,
    RetrievedChunk,
)
from .vector_store import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_QDRANT_PATH,
    IndexingReport,
    LocalQdrantStore,
    build_or_update_knowledge_index,
)

__all__ = [
    "BM25LexicalIndex",
    "DEFAULT_COLLECTION_NAME",
    "DEFAULT_QDRANT_PATH",
    "DEFAULT_RETRIEVAL_EVAL_JSON",
    "DEFAULT_RETRIEVAL_EVAL_MD",
    "IndexingReport",
    "KnowledgeRetriever",
    "LocalQdrantStore",
    "MetadataFilter",
    "RETRIEVAL_EVAL_BENCHMARK",
    "RetrievalEvalCase",
    "RetrievedChunk",
    "build_or_update_knowledge_index",
    "evaluate_retrieval_mode",
    "run_retrieval_evaluation",
    "verify_metadata_filtering",
]
