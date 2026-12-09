"""Retrieval Reranking & Context Selection Pipeline (B17–B18)."""

from .context_selector import (
    ContextSelectionConfig,
    SelectedContextBundle,
    select_context_chunks,
)
from .reranker import (
    CrossEncoderReranker,
    DEFAULT_CROSS_ENCODER_MODEL,
    DEFAULT_RERANKER_BENCHMARK_JSON,
    DEFAULT_RERANKER_ENABLED,
    RerankerConfig,
    compare_reranker_vs_baseline,
    retrieve_with_optional_rerank,
)

__all__ = [
    "ContextSelectionConfig",
    "CrossEncoderReranker",
    "DEFAULT_CROSS_ENCODER_MODEL",
    "DEFAULT_RERANKER_BENCHMARK_JSON",
    "DEFAULT_RERANKER_ENABLED",
    "RerankerConfig",
    "SelectedContextBundle",
    "compare_reranker_vs_baseline",
    "retrieve_with_optional_rerank",
    "select_context_chunks",
]
