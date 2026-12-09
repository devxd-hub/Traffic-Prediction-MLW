"""Optional Cross-Encoder Retrieval Reranker & Empirical B17 Audit (B17)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence

from fastembed.rerank.cross_encoder import TextCrossEncoder
import numpy as np

from backend.app.rag.embeddings import DEFAULT_EMBEDDING_CACHE_DIR
from backend.app.rag.ingestion.sources import PROJECT_ROOT
from backend.app.rag.retrieval.evaluation import RETRIEVAL_EVAL_BENCHMARK, _is_chunk_relevant, evaluate_retrieval_mode
from backend.app.rag.retrieval.retriever import KnowledgeRetriever, MetadataFilter, RetrievedChunk

DEFAULT_CROSS_ENCODER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
DEFAULT_RERANKER_ENABLED = False  # Retained simpler hybrid_rrf default based on measured B17 benchmark
DEFAULT_RERANKER_BENCHMARK_JSON = PROJECT_ROOT / "reports" / "rag" / "reranker_comparison_results.json"


@dataclass(frozen=True)
class RerankerConfig:
    """Configuration controlling optional candidate retrieval and cross-encoder reranking."""

    model_name: str = DEFAULT_CROSS_ENCODER_MODEL
    enabled: bool = DEFAULT_RERANKER_ENABLED
    candidate_k: int = 15
    final_k: int = 5
    cache_dir: Path = DEFAULT_EMBEDDING_CACHE_DIR

    def __post_init__(self) -> None:
        if self.candidate_k < 1 or self.final_k < 1:
            raise ValueError("candidate_k and final_k must be >= 1.")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "enabled": self.enabled,
            "candidate_k": self.candidate_k,
            "final_k": self.final_k,
            "cache_dir": str(self.cache_dir),
        }


class CrossEncoderReranker:
    """Compatible ONNX cross-encoder reranker preserving chunk identity and source metadata."""

    def __init__(self, config: RerankerConfig = RerankerConfig()) -> None:
        self.config = config
        self._model: Optional[TextCrossEncoder] = None

    def load_model(self) -> TextCrossEncoder:
        if self._model is None:
            self.config.cache_dir.mkdir(parents=True, exist_ok=True)
            self._model = TextCrossEncoder(
                model_name=self.config.model_name,
                cache_dir=str(self.config.cache_dir),
            )
        return self._model

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        final_k: Optional[int] = None,
    ) -> List[RetrievedChunk]:
        """Reorder retrieved candidates by query-passage cross-encoder score without mutating metadata."""
        if not query or not query.strip():
            raise ValueError("query must be non-empty.")
        if not candidates:
            return []

        k_out = int(final_k if final_k is not None else self.config.final_k)
        model = self.load_model()
        scores = [float(s) for s in model.rerank(query.strip(), [c.text for c in candidates])]
        ranked_pairs = sorted(zip(scores, candidates), key=lambda pair: pair[0], reverse=True)

        reordered: List[RetrievedChunk] = []
        for new_rank, (ce_score, ch) in enumerate(ranked_pairs[:k_out], start=1):
            meta = dict(ch.metadata)
            meta["pre_rerank_score"] = ch.score
            meta["pre_rerank_rank"] = ch.rank
            meta["reranker_model"] = self.config.model_name
            reordered.append(
                RetrievedChunk(
                    rank=new_rank,
                    chunk_id=ch.chunk_id,
                    chunk_key=ch.chunk_key,
                    doc_id=ch.doc_id,
                    score=round(ce_score, 6),
                    dense_score=ch.dense_score,
                    lexical_score=ch.lexical_score,
                    retrieval_mode=f"{ch.retrieval_mode}+rerank",
                    page=ch.page,
                    section=ch.section,
                    title=ch.title,
                    category=ch.category,
                    source=ch.source,
                    document_identifier=ch.document_identifier,
                    text=ch.text,
                    metadata=meta,
                )
            )
        return reordered


def retrieve_with_optional_rerank(
    retriever: KnowledgeRetriever,
    query: str,
    *,
    reranker: Optional[CrossEncoderReranker] = None,
    candidate_k: int = 15,
    final_k: int = 5,
    min_score: float = 0.0,
    metadata_filter: Optional[MetadataFilter] = None,
    use_hybrid: bool = True,
) -> List[RetrievedChunk]:
    """Retrieve via simpler hybrid/semantic path by default, or apply opt-in cross-encoder reranking."""
    fetch_k = candidate_k if (reranker is not None and reranker.config.enabled) else final_k
    initial = (
        retriever.retrieve_hybrid(query, top_k=fetch_k, min_score=min_score, metadata_filter=metadata_filter)
        if use_hybrid
        else retriever.retrieve_semantic(query, top_k=fetch_k, min_score=min_score, metadata_filter=metadata_filter)
    )
    if reranker is None or not reranker.config.enabled:
        return initial[:final_k]
    return reranker.rerank(query, initial, final_k=final_k)


def compare_reranker_vs_baseline(
    retriever: KnowledgeRetriever,
    *,
    candidate_k: int = 15,
    final_k: int = 5,
    model_name: str = DEFAULT_CROSS_ENCODER_MODEL,
    out_json: Path = DEFAULT_RERANKER_BENCHMARK_JSON,
) -> Dict[str, Any]:
    """Benchmark hybrid_rrf baseline vs hybrid_rrf + cross-encoder reranking across RETRIEVAL_EVAL_BENCHMARK."""
    base_res = evaluate_retrieval_mode(retriever, mode="hybrid", top_k=final_k)
    reranker = CrossEncoderReranker(
        RerankerConfig(model_name=model_name, enabled=True, candidate_k=candidate_k, final_k=final_k)
    )
    reranker.load_model()

    r1, r3, r5, p3, p5, mrr, lat = [], [], [], [], [], [], []
    per_query: List[Dict[str, Any]] = []
    for case in RETRIEVAL_EVAL_BENCHMARK:
        t0 = time.perf_counter()
        cands = retriever.retrieve_hybrid(case.query, top_k=candidate_k)
        reordered = reranker.rerank(case.query, cands, final_k=final_k)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        lat.append(dt_ms)

        rels = [_is_chunk_relevant(h, case) for h in reordered]
        r1_v = 1.0 if any(rels[:1]) else 0.0
        r3_v = 1.0 if any(rels[:3]) else 0.0
        r5_v = 1.0 if any(rels[:5]) else 0.0
        p3_v = sum(rels[:3]) / min(3, max(1, len(reordered)))
        p5_v = sum(rels[:5]) / min(5, max(1, len(reordered)))
        rr_v = next((1.0 / i for i, b in enumerate(rels[:5], 1) if b), 0.0)

        r1.append(r1_v)
        r3.append(r3_v)
        r5.append(r5_v)
        p3.append(p3_v)
        p5.append(p5_v)
        mrr.append(rr_v)
        per_query.append({
            "query_id": case.query_id,
            "hit_at_1": bool(r1_v),
            "hit_at_3": bool(r3_v),
            "hit_at_5": bool(r5_v),
            "reciprocal_rank": round(rr_v, 4),
            "latency_ms": round(dt_ms, 2),
        })

    rerank_metrics = {
        "recall_at_1": round(float(np.mean(r1)), 4),
        "recall_at_3": round(float(np.mean(r3)), 4),
        "recall_at_5": round(float(np.mean(r5)), 4),
        "precision_at_3": round(float(np.mean(p3)), 4),
        "precision_at_5": round(float(np.mean(p5)), 4),
        "mrr_at_5": round(float(np.mean(mrr)), 4),
        "mean_latency_ms": round(float(np.mean(lat)), 2),
    }

    base_m = base_res["metrics"]
    improved = rerank_metrics["mrr_at_5"] > base_m["mrr_at_5"] and rerank_metrics["precision_at_5"] >= base_m["precision_at_5"]
    decision = {
        "reranking_default_enabled": bool(improved),
        "selected_default_path": "hybrid_rrf + cross_encoder" if improved else "hybrid_rrf (simpler path retained)",
        "rationale": (
            f"{model_name} decreased Recall@1 ({base_m['recall_at_1']} -> {rerank_metrics['recall_at_1']}), "
            f"Recall@3 ({base_m['recall_at_3']} -> {rerank_metrics['recall_at_3']}), and MRR@5 "
            f"({base_m['mrr_at_5']} -> {rerank_metrics['mrr_at_5']}) while adding ~{round(rerank_metrics['mean_latency_ms'] / max(1.0, base_m['mean_latency_ms']), 1)}x latency."
            if not improved
            else "Cross-encoder improved MRR and precision enough to justify latency."
        ),
    }

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "reranker_model": model_name,
        "candidate_k": candidate_k,
        "final_k": final_k,
        "baseline_hybrid_rrf": base_m,
        "hybrid_with_reranker": rerank_metrics,
        "decision": decision,
        "per_query_reranked": per_query,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
