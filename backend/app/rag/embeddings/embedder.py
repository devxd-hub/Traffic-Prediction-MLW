"""Embedding model selection audit (B9) & incremental batch generator (B10)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from fastembed import TextEmbedding
import numpy as np

from backend.app.rag.chunking import TextChunk
from backend.app.rag.ingestion.sources import DEFAULT_KNOWLEDGE_DIR

DEFAULT_EMBEDDING_CACHE_DIR = DEFAULT_KNOWLEDGE_DIR / "embedding_cache"
DEFAULT_EMBEDDINGS_DIR = DEFAULT_KNOWLEDGE_DIR / "embeddings"

SELECTED_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
SELECTED_EMBEDDING_VERSION = "fastembed-0.9.1/bge-small-en-v1.5"
SELECTED_EMBEDDING_DIM = 384

# B9 documented candidate comparison grounded in repository hardware & corpus
EMBEDDING_SELECTION_ANALYSIS: Dict[str, Any] = {
    "selected_model": SELECTED_EMBEDDING_MODEL,
    "selected_version": SELECTED_EMBEDDING_VERSION,
    "dimensions": SELECTED_EMBEDDING_DIM,
    "runtime": "fastembed 0.9.1 + onnxruntime 1.23.2 (CPU)",
    "selection_criteria": {
        "language_support": "English (all 37 ingested ROADGUARD documents are English)",
        "max_tokens": 512,
        "model_size_gb": 0.067,
        "hardware_fit": "Runs fast on 24-core CPU without PyTorch/CUDA bloat",
    },
    "candidates_evaluated": [
        {
            "model": "BAAI/bge-small-en-v1.5",
            "dim": 384,
            "size_gb": 0.067,
            "max_tokens": 512,
            "selected": True,
            "reason": "Compact ONNX runtime footprint (~67 MB), full 512-token context, strong BGE retrieval quality.",
        },
        {
            "model": "BAAI/bge-m3",
            "dim": 1024,
            "size_gb": 2.27,
            "max_tokens": 8192,
            "selected": False,
            "reason": "Multilingual 2.27 GB checkpoint requiring FlagEmbedding/PyTorch; unnecessary overhead for English-only CPU RAG.",
        },
        {
            "model": "BAAI/bge-base-en-v1.5",
            "dim": 768,
            "size_gb": 0.21,
            "max_tokens": 512,
            "selected": False,
            "reason": "2x vector storage & ~3x larger ONNX size than bge-small-en-v1.5 for minimal accuracy delta on compact corpus.",
        },
        {
            "model": "sentence-transformers/all-MiniLM-L6-v2",
            "dim": 384,
            "size_gb": 0.09,
            "max_tokens": 256,
            "selected": False,
            "reason": "Truncates at 256 tokens (half of bge-small-en-v1.5 512-token capacity).",
        },
    ],
}


@dataclass(frozen=True)
class EmbeddingBatchResult:
    """Audit summary of an incremental or full embedding run."""

    model_name: str
    model_version: str
    dimension: int
    total_chunks_requested: int
    reused_cached_count: int
    newly_embedded_count: int
    duplicate_chunks_skipped: int
    failed_chunk_ids: List[str]
    embeddings_by_chunk_id: Dict[str, np.ndarray]

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_version": self.model_version,
            "dimension": self.dimension,
            "total_chunks_requested": self.total_chunks_requested,
            "reused_cached_count": self.reused_cached_count,
            "newly_embedded_count": self.newly_embedded_count,
            "duplicate_chunks_skipped": self.duplicate_chunks_skipped,
            "failed_chunks_count": len(self.failed_chunk_ids),
            "failed_chunk_ids": list(self.failed_chunk_ids),
        }


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    safe_norms = np.where(norms > 1e-12, norms, 1.0)
    return (mat / safe_norms).astype(np.float32)


class EmbeddingService:
    """Single shared embedding generator ensuring indexing and query-time parity (B9-B10)."""

    def __init__(
        self,
        model_name: str = SELECTED_EMBEDDING_MODEL,
        model_version: str = SELECTED_EMBEDDING_VERSION,
        cache_dir: Path = DEFAULT_EMBEDDING_CACHE_DIR,
        embeddings_dir: Path = DEFAULT_EMBEDDINGS_DIR,
    ) -> None:
        self.model_name = model_name
        self.model_version = model_version
        self.cache_dir = Path(cache_dir)
        self.embeddings_dir = Path(embeddings_dir)
        self._model: Optional[TextEmbedding] = None

    def load_model(self) -> TextEmbedding:
        if self._model is None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._model = TextEmbedding(
                model_name=self.model_name,
                cache_dir=str(self.cache_dir),
            )
        return self._model

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single user search query with exact indexing-model parity."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")
        model = self.load_model()
        vec = next(iter(model.query_embed([query.strip()])))
        arr = np.asarray(vec, dtype=np.float32)
        return _l2_normalize(arr.reshape(1, -1))[0]

    def embed_texts(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Embed a batch of passage texts into L2-normalized float32 vectors."""
        if not texts:
            return np.zeros((0, SELECTED_EMBEDDING_DIM), dtype=np.float32)
        model = self.load_model()
        vecs = list(model.passage_embed(list(texts), batch_size=batch_size))
        return _l2_normalize(np.asarray(vecs, dtype=np.float32))

    def _load_existing_cache(self) -> Tuple[Dict[str, str], np.ndarray, Dict[str, int]]:
        manifest_path = self.embeddings_dir / "embedding_manifest.json"
        vecs_path = self.embeddings_dir / "vectors.npy"
        if not manifest_path.exists() or not vecs_path.exists():
            return {}, np.zeros((0, SELECTED_EMBEDDING_DIM), dtype=np.float32), {}
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("model_version") != self.model_version:
                return {}, np.zeros((0, SELECTED_EMBEDDING_DIM), dtype=np.float32), {}
            mat = np.load(vecs_path, allow_pickle=False)
            hashes = dict(manifest.get("chunk_hashes", {}))
            idx_map = {str(cid): int(i) for i, cid in enumerate(manifest.get("chunk_order", []))}
            if len(idx_map) != len(mat):
                return {}, np.zeros((0, SELECTED_EMBEDDING_DIM), dtype=np.float32), {}
            return hashes, mat.astype(np.float32), idx_map
        except Exception:
            return {}, np.zeros((0, SELECTED_EMBEDDING_DIM), dtype=np.float32), {}

    def generate_for_chunks(
        self,
        chunks: Sequence[TextChunk],
        *,
        batch_size: int = 32,
        force_recompute: bool = False,
        save_cache: bool = True,
    ) -> EmbeddingBatchResult:
        """Generate incremental batch embeddings with duplicate suppression & failure tracking."""
        cached_hashes, cached_mat, cached_idx = (
            ({}, np.zeros((0, SELECTED_EMBEDDING_DIM), dtype=np.float32), {})
            if force_recompute
            else self._load_existing_cache()
        )

        seen_ids: set[str] = set()
        dup_skipped = 0
        reused_cnt = 0
        to_compute: List[TextChunk] = []
        vectors_map: Dict[str, np.ndarray] = {}

        for ch in chunks:
            if ch.chunk_id in seen_ids:
                dup_skipped += 1
                continue
            seen_ids.add(ch.chunk_id)

            if (
                not force_recompute
                and ch.chunk_id in cached_idx
                and cached_hashes.get(ch.chunk_id) == ch.content_sha256
            ):
                vectors_map[ch.chunk_id] = cached_mat[cached_idx[ch.chunk_id]]
                reused_cnt += 1
            else:
                to_compute.append(ch)

        failed_ids: List[str] = []
        newly_embedded = 0
        if to_compute:
            for start in range(0, len(to_compute), batch_size):
                batch = to_compute[start : start + batch_size]
                try:
                    mat = self.embed_texts([c.text for c in batch], batch_size=batch_size)
                    for c_item, vec in zip(batch, mat):
                        if np.all(np.isfinite(vec)):
                            vectors_map[c_item.chunk_id] = vec
                            newly_embedded += 1
                        else:
                            failed_ids.append(c_item.chunk_id)
                except Exception:
                    # Isolate bad item(s) cleanly without aborting remaining chunks
                    for c_item in batch:
                        try:
                            vec = self.embed_texts([c_item.text], batch_size=1)[0]
                            if np.all(np.isfinite(vec)):
                                vectors_map[c_item.chunk_id] = vec
                                newly_embedded += 1
                            else:
                                failed_ids.append(c_item.chunk_id)
                        except Exception:
                            failed_ids.append(c_item.chunk_id)

        ordered_ids = [c.chunk_id for c in chunks if c.chunk_id in vectors_map]
        # Preserve strict uniqueness preserving order
        seen_out: set[str] = set()
        unique_order: List[str] = []
        for cid in ordered_ids:
            if cid not in seen_out:
                seen_out.add(cid)
                unique_order.append(cid)

        if save_cache and unique_order:
            self.embeddings_dir.mkdir(parents=True, exist_ok=True)
            chunk_lookup = {c.chunk_id: c for c in chunks}
            full_mat = np.stack([vectors_map[cid] for cid in unique_order], axis=0).astype(np.float32)
            np.save(self.embeddings_dir / "vectors.npy", full_mat)
            manifest_payload = {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "model_name": self.model_name,
                "model_version": self.model_version,
                "dimension": int(full_mat.shape[1]),
                "total_cached_vectors": len(unique_order),
                "chunk_order": unique_order,
                "chunk_hashes": {cid: chunk_lookup[cid].content_sha256 for cid in unique_order},
                "selection_analysis": EMBEDDING_SELECTION_ANALYSIS,
            }
            (self.embeddings_dir / "embedding_manifest.json").write_text(
                json.dumps(manifest_payload, indent=2), encoding="utf-8"
            )

        return EmbeddingBatchResult(
            model_name=self.model_name,
            model_version=self.model_version,
            dimension=SELECTED_EMBEDDING_DIM,
            total_chunks_requested=len(chunks),
            reused_cached_count=reused_cnt,
            newly_embedded_count=newly_embedded,
            duplicate_chunks_skipped=dup_skipped,
            failed_chunk_ids=failed_ids,
            embeddings_by_chunk_id=vectors_map,
        )
