"""Local Qdrant Vector Store & Incremental/Rebuildable Knowledge Indexer (B11–B12)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
from qdrant_client import QdrantClient, models

from backend.app.rag.chunking import (
    ChunkingConfig,
    DEFAULT_CHUNKS_DIR,
    TextChunk,
    chunk_all_processed_documents,
    load_chunks,
)
from backend.app.rag.embeddings import (
    DEFAULT_EMBEDDINGS_DIR,
    DEFAULT_EMBEDDING_CACHE_DIR,
    EmbeddingService,
    SELECTED_EMBEDDING_DIM,
    SELECTED_EMBEDDING_MODEL,
    SELECTED_EMBEDDING_VERSION,
)
from backend.app.rag.ingestion.sources import DEFAULT_KNOWLEDGE_DIR, DEFAULT_METADATA_DIR

DEFAULT_QDRANT_PATH = DEFAULT_KNOWLEDGE_DIR / "qdrant_db"
DEFAULT_COLLECTION_NAME = "roadguard_knowledge"


@dataclass(frozen=True)
class IndexingReport:
    """Audit record returned after incremental or full Qdrant rebuild."""

    collection_name: str
    qdrant_path: str
    embedding_model: str
    embedding_version: str
    rebuilt_from_scratch: bool
    total_chunks_in_corpus: int
    points_upserted: int
    points_deleted_stale: int
    points_skipped_unchanged: int
    total_points_in_collection: int
    unique_documents_indexed: int
    failed_chunks: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "collection_name": self.collection_name,
            "qdrant_path": self.qdrant_path,
            "embedding_model": self.embedding_model,
            "embedding_version": self.embedding_version,
            "rebuilt_from_scratch": self.rebuilt_from_scratch,
            "total_chunks_in_corpus": self.total_chunks_in_corpus,
            "points_upserted": self.points_upserted,
            "points_deleted_stale": self.points_deleted_stale,
            "points_skipped_unchanged": self.points_skipped_unchanged,
            "total_points_in_collection": self.total_points_in_collection,
            "unique_documents_indexed": self.unique_documents_indexed,
            "failed_chunks": self.failed_chunks,
        }


class LocalQdrantStore:
    """Embedded persistent Qdrant wrapper storing ROADGUARD chunk vectors & metadata payloads."""

    def __init__(
        self,
        qdrant_path: Optional[Path] = DEFAULT_QDRANT_PATH,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        vector_size: int = SELECTED_EMBEDDING_DIM,
        *,
        in_memory: bool = False,
    ) -> None:
        self.qdrant_path = ":memory:" if in_memory else str(Path(qdrant_path or DEFAULT_QDRANT_PATH))
        self.collection_name = collection_name
        self.vector_size = int(vector_size)
        self.in_memory = in_memory
        if not in_memory:
            Path(self.qdrant_path).mkdir(parents=True, exist_ok=True)
        self._client: Optional[QdrantClient] = None
        self._mem_manifest: Dict[str, Any] = {}

    @property
    def client(self) -> QdrantClient:
        if self._client is None:
            self._client = QdrantClient(location=self.qdrant_path) if self.in_memory else QdrantClient(path=self.qdrant_path)
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> "LocalQdrantStore":
        _ = self.client
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def ensure_collection(self, *, recreate: bool = False) -> None:
        """Create or cleanly recreate the Qdrant Cosine collection."""
        exists = self.client.collection_exists(self.collection_name)
        if recreate and exists:
            self.client.delete_collection(self.collection_name)
            exists = False
        if not exists:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE,
                ),
            )

    def collection_count(self) -> int:
        if not self.client.collection_exists(self.collection_name):
            return 0
        return int(self.client.count(collection_name=self.collection_name, exact=True).count)

    def _index_manifest_path(self) -> Optional[Path]:
        if self.in_memory:
            return None
        return Path(self.qdrant_path) / f"{self.collection_name}_index_manifest.json"

    def _load_index_manifest(self) -> Dict[str, Any]:
        if self.in_memory:
            return dict(self._mem_manifest)
        p = self._index_manifest_path()
        if p is None or not p.exists():
            return {}
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_index_manifest(self, payload: Mapping[str, Any]) -> None:
        if self.in_memory:
            self._mem_manifest = dict(payload)
            return
        p = self._index_manifest_path()
        if p is not None:
            p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def index_chunks(
        self,
        chunks: Sequence[TextChunk],
        embeddings_by_chunk_id: Mapping[str, np.ndarray],
        *,
        embedding_model: str = SELECTED_EMBEDDING_MODEL,
        embedding_version: str = SELECTED_EMBEDDING_VERSION,
        rebuild: bool = False,
        batch_size: int = 128,
        failed_chunks_count: int = 0,
    ) -> IndexingReport:
        """Incrementally upsert changed/new chunks and remove deleted chunks (or rebuild cleanly)."""
        self.ensure_collection(recreate=rebuild)
        prev_manifest = {} if rebuild else self._load_index_manifest()
        if prev_manifest.get("embedding_version") != embedding_version:
            prev_hashes: Dict[str, str] = {}
        else:
            prev_hashes = dict(prev_manifest.get("chunk_hashes", {}))

        desired_ids = {c.chunk_id for c in chunks if c.chunk_id in embeddings_by_chunk_id}
        stale_ids = [cid for cid in prev_hashes if cid not in desired_ids]
        if stale_ids:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.PointIdsList(points=stale_ids),
            )

        points_to_upsert: List[models.PointStruct] = []
        skipped_unchanged = 0

        for ch in chunks:
            vec = embeddings_by_chunk_id.get(ch.chunk_id)
            if vec is None:
                continue
            if not rebuild and prev_hashes.get(ch.chunk_id) == ch.content_sha256:
                skipped_unchanged += 1
                continue

            payload = {
                "chunk_id": ch.chunk_id,
                "chunk_key": ch.chunk_key,
                "doc_id": ch.doc_id,
                "page": ch.page,
                "total_pages": ch.total_pages,
                "section": ch.section,
                "text": ch.text,
                "char_count": ch.char_count,
                "content_sha256": ch.content_sha256,
                "source": ch.metadata.get("source"),
                "title": ch.metadata.get("title"),
                "category": ch.metadata.get("category"),
                "source_authority": ch.metadata.get("source_authority"),
                "document_identifier": ch.metadata.get("document_identifier"),
                "publication_date": ch.metadata.get("publication_date"),
                "source_url": ch.metadata.get("source_url"),
                "file_path": ch.metadata.get("file_path"),
                "ocr_status": ch.metadata.get("ocr_status"),
                "embedding_model": embedding_model,
                "embedding_version": embedding_version,
            }
            points_to_upsert.append(
                models.PointStruct(
                    id=ch.chunk_id,
                    vector=np.asarray(vec, dtype=np.float32).tolist(),
                    payload=payload,
                )
            )

        for start in range(0, len(points_to_upsert), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points_to_upsert[start : start + batch_size],
            )

        new_hashes = {
            ch.chunk_id: ch.content_sha256
            for ch in chunks
            if ch.chunk_id in embeddings_by_chunk_id
        }
        unique_docs = sorted({ch.doc_id for ch in chunks if ch.chunk_id in embeddings_by_chunk_id})
        self._save_index_manifest({
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "collection_name": self.collection_name,
            "embedding_model": embedding_model,
            "embedding_version": embedding_version,
            "total_points": self.collection_count(),
            "unique_documents": len(unique_docs),
            "chunk_hashes": new_hashes,
        })

        return IndexingReport(
            collection_name=self.collection_name,
            qdrant_path=self.qdrant_path,
            embedding_model=embedding_model,
            embedding_version=embedding_version,
            rebuilt_from_scratch=rebuild,
            total_chunks_in_corpus=len(chunks),
            points_upserted=len(points_to_upsert),
            points_deleted_stale=len(stale_ids),
            points_skipped_unchanged=skipped_unchanged,
            total_points_in_collection=self.collection_count(),
            unique_documents_indexed=len(unique_docs),
            failed_chunks=failed_chunks_count,
        )


def build_or_update_knowledge_index(
    *,
    metadata_dir: Path = DEFAULT_METADATA_DIR,
    chunks_dir: Path = DEFAULT_CHUNKS_DIR,
    embeddings_dir: Path = DEFAULT_EMBEDDINGS_DIR,
    embedding_cache_dir: Path = DEFAULT_EMBEDDING_CACHE_DIR,
    qdrant_path: Path = DEFAULT_QDRANT_PATH,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    chunk_config: ChunkingConfig = ChunkingConfig(),
    rebuild: bool = False,
) -> Dict[str, Any]:
    """Reproducible end-to-end B8–B12 runner: chunk -> embed -> index into local Qdrant."""
    chunk_res = chunk_all_processed_documents(
        metadata_dir=metadata_dir,
        chunks_dir=chunks_dir,
        config=chunk_config,
        save=True,
    )
    chunks: List[TextChunk] = chunk_res["chunks"]

    emb_svc = EmbeddingService(
        cache_dir=embedding_cache_dir,
        embeddings_dir=embeddings_dir,
    )
    emb_res = emb_svc.generate_for_chunks(
        chunks, force_recompute=rebuild, save_cache=True
    )

    with LocalQdrantStore(
        qdrant_path=qdrant_path,
        collection_name=collection_name,
        vector_size=emb_res.dimension,
    ) as store:
        idx_rep = store.index_chunks(
            chunks,
            emb_res.embeddings_by_chunk_id,
            embedding_model=emb_res.model_name,
            embedding_version=emb_res.model_version,
            rebuild=rebuild,
            failed_chunks_count=len(emb_res.failed_chunk_ids),
        )

    return {
        "chunking": chunk_res["summary"],
        "embedding": emb_res.summary_dict(),
        "indexing": idx_rep.to_dict(),
    }
