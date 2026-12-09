"""Semantic Retrieval, Metadata Filtering, and Hybrid (Dense + BM25 RRF) Retrieval (B13–B15)."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
from qdrant_client import models

from backend.app.rag.chunking import DEFAULT_CHUNKS_DIR, TextChunk, load_chunks
from backend.app.rag.embeddings import (
    DEFAULT_EMBEDDINGS_DIR,
    DEFAULT_EMBEDDING_CACHE_DIR,
    EmbeddingService,
)
from .vector_store import (
    DEFAULT_COLLECTION_NAME,
    DEFAULT_QDRANT_PATH,
    LocalQdrantStore,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", re.IGNORECASE)


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class MetadataFilter:
    """Structured metadata filter criteria translated into native Qdrant payload filters (B15)."""

    categories: Optional[Sequence[str]] = None
    doc_ids: Optional[Sequence[str]] = None
    sources: Optional[Sequence[str]] = None
    document_identifiers: Optional[Sequence[str]] = None
    page: Optional[int] = None
    section_contains: Optional[str] = None

    def to_qdrant_filter(self) -> Optional[models.Filter]:
        """Build Qdrant Filter for exact fields (`section_contains` checked in Python post-filter cleanly)."""
        must_conds: List[models.FieldCondition] = []
        if self.categories:
            must_conds.append(
                models.FieldCondition(key="category", match=models.MatchAny(any=list(self.categories)))
            )
        if self.doc_ids:
            must_conds.append(
                models.FieldCondition(key="doc_id", match=models.MatchAny(any=list(self.doc_ids)))
            )
        if self.sources:
            must_conds.append(
                models.FieldCondition(key="source", match=models.MatchAny(any=list(self.sources)))
            )
        if self.document_identifiers:
            must_conds.append(
                models.FieldCondition(
                    key="document_identifier",
                    match=models.MatchAny(any=list(self.document_identifiers)),
                )
            )
        if self.page is not None:
            must_conds.append(
                models.FieldCondition(key="page", match=models.MatchValue(value=int(self.page)))
            )
        return models.Filter(must=must_conds) if must_conds else None

    def matches_payload(self, payload: Mapping[str, Any]) -> bool:
        if self.categories and payload.get("category") not in set(self.categories):
            return False
        if self.doc_ids and payload.get("doc_id") not in set(self.doc_ids):
            return False
        if self.sources and payload.get("source") not in set(self.sources):
            return False
        if self.document_identifiers and payload.get("document_identifier") not in set(self.document_identifiers):
            return False
        if self.page is not None and int(payload.get("page") or -1) != int(self.page):
            return False
        if self.section_contains:
            sec = str(payload.get("section") or "").lower()
            if self.section_contains.lower() not in sec:
                return False
        return True


@dataclass(frozen=True)
class RetrievedChunk:
    """Standardized retrieved passage with provenance and scoring breakdown."""

    rank: int
    chunk_id: str
    chunk_key: str
    doc_id: str
    score: float
    dense_score: Optional[float]
    lexical_score: Optional[float]
    retrieval_mode: str
    page: int
    section: Optional[str]
    title: str
    category: str
    source: str
    document_identifier: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BM25LexicalIndex:
    """Lightweight Okapi BM25 lexical index built deterministically from chunk payloads."""

    def __init__(
        self,
        chunks: Sequence[Mapping[str, Any]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.k1 = float(k1)
        self.b = float(b)
        self.payloads: List[Dict[str, Any]] = [dict(c) for c in chunks]
        self.doc_freqs: Counter[str] = Counter()
        self.tf_per_doc: List[Counter[str]] = []
        self.doc_lens: np.ndarray = np.zeros(len(self.payloads), dtype=np.float32)

        for idx, item in enumerate(self.payloads):
            searchable = f"{item.get('title', '')} {item.get('section', '')} {item.get('text', '')}"
            toks = _tokenize(searchable)
            tf = Counter(toks)
            self.tf_per_doc.append(tf)
            self.doc_lens[idx] = float(len(toks))
            for tok in tf.keys():
                self.doc_freqs[tok] += 1

        self.n_docs = len(self.payloads)
        self.avg_len = float(np.mean(self.doc_lens)) if self.n_docs > 0 else 1.0
        if self.avg_len <= 0.0:
            self.avg_len = 1.0

    def score_all(self, query: str, metadata_filter: Optional[MetadataFilter] = None) -> List[tuple[int, float]]:
        q_toks = _tokenize(query)
        if not q_toks or self.n_docs == 0:
            return []

        unique_q = list(dict.fromkeys(q_toks))
        scored: List[tuple[int, float]] = []
        for idx, tf in enumerate(self.tf_per_doc):
            if metadata_filter is not None and not metadata_filter.matches_payload(self.payloads[idx]):
                continue
            dl = float(self.doc_lens[idx])
            s = 0.0
            for tok in unique_q:
                f = tf.get(tok, 0)
                if f == 0:
                    continue
                df = self.doc_freqs.get(tok, 0)
                idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = f + self.k1 * (1.0 - self.b + self.b * (dl / self.avg_len))
                s += idf * ((f * (self.k1 + 1.0)) / max(denom, 1e-9))
            if s > 0.0:
                scored.append((idx, float(s)))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored


class KnowledgeRetriever:
    """Unified Semantic & Hybrid Retriever backed by Local Qdrant + BAAI/bge-small-en-v1.5."""

    def __init__(
        self,
        *,
        qdrant_path: Optional[Path] = DEFAULT_QDRANT_PATH,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        chunks_dir: Path = DEFAULT_CHUNKS_DIR,
        embedding_cache_dir: Path = DEFAULT_EMBEDDING_CACHE_DIR,
        embeddings_dir: Path = DEFAULT_EMBEDDINGS_DIR,
        store: Optional[LocalQdrantStore] = None,
        embedding_service: Optional[EmbeddingService] = None,
        chunks: Optional[Sequence[TextChunk]] = None,
    ) -> None:
        self._owns_store = store is None
        self.store = store or LocalQdrantStore(qdrant_path=qdrant_path, collection_name=collection_name)
        self.embedding_service = embedding_service or EmbeddingService(
            cache_dir=embedding_cache_dir,
            embeddings_dir=embeddings_dir,
        )
        self._chunks_dir = Path(chunks_dir)
        self._bm25: Optional[BM25LexicalIndex] = None
        self._preloaded_chunks = chunks

    def close(self) -> None:
        if self._owns_store:
            self.store.close()

    def __enter__(self) -> "KnowledgeRetriever":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _get_bm25(self) -> BM25LexicalIndex:
        if self._bm25 is None:
            raw_chunks = self._preloaded_chunks if self._preloaded_chunks is not None else load_chunks(self._chunks_dir)
            flat_payloads = [
                {
                    "chunk_id": c.chunk_id,
                    "chunk_key": c.chunk_key,
                    "doc_id": c.doc_id,
                    "page": c.page,
                    "total_pages": c.total_pages,
                    "section": c.section,
                    "text": c.text,
                    "char_count": c.char_count,
                    "content_sha256": c.content_sha256,
                    **c.metadata,
                }
                for c in raw_chunks
            ]
            self._bm25 = BM25LexicalIndex(flat_payloads)
        return self._bm25

    def retrieve_semantic(
        self,
        query: str,
        *,
        top_k: int = 5,
        min_score: float = 0.0,
        metadata_filter: Optional[MetadataFilter] = None,
    ) -> List[RetrievedChunk]:
        """Execute pure dense cosine similarity retrieval against Qdrant."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        q_vec = self.embedding_service.embed_query(query)
        q_filter = metadata_filter.to_qdrant_filter() if metadata_filter else None
        fetch_limit = top_k * 4 if (metadata_filter and metadata_filter.section_contains) else top_k

        res = self.store.client.query_points(
            collection_name=self.store.collection_name,
            query=q_vec.tolist(),
            query_filter=q_filter,
            limit=fetch_limit,
            with_payload=True,
        )

        out: List[RetrievedChunk] = []
        for pt in res.points:
            score = float(pt.score)
            if score < float(min_score):
                continue
            p = dict(pt.payload or {})
            if metadata_filter is not None and not metadata_filter.matches_payload(p):
                continue
            out.append(
                RetrievedChunk(
                    rank=len(out) + 1,
                    chunk_id=str(p.get("chunk_id", pt.id)),
                    chunk_key=str(p.get("chunk_key", "")),
                    doc_id=str(p.get("doc_id", "")),
                    score=round(score, 6),
                    dense_score=round(score, 6),
                    lexical_score=None,
                    retrieval_mode="semantic",
                    page=int(p.get("page", 1)),
                    section=p.get("section"),
                    title=str(p.get("title", "")),
                    category=str(p.get("category", "")),
                    source=str(p.get("source", "")),
                    document_identifier=str(p.get("document_identifier", "")),
                    text=str(p.get("text", "")),
                    metadata=p,
                )
            )
            if len(out) >= top_k:
                break
        return out

    def retrieve_hybrid(
        self,
        query: str,
        *,
        top_k: int = 5,
        min_score: float = 0.0,
        metadata_filter: Optional[MetadataFilter] = None,
        dense_weight: float = 0.60,
        sparse_weight: float = 0.40,
        rrf_k: int = 60,
        candidate_pool: int = 25,
    ) -> List[RetrievedChunk]:
        """Combine Qdrant dense cosine candidates + BM25 lexical rankings via Weighted RRF."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")

        pool_k = max(candidate_pool, top_k * 3)
        dense_hits = self.retrieve_semantic(
            query,
            top_k=pool_k,
            min_score=0.0,
            metadata_filter=metadata_filter,
        )
        bm25 = self._get_bm25()
        bm25_ranked = bm25.score_all(query, metadata_filter=metadata_filter)[:pool_k]

        rrf_scores: Dict[str, float] = {}
        dense_scores: Dict[str, float] = {}
        lexical_scores: Dict[str, float] = {}
        payloads_by_id: Dict[str, Dict[str, Any]] = {}

        for rank_idx, hit in enumerate(dense_hits, start=1):
            cid = hit.chunk_id
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + dense_weight * (1.0 / (rrf_k + rank_idx))
            dense_scores[cid] = float(hit.dense_score or 0.0)
            payloads_by_id[cid] = hit.metadata

        for rank_idx, (doc_idx, lex_score) in enumerate(bm25_ranked, start=1):
            p = bm25.payloads[doc_idx]
            cid = str(p["chunk_id"])
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + sparse_weight * (1.0 / (rrf_k + rank_idx))
            lexical_scores[cid] = round(float(lex_score), 6)
            if cid not in payloads_by_id:
                payloads_by_id[cid] = p

        # Scale RRF into intuitive [0, 1] relative confidence against theoretical rank-1 max
        max_possible = (dense_weight + sparse_weight) * (1.0 / (rrf_k + 1))
        ranked_ids = sorted(rrf_scores.keys(), key=lambda c: rrf_scores[c], reverse=True)

        out: List[RetrievedChunk] = []
        for cid in ranked_ids:
            norm_score = float(rrf_scores[cid] / max_possible) if max_possible > 0 else 0.0
            if norm_score < float(min_score):
                continue
            p = payloads_by_id[cid]
            out.append(
                RetrievedChunk(
                    rank=len(out) + 1,
                    chunk_id=cid,
                    chunk_key=str(p.get("chunk_key", "")),
                    doc_id=str(p.get("doc_id", "")),
                    score=round(norm_score, 6),
                    dense_score=dense_scores.get(cid),
                    lexical_score=lexical_scores.get(cid),
                    retrieval_mode="hybrid_rrf",
                    page=int(p.get("page", 1)),
                    section=p.get("section"),
                    title=str(p.get("title", "")),
                    category=str(p.get("category", "")),
                    source=str(p.get("source", "")),
                    document_identifier=str(p.get("document_identifier", "")),
                    text=str(p.get("text", "")),
                    metadata=p,
                )
            )
            if len(out) >= top_k:
                break
        return out
