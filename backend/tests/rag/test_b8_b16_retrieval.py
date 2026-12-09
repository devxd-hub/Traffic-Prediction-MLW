"""Tests for ROADGUARD Group B B8-B16 Chunking, Embeddings, Vector Store & Retrieval Evaluation."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.rag.chunking import (  # noqa: E402
    ChunkingConfig,
    DEFAULT_CHUNKS_DIR,
    TextChunk,
    chunk_extracted_document,
)
from backend.app.rag.embeddings import (  # noqa: E402
    DEFAULT_EMBEDDINGS_DIR,
    EMBEDDING_SELECTION_ANALYSIS,
    EmbeddingService,
    SELECTED_EMBEDDING_DIM,
    SELECTED_EMBEDDING_MODEL,
)
from backend.app.rag.retrieval import (  # noqa: E402
    DEFAULT_QDRANT_PATH,
    DEFAULT_RETRIEVAL_EVAL_JSON,
    DEFAULT_RETRIEVAL_EVAL_MD,
    KnowledgeRetriever,
    LocalQdrantStore,
    MetadataFilter,
)


def test_chunking_preserves_metadata_skips_failed_and_deduplicates() -> None:
    failed_doc = {"extraction_success": False, "metadata": {"doc_id": "bad", "total_pages": 1}, "pages": []}
    assert chunk_extracted_document(failed_doc) == []

    dup_text = "Section 185 Driving by a drunken person with blood alcohol exceeding 30 mg per 100 ml."
    sample_doc = {
        "extraction_success": True,
        "metadata": {
            "doc_id": "mv_test",
            "source": "Ministry of Law",
            "title": "MV Act Test",
            "total_pages": 2,
            "publication_date": "1988-10-14",
            "category": "laws_and_regulations",
            "source_authority": "Primary Law (HIGH)",
            "document_identifier": "Act-59",
            "source_url": "https://example.org",
            "file_path": "raw/mv.pdf",
            "file_format": "pdf",
            "ocr_status": "NOT_NEEDED",
        },
        "pages": [
            {"page_number": 1, "cleaned_text": dup_text, "active_section": "Section 185"},
            {"page_number": 2, "cleaned_text": dup_text, "active_section": "Section 185"},
        ],
    }
    chunks = chunk_extracted_document(sample_doc, ChunkingConfig(chunk_size_chars=500, chunk_overlap_chars=50))
    assert len(chunks) == 1  # Identical duplicate page chunk skipped cleanly
    assert chunks[0].page == 1
    assert chunks[0].section == "Section 185"
    assert chunks[0].metadata["category"] == "laws_and_regulations"


def test_embedding_service_incremental_cache_and_query_parity(tmp_path: Path) -> None:
    assert EMBEDDING_SELECTION_ANALYSIS["selected_model"] == SELECTED_EMBEDDING_MODEL
    svc = EmbeddingService(embeddings_dir=tmp_path / "emb")

    chunks = [
        TextChunk(
            chunk_id="11111111-1111-1111-1111-111111111111",
            chunk_key="d1::p1::c0",
            doc_id="d1",
            page=1,
            total_pages=1,
            section="Speed",
            text="Section 112 Motor Vehicles Act speed limits on national highways.",
            char_count=64,
            content_sha256="hash1",
            metadata={"category": "laws_and_regulations", "source": "Gov", "title": "MV Act", "document_identifier": "Act59"},
        ),
        TextChunk(
            chunk_id="22222222-2222-2222-2222-222222222222",
            chunk_key="d2::p1::c0",
            doc_id="d2",
            page=1,
            total_pages=1,
            section="Forecast",
            text="XGBoost leads METR-LA traffic speed forecasting RMSE at 5.6969 mph.",
            char_count=67,
            content_sha256="hash2",
            metadata={"category": "technical_documentation", "source": "ROADGUARD", "title": "XGBoost", "document_identifier": "RG-1"},
        ),
    ]

    r1 = svc.generate_for_chunks(chunks, save_cache=True)
    assert r1.newly_embedded_count == 2
    assert r1.reused_cached_count == 0
    assert r1.embeddings_by_chunk_id[chunks[0].chunk_id].shape == (SELECTED_EMBEDDING_DIM,)

    # Second run with identical hashes must reuse cache (0 newly embedded)
    r2 = svc.generate_for_chunks(chunks, save_cache=True)
    assert r2.reused_cached_count == 2
    assert r2.newly_embedded_count == 0

    q_vec = svc.embed_query("Section 112 highway speed limit")
    assert q_vec.shape == (SELECTED_EMBEDDING_DIM,)
    assert pytest.approx(float(np.linalg.norm(q_vec)), abs=1e-4) == 1.0


def test_in_memory_qdrant_indexing_filtering_and_hybrid_retrieval(tmp_path: Path) -> None:
    svc = EmbeddingService(embeddings_dir=tmp_path / "emb")
    chunks = [
        TextChunk(
            chunk_id="aaaa1111-1111-1111-1111-111111111111",
            chunk_key="law_185::p1::c0",
            doc_id="law_185",
            page=42,
            total_pages=100,
            section="Section 185",
            text="Section 185 prescribes imprisonment and fine for driving with alcohol exceeding 30 mg per 100 ml of blood.",
            char_count=104,
            content_sha256="h_law",
            metadata={"category": "laws_and_regulations", "source": "IndiaCode", "title": "MV Act 1988", "document_identifier": "Act59"},
        ),
        TextChunk(
            chunk_id="bbbb2222-2222-2222-2222-222222222222",
            chunk_key="tech_xgb::p1::c0",
            doc_id="tech_xgb",
            page=1,
            total_pages=1,
            section="Traffic Evaluation",
            text="XGBoost predicts METR-LA 15-minute traffic speed with MAE 3.1498 mph and RMSE 5.6969 mph.",
            char_count=88,
            content_sha256="h_tech",
            metadata={"category": "technical_documentation", "source": "ROADGUARD", "title": "XGBoost Card", "document_identifier": "RG-XGB"},
        ),
    ]
    emb_res = svc.generate_for_chunks(chunks, save_cache=False)

    with LocalQdrantStore(in_memory=True, vector_size=SELECTED_EMBEDDING_DIM) as store:
        rep = store.index_chunks(chunks, emb_res.embeddings_by_chunk_id)
        assert rep.total_points_in_collection == 2

        with KnowledgeRetriever(store=store, embedding_service=svc, chunks=chunks) as ret:
            sem_hits = ret.retrieve_semantic("alcohol blood limit driving punishment", top_k=2)
            assert sem_hits[0].doc_id == "law_185"

            hyb_hits = ret.retrieve_hybrid("Section 185 alcohol 30 mg", top_k=2)
            assert hyb_hits[0].doc_id == "law_185"
            assert hyb_hits[0].lexical_score is not None

            # Metadata filter strictly isolates technical_documentation
            flt_hits = ret.retrieve_semantic(
                "traffic law punishment",
                top_k=5,
                metadata_filter=MetadataFilter(categories=["technical_documentation"]),
            )
            assert len(flt_hits) == 1
            assert flt_hits[0].category == "technical_documentation"

        # Prune stale chunk cleanly when only 1 chunk remains
        rep2 = store.index_chunks(chunks[:1], emb_res.embeddings_by_chunk_id)
        assert rep2.total_points_in_collection == 1


def test_real_corpus_index_and_b16_evaluation_reports() -> None:
    assert (DEFAULT_CHUNKS_DIR / "chunks.json").exists()
    assert (DEFAULT_EMBEDDINGS_DIR / "embedding_manifest.json").exists()
    assert DEFAULT_QDRANT_PATH.exists()
    assert DEFAULT_RETRIEVAL_EVAL_JSON.exists()
    assert DEFAULT_RETRIEVAL_EVAL_MD.exists()

    ev = json.loads(DEFAULT_RETRIEVAL_EVAL_JSON.read_text(encoding="utf-8"))
    assert ev["total_points_indexed"] >= 500
    assert ev["metadata_filtering_verification"]["all_filters_passed_purity"] is True
    for key in ("semantic_only", "hybrid_rrf"):
        m = ev[key]["metrics"]
        assert 0.0 < m["recall_at_5"] <= 1.0
        assert 0.0 < m["mrr_at_5"] <= 1.0
        assert m["category_coverage_pct"] == 100.0
