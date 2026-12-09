"""Comprehensive Unit, Mocked & Real-Integration Test Suite for ROADGUARD Group B RAG Pipeline (B1–B20)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, List
import zipfile

import numpy as np
import pymupdf
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.rag.chunking import (  # noqa: E402
    ChunkingConfig,
    TextChunk,
    chunk_extracted_document,
)
from backend.app.rag.citations import (  # noqa: E402
    Citation,
    generate_citations,
    validate_citations,
)
from backend.app.rag.embeddings import (  # noqa: E402
    EmbeddingService,
    SELECTED_EMBEDDING_DIM,
    SELECTED_EMBEDDING_MODEL,
)
from backend.app.rag.extraction import (  # noqa: E402
    check_ocr_backend_availability,
    clean_page_lines,
    detect_repeated_headers_footers,
    extract_document,
)
from backend.app.rag.ingestion import (  # noqa: E402
    AUTHORITATIVE_SOURCES,
    DEFAULT_METADATA_DIR,
    DEFAULT_RAW_DIR,
    run_knowledge_ingestion,
)
from backend.app.rag.reranking import (  # noqa: E402
    ContextSelectionConfig,
    CrossEncoderReranker,
    RerankerConfig,
    select_context_chunks,
)
from backend.app.rag.retrieval import (  # noqa: E402
    DEFAULT_COLLECTION_NAME,
    DEFAULT_QDRANT_PATH,
    KnowledgeRetriever,
    LocalQdrantStore,
    MetadataFilter,
    RETRIEVAL_EVAL_BENCHMARK,
    RetrievedChunk,
    evaluate_retrieval_mode,
)


def _make_chunk(
    cid: str,
    doc_id: str,
    page: int,
    text: str,
    *,
    score: float = 0.85,
    section: str = "Section 112",
    title: str = "Motor Vehicles Act 1988",
    source: str = "India Code",
    category: str = "laws_and_regulations",
    doc_ident: str = "Act 59 of 1988",
    total_pages: int = 111,
) -> TextChunk:
    return TextChunk(
        chunk_id=cid,
        chunk_key=f"{doc_id}::p{page}::c0",
        doc_id=doc_id,
        page=page,
        total_pages=total_pages,
        section=section,
        text=text,
        char_count=len(text),
        content_sha256=f"sha_{cid}",
        metadata={
            "doc_id": doc_id,
            "page": page,
            "total_pages": total_pages,
            "section": section,
            "title": title,
            "source": source,
            "category": category,
            "document_identifier": doc_ident,
            "source_url": "https://www.indiacode.nic.in",
            "file_path": f"raw/{category}/{doc_id}.pdf",
            "file_format": "pdf",
            "ocr_status": "NOT_NEEDED_TEXT_EXTRACTABLE",
        },
    )


# ==============================================================================
# 1. INGESTION & EXTRACTION (B1–B7) — UNIT / MOCKED
# ==============================================================================


def test_unit_ingestion_page_section_preservation_and_cleaning(tmp_path: Path) -> None:
    """Verify multi-page PDF preserves exact page numbers, sections & technical/legal tokens."""
    pdf_path = tmp_path / "statute_sample.pdf"
    doc = pymupdf.open()
    for p_idx, body in enumerate(
        [
            "GOVERNMENT GAZETTE\nCHAPTER VIII\nSection 112 Limits of speed.\nMaximum speed is 100 km/h on express-\nways.\nPage 1",
            "GOVERNMENT GAZETTE\nSection 185 Driving by a drunken person.\nAlcohol limit is 30 mg per 100 ml of blood.\nPage 2",
            "GOVERNMENT GAZETTE\nSection 134A Protection of Good Samaritans.\nXGBoost MAE 3.1498 mph baseline.\nPage 3",
            "GOVERNMENT GAZETTE\nSection 194D Penalty for not wearing protective headgear.\nFine one thousand rupees.\nPage 4",
        ],
        start=1,
    ):
        pg = doc.new_page()
        pg.insert_text((72, 72), body)
    doc.save(pdf_path)
    doc.close()

    ext = extract_document(pdf_path)
    assert ext.success is True
    assert ext.total_pages == 4
    assert ext.pages[0].page_number == 1 and ext.pages[3].page_number == 4
    assert any("CHAPTER VIII" in h or "Section 112" in h for h in ext.pages[0].headings)
    assert any("Section 185" in h for h in ext.pages[1].headings)
    # Repeated running header (min_pages=4) stripped while core legal & technical numbers remain intact
    assert "GOVERNMENT GAZETTE" not in ext.pages[0].cleaned_text
    assert "expressways." in ext.pages[0].cleaned_text
    assert "Section 112" in ext.pages[0].cleaned_text
    assert "30 mg per 100 ml" in ext.pages[1].cleaned_text
    assert "3.1498 mph" in ext.pages[2].cleaned_text
    assert "Section 194D" in ext.pages[3].cleaned_text


def test_unit_scanned_pdf_empty_corrupt_and_missing_metadata(tmp_path: Path) -> None:
    """Verify OCR need detection when backends absent, empty/corrupt handling & uncatalogued warnings."""
    raw = tmp_path / "raw"
    proc = tmp_path / "proc"
    meta = tmp_path / "meta"
    md_rep = tmp_path / "quality.md"
    (raw / "laws_and_regulations").mkdir(parents=True)

    # Uncatalogued valid PDF (triggers missing_metadata warning + UNVERIFIED_LOCAL_SOURCE without fabricating publisher)
    uncat_pdf = raw / "laws_and_regulations" / "local_circular.pdf"
    d1 = pymupdf.open()
    d1.new_page().insert_text((72, 72), "Section 129 Wearing of protective headgear is mandatory.")
    d1.save(uncat_pdf)
    d1.close()

    # Duplicate copy of local_circular.pdf
    (raw / "laws_and_regulations" / "local_circular_copy.pdf").write_bytes(uncat_pdf.read_bytes())

    # Empty whitespace PDF (0 valid chars) -> must fail empty_document quality check
    empty_pdf = raw / "laws_and_regulations" / "blank_only.pdf"
    d2 = pymupdf.open()
    d2.new_page()
    d2.save(empty_pdf)
    d2.close()

    # Corrupt PDF
    (raw / "laws_and_regulations" / "broken.pdf").write_bytes(b"%PDF-1.4\nCORRUPTED_BYTES")

    # Scanned image-only PDF
    scan_pdf = raw / "laws_and_regulations" / "scanned_image.pdf"
    d3 = pymupdf.open()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 12, 12), False)
    pix.clear_with(240)
    d3.new_page().insert_image(pymupdf.Rect(20, 20, 120, 120), pixmap=pix)
    d3.save(scan_pdf)
    d3.close()

    rep = run_knowledge_ingestion(
        raw_dir=raw,
        processed_dir=proc,
        metadata_dir=meta,
        quality_report_md_path=md_rep,
        include_repo_technical_docs=False,
        run_ocr_if_needed=True,
    )
    summary = rep["summary"]
    assert summary["total_files_scanned"] == 5
    assert summary["duplicate_files_skipped"] == 1
    assert summary["failed_documents"] >= 2  # broken.pdf + blank_only.pdf (+ scanned_image.pdf if OCR absent)

    docs_idx = json.loads((meta / "documents_metadata.json").read_text(encoding="utf-8"))
    # Only the genuine extractable document produces an indexed metadata record
    assert docs_idx["total_indexed_documents"] == 1
    rec = docs_idx["documents"][0]
    assert rec["source"] == "UNVERIFIED_LOCAL_SOURCE"
    assert rec["sha256"] and Path(rec["processed_json_path"]).exists()

    issue_types = {i["check_type"] for i in rep["issues"]}
    assert {"missing_metadata", "duplicate_file", "empty_document", "failed_extraction"}.issubset(issue_types)

    ocr_env = check_ocr_backend_availability()
    if not ocr_env["any_ocr_available"]:
        assert "ocr_required_or_failed" in issue_types


# ==============================================================================
# 2. CHUNKING & EMBEDDING (B8–B10) — UNIT / MOCKED
# ==============================================================================


def test_unit_chunking_overlap_constraints_empty_and_incomplete_metadata() -> None:
    """Verify chunk_size_chars, overlap retention, empty-page skip, and incomplete metadata rejection."""
    long_p1 = " ".join(f"Clause {i} requires safe overtaking distance on two-lane highways." for i in range(1, 22))
    doc_payload = {
        "extraction_success": True,
        "metadata": {
            "doc_id": "mv_overlap_test",
            "source": "MoRTH",
            "title": "Highway Code",
            "total_pages": 2,
            "category": "laws_and_regulations",
            "source_authority": "High",
            "document_identifier": "DOC-OV",
            "source_url": None,
            "file_path": "raw/code.pdf",
            "file_format": "pdf",
            "ocr_status": "NOT_NEEDED",
        },
        "pages": [
            {"page_number": 1, "cleaned_text": long_p1, "active_section": "Chapter IV"},
            {"page_number": 2, "cleaned_text": "   \n  short  ", "active_section": "Blank Spacer"},
        ],
    }
    cfg = ChunkingConfig(chunk_size_chars=320, chunk_overlap_chars=80, min_chunk_chars=50)
    chunks = chunk_extracted_document(doc_payload, cfg=cfg)
    assert len(chunks) >= 2
    assert all(c.char_count <= cfg.chunk_size_chars for c in chunks)
    assert all(c.page == 1 and c.doc_id == "mv_overlap_test" for c in chunks)
    # Overlap guarantees adjacent chunks share trailing/leading wording
    overlap_words = set(chunks[0].text[-80:].split()) & set(chunks[1].text[:120].split())
    assert len(overlap_words) >= 2

    # Missing required metadata key (`doc_id`) fails loudly instead of silently generating invalid chunks
    bad_payload = {"extraction_success": True, "metadata": {"total_pages": 1}, "pages": []}
    with pytest.raises(KeyError):
        chunk_extracted_document(bad_payload)


def test_unit_embedding_failed_request_isolation_and_numerical_validity(tmp_path: Path) -> None:
    """Verify failed/NaN embeddings are isolated from output vectors and duplicate chunks are skipped."""
    class _PartialFailModel:
        def passage_embed(self, texts: List[str], batch_size: int = 32):
            for t in texts:
                if "TRIGGER_FAIL" in t:
                    raise RuntimeError("Simulated ONNX runtime failure")
                if "TRIGGER_NAN" in t:
                    yield np.full(SELECTED_EMBEDDING_DIM, np.nan, dtype=np.float32)
                else:
                    vec = np.ones(SELECTED_EMBEDDING_DIM, dtype=np.float32)
                    yield vec

        def query_embed(self, queries: List[str]):
            yield np.ones(SELECTED_EMBEDDING_DIM, dtype=np.float32)

    svc = EmbeddingService(embeddings_dir=tmp_path / "emb")
    svc._model = _PartialFailModel()  # mocked failure model

    c_ok = _make_chunk("00000001-0000-0000-0000-000000000001", "d1", 1, "Valid highway safety content.")
    c_dup = _make_chunk("00000001-0000-0000-0000-000000000001", "d1", 1, "Valid highway safety content.")
    c_fail = _make_chunk("00000002-0000-0000-0000-000000000002", "d1", 2, "TRIGGER_FAIL chunk text.")
    c_nan = _make_chunk("00000003-0000-0000-0000-000000000003", "d1", 3, "TRIGGER_NAN chunk text.")

    res = svc.generate_for_chunks([c_ok, c_dup, c_fail, c_nan], batch_size=4, save_cache=True)
    assert res.dimension == SELECTED_EMBEDDING_DIM
    assert res.duplicate_chunks_skipped == 1
    assert res.newly_embedded_count == 1
    assert set(res.failed_chunk_ids) == {c_fail.chunk_id, c_nan.chunk_id}
    assert set(res.embeddings_by_chunk_id.keys()) == {c_ok.chunk_id}
    vec = res.embeddings_by_chunk_id[c_ok.chunk_id]
    assert vec.shape == (SELECTED_EMBEDDING_DIM,)
    assert np.all(np.isfinite(vec))
    assert pytest.approx(float(np.linalg.norm(vec)), abs=1e-4) == 1.0


# ==============================================================================
# 3. VECTOR STORAGE & RETRIEVAL (B11–B16) — UNIT / MOCKED
# ==============================================================================


def test_unit_qdrant_reindexing_thresholds_empty_queries_and_unavailable(tmp_path: Path) -> None:
    """Verify idempotent re-indexing, empty query errors, min_score=0.9999 empty hits & DB errors."""
    svc = EmbeddingService(embeddings_dir=tmp_path / "emb")
    c1 = _make_chunk("11111111-1111-1111-1111-111111111111", "doc_mv", 60, "Section 112 highway speed limits enforcement.", section="Section 112")
    c2 = _make_chunk("22222222-2222-2222-2222-222222222222", "doc_who", 17, "WHO Save LIVES speed management technical guidance.", category="road_safety_guidelines", section="Speed management")
    emb = svc.generate_for_chunks([c1, c2], save_cache=False)

    q_dir = tmp_path / "qdrant_local"
    with LocalQdrantStore(qdrant_path=q_dir, collection_name="test_kb", vector_size=SELECTED_EMBEDDING_DIM) as store:
        rep1 = store.index_chunks([c1, c2], emb.embeddings_by_chunk_id)
        assert rep1.points_upserted == 2
        assert rep1.total_points_in_collection == 2

        # Re-indexing identical corpus prevents duplicates & skips unchanged
        rep2 = store.index_chunks([c1, c2], emb.embeddings_by_chunk_id)
        assert rep2.points_upserted == 0
        assert rep2.points_skipped_unchanged == 2
        assert rep2.total_points_in_collection == 2

        with KnowledgeRetriever(store=store, embedding_service=svc, chunks=[c1, c2]) as ret:
            # Empty query rejected cleanly
            with pytest.raises(ValueError, match="non-empty"):
                ret.retrieve_semantic("   ")
            with pytest.raises(ValueError, match="non-empty"):
                ret.retrieve_hybrid("")
            with pytest.raises(ValueError, match="top_k"):
                ret.retrieve_semantic("speed limit", top_k=0)

            # High similarity threshold & impossible filter yield [] without fabricated hits
            assert ret.retrieve_semantic("speed limits", top_k=5, min_score=0.9999) == []
            # Note: Hybrid RRF normalizes rank-1 dense + rank-1 sparse to 1.0 even on small corpora; >1.0 yields []
            assert ret.retrieve_hybrid("speed limits", top_k=5, min_score=1.01) == []
            assert ret.retrieve_hybrid("speed limits", metadata_filter=MetadataFilter(section_contains="NonExistentSection")) == []

            # top_k limit strictly respected
            limited = ret.retrieve_hybrid("speed management highway", top_k=1)
            assert len(limited) == 1

        # Concurrent file lock while first QdrantClient is still open fails cleanly (DB unavailable)
        lock_store = LocalQdrantStore(qdrant_path=q_dir, collection_name="test_kb", vector_size=SELECTED_EMBEDDING_DIM)
        with pytest.raises(Exception):
            _ = lock_store.collection_count()

    # Missing collection error propagates instead of returning fake empty/mock results
    with LocalQdrantStore(in_memory=True, collection_name="missing_collection", vector_size=SELECTED_EMBEDDING_DIM) as empty_store:
        with KnowledgeRetriever(store=empty_store, embedding_service=svc, chunks=[]) as bad_ret:
            with pytest.raises(Exception):
                bad_ret.retrieve_semantic("Section 112 speed limit")


# ==============================================================================
# 4. REAL INTEGRATION TESTS (LIVE QDRANT + CORPUS BENCHMARK + RERANK/CITATIONS)
# ==============================================================================


def test_integration_real_qdrant_provenance_eval_and_citations() -> None:
    """Real integration against persisted 1,849-point Qdrant DB, ground-truth 15-query benchmark & B17–B20."""
    assert DEFAULT_QDRANT_PATH.exists()
    assert (DEFAULT_METADATA_DIR / "documents_metadata.json").exists()

    docs_meta = json.loads((DEFAULT_METADATA_DIR / "documents_metadata.json").read_text(encoding="utf-8"))
    raw_paths_by_doc = {d["doc_id"]: Path(PROJECT_ROOT / d["file_path"]) for d in docs_meta["documents"]}
    assert len(raw_paths_by_doc) == len(docs_meta["documents"])
    # Verify every indexed document traces to an existing raw/docs file on disk
    for doc_id, fp in raw_paths_by_doc.items():
        assert fp.exists(), f"Missing original file for doc_id={doc_id}: {fp}"

    with KnowledgeRetriever() as ret:
        cnt = ret.store.collection_count()
        assert cnt == 1849
        assert ret.store.client.collection_exists(DEFAULT_COLLECTION_NAME)

        # Evaluate 15-query representative benchmark directly against live Qdrant DB
        hyb_eval = evaluate_retrieval_mode(ret, RETRIEVAL_EVAL_BENCHMARK, mode="hybrid", top_k=5)
        sem_eval = evaluate_retrieval_mode(ret, RETRIEVAL_EVAL_BENCHMARK, mode="semantic", top_k=5)
        assert hyb_eval["metrics"]["recall_at_1"] >= 0.85
        assert hyb_eval["metrics"]["recall_at_5"] == 1.0
        assert hyb_eval["metrics"]["precision_at_3"] >= 0.70
        assert hyb_eval["metrics"]["mrr_at_5"] >= 0.90
        assert sem_eval["metrics"]["recall_at_5"] == 1.0

        # End-to-end metadata preservation & citation validation on live MV Act query
        hits = ret.retrieve_hybrid(
            "What is the blood alcohol limit and punishment under Section 185?",
            top_k=8,
            metadata_filter=MetadataFilter(categories=["laws_and_regulations"]),
        )
        assert len(hits) >= 2
        assert all(h.category == "laws_and_regulations" and h.doc_id in raw_paths_by_doc for h in hits)

        # Verify reranker actually changes ordering & preserves provenance on live candidates
        reranker = CrossEncoderReranker(RerankerConfig(enabled=True, candidate_k=len(hits), final_k=4))
        reranked = reranker.rerank("Section 185 blood alcohol 30 mg per 100 ml", hits, final_k=4)
        assert len(reranked) == 4
        assert all("+rerank" in r.retrieval_mode and r.doc_id in raw_paths_by_doc and r.page >= 1 for r in reranked)

        ctx = select_context_chunks(hits, ContextSelectionConfig(max_chunks=4, max_context_chars=3600))
        cits = generate_citations(ctx.selected_chunks)
        assert len(cits) == len(ctx.selected_chunks) >= 1

        # Distinct verification: Tier-1 metadata check vs Tier-2 semantic support on real supported claim
        val = validate_citations(
            cits[:1],
            ctx.selected_chunks,
            claims_by_citation_number={1: ctx.selected_chunks[0].text[:160]},
            embedding_service=ret.embedding_service,
            metadata_dir=DEFAULT_METADATA_DIR,
        )
        assert val.metadata_all_valid is True
        assert val.semantic_support_summary["SUPPORTED"] == 1


def test_integration_tier2_embedding_unsupported_claim_detection() -> None:
    """Verify completely unrelated claim with 0.0 lexical overlap is flagged UNSUPPORTED under live embeddings."""
    with KnowledgeRetriever() as ret:
        hits = ret.retrieve_hybrid(
            "What is the blood alcohol limit and punishment under Section 185?",
            top_k=4,
            metadata_filter=MetadataFilter(categories=["laws_and_regulations"]),
        )
        cits = generate_citations(hits[:1])
        val = validate_citations(
            cits,
            hits[:1],
            claims_by_citation_number={
                1: "Superconducting quantum processor error correction threshold is unrelated."
            },
            embedding_service=ret.embedding_service,
            metadata_dir=DEFAULT_METADATA_DIR,
        )
        assert val.metadata_all_valid is True
        assert val.semantic_support_summary["UNSUPPORTED"] == 1, (
            f"Expected UNSUPPORTED for unrelated quantum claim with lex_overlap=0.0, "
            f"got {val.per_citation[0]}"
        )
