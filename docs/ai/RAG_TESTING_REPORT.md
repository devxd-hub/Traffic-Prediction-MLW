# ROADGUARD — Group B RAG Pipeline Testing Report (`B1–B20`)

**Report Date:** 2026-12-08  
**Test Suite Directory:** [`backend/tests/rag/`](file:///e:/PROJECTS/ROADGUARD-1/backend/tests/rag/)  
**Machine-Readable Results:** [`reports/ai/rag_test_results.json`](file:///e:/PROJECTS/ROADGUARD-1/reports/ai/rag_test_results.json)  
**Structured Summary:** [`reports/ai/rag_test_results.md`](file:///e:/PROJECTS/ROADGUARD-1/reports/ai/rag_test_results.md)

---

## 1. Executive Summary & Overall Status

The complete Group B knowledge ingestion, chunking, embedding, Qdrant vector storage, retrieval, reranking, context selection, and citation validation pipeline (`B1–B20`) was tested across **20 automated tests**:

| Test Scope | Total | Passed | Failed | Skipped |
|---|---:|---:|---:|---:|
| Unit / Mocked Tests (`test_unit_*` & fixture tests) | 15 | **15** | 0 | 0 |
| Real Corpus & Live Qdrant Integration Tests (`test_real_*` / `test_integration_*`) | 5 | **4** | **1** | 0 |
| **Total (`backend/tests/rag/`)** | **20** | **19** | **1** | **0** |

- **Actual RAG Pipeline Status:** **CORE PIPELINE FUNCTIONAL WITH `1` REPRODUCIBLE THRESHOLD FAILURE & `2` ALGORITHMIC/OPERATIONAL DEFECTS.**
- No retrieval algorithms or threshold parameters were modified to artificially pass tests; the single live failure (`test_integration_tier2_embedding_unsupported_claim_detection`) was retained and isolated transparently so its exact root cause is documented below.

---

## 2. Coverage Across All 4 Pipeline Stages

### 1. Ingestion & Extraction (`B1–B7`) — `100%` Unit & Real Corpus Pass
- **Valid PDF / DOCX / Markdown Extraction:** Multi-page PDFs preserve 1-indexed page numbers (`page 1..N`), structural headings (`CHAPTER`, `Section`), and Markdown tables (`95` tables across `473` real PDF pages).
- **Scanned PDF & OCR:** Image-only blank PDFs are accurately flagged (`needs_ocr=True`, `ocr_required_pages=[1]`, `ocr_required_or_failed` issue when OCR backends absent). Real-corpus OCR (`B5`) remains `PARTIAL` because `paddleocr`/`pytesseract` are `NOT_INSTALLED` (`448/448` text pages in existing `7` PDFs are natively extractable; `27` warnings correspond to non-text illustration/cover/spacer pages).
- **Empty, Corrupt, Unsupported, Duplicate & Missing Metadata:** Rejected or flagged cleanly without corrupting [`documents_metadata.json`](file:///e:/PROJECTS/ROADGUARD-1/data/knowledge/metadata/documents_metadata.json). Duplicate SHA-256 hashes skip redundant indexing (`SKIPPED_DUPLICATE`); uncatalogued local files log `missing_metadata` and tag `UNVERIFIED_LOCAL_SOURCE` instead of fabricating publishers.
- **Content-Preserving Cleaning:** Repeated running headers/footers are stripped cleanly (`min_pages=4`) while statutory numbers (`Section 112`, `Section 185`, `30 mg per 100 ml`, `Section 134A`) and ML benchmarks (`3.1498 mph`) remain intact (`1,300,860` cleaned chars across `37` verified docs).
- **Document Traceability:** Verified in integration testing that `37/37` indexed `doc_id` entries resolve to genuine files on disk (`raw/` PDFs + `docs/ml/*.md`).

### 2. Chunking & Embedding (`B8–B10`) — `100%` Pass
- **Chunk Constraints & Metadata:** Strictly enforces `chunk_size_chars`, retains overlap context between adjacent segments, preserves exact `doc_id`, `page`, `total_pages`, `section`, and `source`, skips empty/whitespace or `< min_chunk_chars` pages, and suppresses intra-document duplicate hashes (`1,849` valid chunks produced on disk). Incomplete metadata (`doc_id` missing) fails loudly with `KeyError`.
- **Embedding Validity & Failure Isolation:** Tested both real `BAAI/bge-small-en-v1.5` (`384`-d L2-normalized `float32`, query-passage parity, SHA-256 incremental cache) and mocked `RuntimeError` / `NaN` injection: failed chunks isolate into `failed_chunk_ids` and are excluded from `embeddings_by_chunk_id` and Qdrant indexing.

### 3. Vector Storage, Retrieval & Evaluation (`B11–B16`) — `100%` Pass (with Algorithmic Quirk Documented)
- **Qdrant Operations & Re-Indexing:** Tested persistent local and in-memory Qdrant (`Distance.COSINE`, `384`-d), verifying idempotent re-indexing (`points_upserted=0`, `points_skipped_unchanged=2`), stale chunk pruning, `top_k` enforcement, `MetadataFilter` isolation, and empty/invalid query rejection (`ValueError`).
- **Database Unavailable Behavior:** Verified explicit exception propagation when opening a concurrent locked `LocalQdrantStore` path or querying a missing collection (zero fabricated hits).
- **Threshold Behavior Finding:** `retrieve_semantic(..., min_score=0.9999)` cleanly returns `[]`, whereas `retrieve_hybrid(..., min_score=0.9999)` returns `#1` whenever the same chunk ranks first in both dense search and BM25 (`norm_score=1.0`), because RRF scores normalize against rank-1 max rather than raw cosine similarity.
- **Representative 15-Query Ground-Truth Evaluation (`RETRIEVAL_EVAL_BENCHMARK`):** Executed directly against the live **`1,849`-point** `roadguard_knowledge` Qdrant collection:

| Pipeline Mode | Recall@1 | Recall@3 | Recall@5 | Precision@3 | Precision@5 | MRR@5 | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `semantic` (`BAAI/bge-small-en-v1.5`) | `0.8667` | `0.8667` | `1.0000` | `0.6889` | `0.6533` | `0.9000` | `37.95 ms` |
| `hybrid_rrf` (`0.60` dense + `0.40` BM25) | **`0.9333`** | **`1.0000`** | `1.0000` | **`0.8000`** | **`0.7467`** | **`0.9667`** | **`29.43 ms`** |
| Metadata Filter Purity (`5` category checks) | — | — | — | — | — | — | **`100%` pure** |

### 4. Reranking, Context Selection & Citations (`B17–B20`) — `1` Genuine Integration Failure Isolated
- **Reranking (`B17`):** Verified `CrossEncoderReranker` (`Xenova/ms-marco-MiniLM-L-6-v2`) promotes relevant statutory passages while preserving `chunk_id`, `page`, `section`, and pre-rerank metadata; empirical benchmark shows `Recall@1` fell `0.9333 -> 0.7333` at `760.83 ms`, confirming `DEFAULT_RERANKER_ENABLED=False`.
- **Context Selection (`B18`):** Verified exact + near-duplicate (`Jaccard >= 0.72`) removal, relative score tail pruning (`0.55`), and `max_chunks` / `max_context_chars` budgets.
- **Citation Provenance (`B19–B20` Tier 1):** Verified missing optional metadata stays `None` (no hallucinated URLs/sections), real `[N]` markers resolve back to retrieved chunks and valid pages, and fabricated `doc_id` / `chunk_id` / `UNKNOWN_SOURCE` / out-of-range page / dangling `[9]` references fail strictly.
- **FAILED TEST ROOT CAUSE (`test_integration_tier2_embedding_unsupported_claim_detection`):**
  - **What Happened:** Passing an unrelated fabricated claim (`"Superconducting quantum processor error correction threshold is unrelated."`) alongside live `EmbeddingService` (`BAAI/bge-small-en-v1.5`) against MV Act Section 185 produced **`lex_overlap = 0.0`**, **`semantic_similarity = 0.4410`**, and status **`WEAK_OVERLAP`** instead of **`UNSUPPORTED`**.
  - **Exact Root Cause:** In [`citation_manager.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/citations/citation_manager.py#L317-L338), `validate_citations` triggers `WEAK_OVERLAP` whenever `sem_sim >= min_semantic_similarity * 0.8` (`0.45 * 0.8 = 0.36`). Because `BAAI/bge-small-en-v1.5` assigns cosine similarities around `0.42–0.48` even to completely unrelated English sentences, `0.4410 >= 0.36` masks zero lexical overlap (`0.0`) and prevents `UNSUPPORTED` from firing when `embedding_service` is supplied (whereas lexical-only unit mode without embeddings flags `UNSUPPORTED` properly).

---

## 3. Highest-Priority Defects to Fix

1. **Tier-2 Unsupported-Claim Threshold Calibration (`citation_manager.py`, `P1`):** Raise the `bge-small-en-v1.5` semantic similarity floor or require minimum lexical overlap (`lex_ovl > 0.0`) before upgrading `UNSUPPORTED -> WEAK_OVERLAP`, fixing `test_integration_tier2_embedding_unsupported_claim_detection`.
2. **Orchestrator Citation Validation Shortcut (`pipeline.py`, `P1`):** Separate upstream Group B integration issue identified alongside this test run — `RoadguardOrchestrator` validates `pseudo_backing` excerpts rather than full retrieved chunks and ignores `cit_val.metadata_all_valid`.
3. **Hybrid RRF Normalized `min_score` Semantic Gap (`retriever.py`, `P2`):** Allow filtering by raw pre-RRF dense cosine threshold or expose calibrated RRF cutoff notes, because normalized rank-1 RRF always hits `1.0`.
4. **OCR Runtime Availability for Scanned PDFs (`extractor.py`, `P2`):** Install `pytesseract` or `paddleocr` if non-text scanned PDFs are later introduced into `data/knowledge/raw/`.
5. **Embedded Qdrant Single-Process Lock (`vector_store.py` / `registry.py`, `P1`):** Inject a shared singleton `KnowledgeRetriever` or external Qdrant HTTP endpoint prior to Group C FastAPI concurrent requests.
