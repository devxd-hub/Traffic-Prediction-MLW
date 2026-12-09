# ROADGUARD — Group B RAG Pipeline Test Results

**Generated At (UTC):** `2026-12-08T15:08:49.987559+00:00`
**Command Executed:** `python -B -m pytest -p no:cacheprovider backend/tests/rag/ -v`

## 1. Execution Summary
| Category | Total | Passed | Failed | Skipped |
|---|---:|---:|---:|---:|
| Unit / Mocked Tests | 15 | 15 | 0 | 0 |
| Real Qdrant & Corpus Integration Tests | 5 | 4 | 1 | 0 |
| **Overall RAG Suite** | **20** | **19** | **1** | **0** |

## 2. Live Qdrant Retrieval & Reranking Metrics (`15`-Query Benchmark)
| Mode | Recall@1 | Recall@3 | Recall@5 | Precision@3 | Precision@5 | MRR@5 | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `semantic` (`bge-small-en-v1.5`) | 0.8667 | 0.8667 | 1.0 | 0.6889 | 0.6533 | 0.9 | 37.95 ms |
| `hybrid_rrf` (`0.60` dense + `0.40` BM25) | 0.9333 | 1.0 | 1.0 | 0.8 | 0.7467 | 0.9667 | 29.43 ms |
| `hybrid_rrf + ms-marco-MiniLM-L-6-v2` *(disabled default)* | 0.7333 | 0.8667 | 1.0 | 0.7778 | 0.7333 | 0.83 | 760.83 ms |

## 3. Per-Test Case Ledger
| Test Name | Kind | Status | Duration (s) |
|---|---|---|---:|
| `test_reranker_preserving_metadata_and_default_decision` | `unit_or_mocked` | **PASSED** | 0.162 |
| `test_context_selector_deduplication_tail_pruning_and_limits` | `unit_or_mocked` | **PASSED** | 0.0 |
| `test_citation_generation_missing_metadata_and_validation_tiers` | `unit_or_mocked` | **PASSED** | 0.001 |
| `test_real_end_to_end_retrieval_selection_citation_and_benchmark_report` | `real_integration` | **PASSED** | 0.959 |
| `test_authoritative_source_catalog_completeness` | `unit_or_mocked` | **PASSED** | 0.001 |
| `test_text_cleaning_boilerplate_removal_and_metadata_validation` | `unit_or_mocked` | **PASSED** | 0.001 |
| `test_extraction_formats_and_scanned_pdf_ocr_detection` | `unit_or_mocked` | **PASSED** | 0.065 |
| `test_quality_checks_empty_duplicate_corrupt_unsupported` | `unit_or_mocked` | **PASSED** | 0.06 |
| `test_real_knowledge_corpus_artifacts_generated_and_valid` | `real_integration` | **PASSED** | 0.005 |
| `test_chunking_preserves_metadata_skips_failed_and_deduplicates` | `unit_or_mocked` | **PASSED** | 0.0 |
| `test_embedding_service_incremental_cache_and_query_parity` | `unit_or_mocked` | **PASSED** | 0.388 |
| `test_in_memory_qdrant_indexing_filtering_and_hybrid_retrieval` | `unit_or_mocked` | **PASSED** | 0.379 |
| `test_real_corpus_index_and_b16_evaluation_reports` | `real_integration` | **PASSED** | 0.003 |
| `test_unit_ingestion_page_section_preservation_and_cleaning` | `unit_or_mocked` | **PASSED** | 0.037 |
| `test_unit_scanned_pdf_empty_corrupt_and_missing_metadata` | `unit_or_mocked` | **PASSED** | 0.107 |
| `test_unit_chunking_overlap_constraints_empty_and_incomplete_metadata` | `unit_or_mocked` | **PASSED** | 0.001 |
| `test_unit_embedding_failed_request_isolation_and_numerical_validity` | `unit_or_mocked` | **PASSED** | 0.011 |
| `test_unit_qdrant_reindexing_thresholds_empty_queries_and_unavailable` | `unit_or_mocked` | **PASSED** | 0.414 |
| `test_integration_real_qdrant_provenance_eval_and_citations` | `real_integration` | **PASSED** | 2.118 |
| `test_integration_tier2_embedding_unsupported_claim_detection` | `real_integration` | **FAILED** | 0.78 |

## 4. Failure Details
- **`test_integration_tier2_embedding_unsupported_claim_detection`:** `AssertionError: Expected UNSUPPORTED for unrelated quantum claim with lex_overlap=0.0, got {'citation_id': 'CIT-1', 'marker': '[1]', 'doc_id': 'laws_and_regulations_motor_vehicles_act_1988_1515b622', 'page': 89, 'metadata_valid': True, 'metadata_errors': [], 'semantic_support_status': 'WEAK_OVERLAP', 'semantic_similarity': 0.441, 'lexical_overlap_ratio': 0.0}
assert 0 == 1`

## 5. Identified Defects & Limitations
- Tier-2 citation semantic threshold calibration (citation_manager.py): BAAI/bge-small-en-v1.5 baseline cosine (~0.4410) exceeds min_semantic_similarity*0.8 (0.36), causing unrelated claims with lex_overlap=0.0 to register WEAK_OVERLAP instead of UNSUPPORTED.
- Hybrid RRF normalized min_score thresholding (retriever.py): divides RRF by rank-1 max score, allowing rank-1 dense+BM25 items to score 1.0 regardless of raw cosine similarity.
- B5 OCR runtimes (paddleocr/pytesseract) are NOT_INSTALLED; rag_ingest.py defaults --run-ocr=False; 27 low-text/image-page warnings recorded.
- 4 catalogued authoritative external sources remain uncollected (BLOCKED_BOT_GATE MoRTH, PORTAL_INTERACTIVE CMVR 1989, PAYWALLED_EXCLUDED IRC).
- Embedded Qdrant file lock (.lock) restricts storage to single-process access; headers/footers stripping skips documents under min_pages=4.
