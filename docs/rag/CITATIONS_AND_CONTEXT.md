# ROADGUARD — Group B Reranking, Context Selection & Citations (B17–B20)

**Packages:**
- Reranking & Context Selection (`B17–B18`): [`backend/app/rag/reranking/`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/reranking/__init__.py)
- Citation Generation & Validation (`B19–B20`): [`backend/app/rag/citations/`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/citations/__init__.py)

**Test Suite:** [`backend/tests/rag/test_b17_b20_citations.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/tests/rag/test_b17_b20_citations.py)

---

## 1. Retrieval Reranking Decision (`B17`)

Implemented an ONNX-compatible cross-encoder reranker (`CrossEncoderReranker` using `Xenova/ms-marco-MiniLM-L-6-v2` via `fastembed.TextCrossEncoder`) in [`reranker.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/reranking/reranker.py) that reorders `candidate_k` initial hits while preserving chunk IDs, page numbers, section titles, and original provenance.

### Empirical Benchmark Comparison (`reports/rag/reranker_comparison_results.json`)
Evaluated across all `15` grounded queries in `RETRIEVAL_EVAL_BENCHMARK` (`candidate_k = 15` -> `final_k = 5`):

| Pipeline | Recall@1 | Recall@3 | Recall@5 | Precision@3 | Precision@5 | MRR@5 | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `hybrid_rrf` (Default Baseline) | **`0.9333`** | **`1.0000`** | `1.0000` | **`0.8000`** | **`0.7467`** | **`0.9667`** | **`58.34 ms`** |
| `hybrid_rrf` + `Xenova/ms-marco-MiniLM-L-6-v2` | `0.7333` | `0.8667` | `1.0000` | `0.7778` | `0.7333` | `0.8300` | `760.83 ms` |

**Decision (`DEFAULT_RERANKER_ENABLED = False`):** Cross-encoder reranking degraded `Recall@1` (`-0.2000`), `Recall@3` (`-0.1333`), and `MRR@5` (`-0.1367`) while increasing CPU query latency by `~13.0x` (`58.34 ms` -> `760.83 ms`), because MS-MARCO web-snippet scoring down-weighted longer structured Indian statutory prose and exact technical section tokens captured accurately by Hybrid RRF. **The simpler `hybrid_rrf` path is retained as default**, while `CrossEncoderReranker` remains available opt-in via `RerankerConfig(enabled=True)`.

---

## 2. Context Selection (`B18`)

Implemented in [`context_selector.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/reranking/context_selector.py) (`select_context_chunks`, `ContextSelectionConfig`):
1. **Exact & Overlapping Deduplication:** Drops identical `chunk_id` / `content_sha256` chunks plus boundary-overlapping passages with token Jaccard similarity `>= 0.72` (`near_duplicate_jaccard_threshold`).
2. **Unrelated Tail Pruning:** Discards candidates falling below `min_relevance_score` or below `top_score * 0.55` (`relative_score_cutoff`) after rank-1.
3. **Document Diversity:** Caps single-document dominance (`max_chunks_per_doc = 3`).
4. **Budget Enforcement:** Respects `max_chunks = 5` and `max_context_chars = 4800` without dropping provenance headers (`[N] Title (Publisher, p. X, Section: Y)`).

---

## 3. Citation Generation (`B19`)

Implemented in [`citation_manager.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/citations/citation_manager.py) (`generate_citations`, `format_citations_block`). Every `Citation` record maps strictly to retrieved chunk metadata and **never invents** absent attributes (`None` preserved cleanly when `source_url` or `section` is missing):
- `citation_number`, `citation_id` (`CIT-N`), `marker` (`[N]`)
- `doc_id`, `chunk_id`, `chunk_key`
- `title`, `source` (publisher), `page`, `section`, `document_identifier`, `source_url`, `category`
- `quoted_excerpt` (`<= 180` chars from verified text) and `formatted_reference`

---

## 4. Two-Tier Citation Validation (`B20`)

`validate_citations(...)` explicitly separates hard metadata verification from heuristic textual support checks:

1. **Tier 1 — Metadata & Source Traceability (`metadata_all_valid`, hard checks):**
   - Backing `chunk_id` exists in retrieved chunks.
   - `doc_id` exists in `data/knowledge/metadata/documents_metadata.json`.
   - Required `title` & `source` non-empty (`!= "UNKNOWN_SOURCE"`).
   - Exact equality with chunk `doc_id`, `page`, `title`, and `source`, plus `1 <= page <= total_pages`.
   - Format consistency (`marker == f"[{citation_number}]"`) and detection of any dangling `[N]` markers in generated answer text.
2. **Tier 2 — Semantic & Lexical Evidence Support (`semantic_support_summary`, soft heuristic):**
   - Computes content-token lexical overlap (`_content_tokens`) and, when an embedding service is supplied, dense cosine similarity between the claim sentence and cited chunk (`SUPPORTED`, `WEAK_OVERLAP`, `UNSUPPORTED`).
   - **Important Disclaimer:** Semantic/lexical overlap confirms textual alignment with cited passages; it **does NOT guarantee real-world factual or legal correctness**.
