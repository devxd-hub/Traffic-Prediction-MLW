# ROADGUARD — Group B Chunking, Embeddings & Vector Retrieval Pipeline (B8–B16)

**Packages:**
- Chunking (`B8`): [`backend/app/rag/chunking/`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/chunking/__init__.py)
- Embeddings (`B9–B10`): [`backend/app/rag/embeddings/`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/embeddings/__init__.py)
- Retrieval & Evaluation (`B11–B16`): [`backend/app/rag/retrieval/`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/retrieval/__init__.py)

**Reproducible CLI:** `python -B -m training.rag_index_and_eval` ([`training/rag_index_and_eval.py`](file:///e:/PROJECTS/ROADGUARD-1/training/rag_index_and_eval.py))  
**Test Suite:** [`backend/tests/rag/test_b8_b16_retrieval.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/tests/rag/test_b8_b16_retrieval.py)

---

## 1. Knowledge Chunking (`B8`)

Implemented in [`chunker.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/chunking/chunker.py) over validated B1–B7 processed JSON bundles (`data/knowledge/processed/`):
- **Configuration (`ChunkingConfig` v`B8.1.0`):**
  - `chunk_size_chars = 1200` (fits comfortably inside the `512`-token context limit of `bge-small-en-v1.5`)
  - `chunk_overlap_chars = 200`
  - `min_chunk_chars = 50`
  - `include_tables = True` (Markdown tables attached cleanly to page text when not already embedded)
- **Structure Preservation & Deduplication:** Splits on paragraph boundaries and flushes cleanly prior to statutory/Markdown section headers (`CHAPTER`, `PART`, `Section`, `Rule`, `#`); attaches exact `doc_id`, `page`, `total_pages`, `section`, `category`, `source`, `title`, `document_identifier`, `publication_date`, and `source_url`; deduplicates identical chunk hashes (`doc_id:sha256`).
- **Observed Output (`data/knowledge/chunks/`):** **`1,849` chunks** across all `37` processed documents (`avg_chunk_chars = 905.59`):
  - `laws_and_regulations`: `675`
  - `technical_documentation`: `429`
  - `road_safety_guidelines`: `417`
  - `government_reports`: `228`
  - `research_papers`: `100`

---

## 2. Embedding Model Selection & Generation (`B9–B10`)

- **Selected Model:** **`BAAI/bge-small-en-v1.5`** (`fastembed-0.9.1/bge-small-en-v1.5` on `onnxruntime 1.23.2` CPU)
- **Vector Dimensions:** **`384`** (L2-normalized float32 vectors)
- **Candidate Comparison Justification:**
  - *Why not `BAAI/bge-m3`?* `bge-m3` (`2.27` GB, `1024` dims) targets multilingual retrieval via `FlagEmbedding`/`PyTorch`. Every ROADGUARD corpus document (`37/37`) is English, making `bge-small-en-v1.5` (~`67` MB ONNX, `512` max tokens, fast CPU inference without `torch`) dramatically leaner and faster.
  - *Why not `all-MiniLM-L6-v2`?* Truncates at `256` tokens vs. `512` tokens in `bge-small-en-v1.5`.
- **Incremental Batch Generation (`EmbeddingService`):** Caches vectors and SHA-256 content hashes in `data/knowledge/embeddings/embedding_manifest.json` + `vectors.npy` (`reused_cached_count` skips unchanged chunks) and isolates failing chunks explicitly (`1,849` embedded, `0` failures). Enforces strict indexing vs. query-time parity (`passage_embed` + `query_embed` on the exact same model).

---

## 3. Local Vector Database & Indexing (`B11–B12`)

- **Vector Engine:** **Embedded Local Qdrant** (`qdrant-client 1.20.0`, path `data/knowledge/qdrant_db/`, zero Docker or cloud dependencies)
- **Collection:** `roadguard_knowledge` (`VectorParams(size=384, distance=Distance.COSINE)`)
- **Stored Point Payload:** `chunk_id` (deterministic UUIDv5), `chunk_key`, `doc_id`, `page`, `total_pages`, `section`, `text`, `char_count`, `content_sha256`, `source`, `title`, `category`, `source_authority`, `document_identifier`, `publication_date`, `source_url`, `file_path`, `ocr_status`, `embedding_model`, `embedding_version`.
- **Incremental & Rebuildable Indexing:** Tracks `{chunk_id: content_sha256}` in `roadguard_knowledge_index_manifest.json`; upserts only modified/new chunks and prunes stale points automatically, while `--rebuild` reconstructs the collection from scratch (`1,849` points indexed across `37` unique documents).

---

## 4. Retrieval, Metadata Filtering & Hybrid Justification (`B13–B15`)

Implemented in [`retriever.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/retrieval/retriever.py):
- **Semantic Retrieval (`retrieve_semantic`):** Qdrant Cosine nearest neighbors (`query_points`) supporting `top_k`, `min_score`, and native `MetadataFilter` (`categories`, `doc_ids`, `sources`, `document_identifiers`, `page`, `section_contains`).
- **Hybrid Retrieval (`retrieve_hybrid`):** Combines dense cosine Qdrant candidates with in-corpus `BM25LexicalIndex` rankings via **Weighted Reciprocal Rank Fusion (`dense_weight=0.60`, `sparse_weight=0.40`, `rrf_k=60`)**. This captures exact legal section numbers (`Section 185`, `Section 134A`) and ROADGUARD technical identifiers (`0/532`, `NOT_CALIBRATED`) alongside semantic context.

---

## 5. Retrieval Evaluation Methodology & Actual Results (`B16`)

Evaluated across `15` domain-grounded benchmark queries (`RETRIEVAL_EVAL_BENCHMARK` in [`evaluation.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/retrieval/evaluation.py)) spanning all `5` knowledge categories, where relevance requires matching both an expected authoritative `doc_id` prefix AND core textual/statutory evidence keywords.

Observed metrics (`reports/rag/RETRIEVAL_EVALUATION_REPORT.md`):

| Mode | Recall@1 | Recall@3 | Recall@5 | Precision@3 | Precision@5 | MRR@5 | Category Coverage | Unique Docs Surfaced | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `semantic` (Qdrant Cosine) | `0.8667` | `0.8667` | `1.0000` | `0.6889` | `0.6533` | `0.9000` | `100.0%` | `17` | `37.95 ms` |
| `hybrid_rrf` (Dense + BM25) | **`0.9333`** | **`1.0000`** | `1.0000` | **`0.8000`** | **`0.7467`** | **`0.9667`** | `100.0%` | **`18`** | **`29.43 ms`** |

- **Hybrid Justification Confirmed:** Hybrid RRF improves `Recall@1` (`+6.7%`), `Recall@3` (`+13.3% -> 100%`), `Precision@3` (`+11.1%`), `Precision@5` (`+9.3%`), and `MRR@5` (`+6.7%`) over Semantic-Only retrieval on exact legal sections and model metrics.
- **Metadata Filtering Verification (`B15`):** All `5` category filters (`laws_only`, `research_only`, `tech_only`, `who_only`, `gov_only`) achieved **`100%` purity (`all_filters_passed_purity = True`)** in both Semantic and Hybrid modes.

---

## 6. Known Limitations & Next Step (`B17`)

1. Embedded Qdrant disk mode uses single-process file locking (`portalocker`) on Windows; always open/close `KnowledgeRetriever` cleanly in concurrent contexts (or switch to a local Qdrant server service if multi-worker HTTP concurrency is added in Group C).
2. Uncollected external regulatory texts (`CMVR 1989`, `MoRTH Driving Regulations 2017`, paid `IRC` standards) remain outside the searchable index.
3. Ready for **B17** (LLM reasoning / RAG generation orchestration, excluded from this B8–B16 scope).
