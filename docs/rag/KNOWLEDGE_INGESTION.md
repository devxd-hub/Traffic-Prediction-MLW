# ROADGUARD — Group B Knowledge Collection & Document Processing (B1–B7)

**Packages:** [`backend/app/rag/ingestion/`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/ingestion/__init__.py) & [`backend/app/rag/extraction/`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/extraction/__init__.py)  
**Reproducible CLI:** `python -B -m training.rag_ingest` ([`training/rag_ingest.py`](file:///e:/PROJECTS/ROADGUARD-1/training/rag_ingest.py))  
**Test Suite:** [`backend/tests/rag/test_b1_b7_ingestion.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/tests/rag/test_b1_b7_ingestion.py)

---

## 1. Pipeline Overview (B1–B7)

This pipeline builds an auditable, domain-authoritative knowledge foundation for ROADGUARD's Group B RAG system without proceeding to chunking/indexing (`B8+`):

- **B1 — Knowledge Source Identification:** Authoritative Indian statutory, government engineering, WHO guideline, peer-reviewed ML research, and internal ROADGUARD governance catalog (`AUTHORITATIVE_SOURCES` in [`sources.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/ingestion/sources.py)).
- **B2 — Collection & Repository Organization:** Original sources stored unmodified by category under `data/knowledge/raw/`, clean structured JSON bundles under `data/knowledge/processed/`, and central manifests under `data/knowledge/metadata/`. Existing repository documentation under [`docs/ml/`](file:///e:/PROJECTS/ROADGUARD-1/docs/ml/) is indexed in place rather than copied.
- **B3 — Source Quality Assessment:** Records publisher, authority level, licensing/access constraints, and honest acquisition status (`COLLECTED`, `REPOSITORY_NATIVE`, `PORTAL_INTERACTIVE`, `BLOCKED_BOT_GATE`, `PAYWALLED_EXCLUDED`). Access-restricted/anti-bot-gated and paid copyrighted standards are documented rather than bypassed.
- **B4 — Document Extraction:** Reusable extractors via `PyMuPDF 1.28.2` (`pymupdf`) for text-based PDFs (preserving 1-indexed page numbers, titles, font-size/regex headings, and `page.find_tables()` Markdown tables), UTF-8 Markdown/plain-text parsing, and stdlib XML `.docx` parsing.
- **B5 — Conditional OCR Gate:** Automatically inspects character yield and embedded raster images per PDF page (`< 40` characters & image present, or `0`-character interior pages). All `7` collected PDFs are natively text-extractable (`448/473` total pages with extractable text; remaining `25` low-text PDF pages are road-sign illustrations in MV Act 1988, cover/appendix spreads in NHAI, and blank chapter spacers in WHO reports). Heavy OCR runtimes (`PaddleOCR`, `pytesseract`) were therefore not installed, while the conditional OCR hook and warning flags remain cleanly ready if scanned PDFs are added later.
- **B6 — Cleaning:** NFKC Unicode normalization, control-character stripping, soft hyphen line-break repair, automatic detection/removal of repeated running headers/footers across multi-page documents, and preservation of legal section numbering (`CHAPTER`, `Section`, `Rule`), bullet lists, and tables.
- **B7 — Metadata & Quality Audit:** Binds complete `DocumentMetadata` at both document and per-page levels and enforces `7` quality checks (`empty_document`, `duplicate_file`, `failed_extraction`, `missing_metadata`, `invalid_page_ref`, `unsupported_format`, `ocr_required_or_failed`).

---

## 2. Knowledge Repository Layout

```text
data/knowledge/
├── raw/                             # Unmodified collected primary documents
│   ├── laws_and_regulations/
│   │   ├── motor_vehicles_act_1988.pdf
│   │   └── motor_vehicles_amendment_act_2019.pdf
│   ├── government_reports/
│   │   └── nhai_road_safety_audit_manual.pdf
│   ├── road_safety_guidelines/
│   │   ├── who_global_status_report_road_safety_2023.pdf
│   │   └── who_save_lives_road_safety_package.pdf
│   ├── research_papers/
│   │   ├── dcrnn_traffic_forecasting_li_2018.pdf
│   │   └── graph_wavenet_wu_2019.pdf
│   └── technical_documentation/     # Empty marker; docs/ml/*.md referenced in place
├── processed/<category>/<doc_id>.json  # Cleaned per-page text, headings, tables & metadata
└── metadata/
    ├── source_inventory.json        # Authoritative source catalogue (12 entries)
    ├── documents_metadata.json      # Canonical B7 metadata index (37 processed docs)
    └── quality_report.json          # Full audit metrics, per-doc summaries & warnings

reports/rag/
└── KNOWLEDGE_INGESTION_QUALITY_REPORT.md
```

---

## 3. Metadata Schema (`DocumentMetadata`)

Every processed document JSON and every extracted page unit carries:
- `doc_id`: Deterministic unique document identifier (`<category>_<stem>_<sha256[:8]>`)
- `source`: Authoritative publisher/organization name
- `title`: Official document or model-card title
- `page` & `total_pages`: Exact `1`-indexed page reference (`None` at document root) and total page/unit count
- `section`: Active hierarchical section / heading context at that page
- `publication_date`: ISO publication date where available
- `category`: One of `laws_and_regulations`, `government_reports`, `road_safety_guidelines`, `research_papers`, `technical_documentation`
- `source_authority`: Authority tier and reliability rating (`HIGH` / `CONDITIONAL`)
- `document_identifier`: Official statutory Act No., ISBN, arXiv ID, or internal doc code
- `source_url`, `file_path`, `file_format`, `sha256`, `file_size_bytes`, `ocr_status`

---

## 4. Verified Extraction & Quality Results

Executed via `python -B -m training.rag_ingest` (`reports/rag/KNOWLEDGE_INGESTION_QUALITY_REPORT.md`):
- **Files Scanned & Processed:** `37` (`7` PDFs across 4 external categories + `30` repository-native `docs/ml/*.md` files)
- **Failures / Duplicates / Unsupported:** `0` / `0` / `0` (`error_issues_count = 0`)
- **Total Pages / Units:** `473` (`448` valid text pages)
- **Cleaned Characters:** `1,300,860`
- **Structured Tables Extracted:** `95`
- **Warnings (`27`):** Page-level `ocr_required_or_failed` advisories on non-text diagram/traffic-sign pages (e.g., MV Act 1988 traffic sign illustrations, WHO blank chapter divider pages, NHAI appendix pages).

---

## 5. Known Limitations & Next Steps

1. **Blocked / Excluded External Government Documents:**
   - MoRTH *Road Accidents in India — 2022* (`morth.nic.in`) returned an automated HTML anti-bot challenge (`status=200 text/html`), and *Motor Vehicles (Driving) Regulations, 2017* (`morth.nic.in`) faces the same portal restriction. Neither was bypassed. Note that MoRTH 2024 city/state crash CSV tables remain available under `datasets/raw/road-accidents-2024-*.csv`.
   - *Central Motor Vehicles Rules, 1989 (CMVR)* is distributed across interactive `parivahan.gov.in` rule/form downloads rather than a single consolidated PDF.
   - Paid/copyrighted IRC standards (e.g., `IRC:67`, `IRC:SP:88`) were deliberately excluded from download.
2. **Scanned Diagrams / Road Sign Plates:** Pages consisting solely of traffic sign illustrations (`MV Act 1988` pp. 101–109) carry `< 40` text characters cleanly flagged via warnings; visual sign captioning/OCR is left optional for future expansion.
3. **Next Step (`B8`):** Downstream chunking & embedding indexing over `data/knowledge/processed/` and `data/knowledge/metadata/documents_metadata.json` (intentionally excluded from this B1–B7 scope).
