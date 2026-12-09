"""Reproducible CLI Runner for ROADGUARD Group B Knowledge Ingestion (B1–B7).

Usage:
    python -B -m training.rag_ingest
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.rag.ingestion import (  # noqa: E402
    DEFAULT_DOCS_ML_DIR,
    DEFAULT_METADATA_DIR,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_QUALITY_REPORT_MD,
    DEFAULT_RAW_DIR,
    run_knowledge_ingestion,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run ROADGUARD B1-B7 Knowledge Collection, Extraction, Cleaning & Quality Audit."
    )
    parser.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    parser.add_argument("--processed-dir", default=str(DEFAULT_PROCESSED_DIR))
    parser.add_argument("--metadata-dir", default=str(DEFAULT_METADATA_DIR))
    parser.add_argument("--report-md", default=str(DEFAULT_QUALITY_REPORT_MD))
    parser.add_argument("--no-repo-docs", action="store_true", help="Skip indexing docs/ml/*.md technical docs.")
    parser.add_argument("--run-ocr", action="store_true", help="Invoke installed OCR backend on image-only pages.")
    args = parser.parse_args()

    payload = run_knowledge_ingestion(
        raw_dir=Path(args.raw_dir),
        processed_dir=Path(args.processed_dir),
        metadata_dir=Path(args.metadata_dir),
        quality_report_md_path=Path(args.report_md),
        include_repo_technical_docs=not args.no_repo_docs,
        docs_ml_dir=DEFAULT_DOCS_ML_DIR,
        run_ocr_if_needed=bool(args.run_ocr),
    )
    print(json.dumps(payload["summary"], indent=2))
    return 1 if payload["summary"]["failed_documents"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
