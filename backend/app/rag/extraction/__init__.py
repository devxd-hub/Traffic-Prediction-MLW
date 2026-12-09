"""Document extraction, text cleaning, and OCR assessment for ROADGUARD RAG (B4–B6)."""

from .cleaner import (
    clean_page_lines,
    clean_text_block,
    detect_repeated_headers_footers,
    extract_headings_from_text,
    table_to_markdown,
)
from .extractor import (
    ExtractionResult,
    check_ocr_backend_availability,
    extract_document,
)

__all__ = [
    "ExtractionResult",
    "check_ocr_backend_availability",
    "clean_page_lines",
    "clean_text_block",
    "detect_repeated_headers_footers",
    "extract_document",
    "extract_headings_from_text",
    "table_to_markdown",
]
