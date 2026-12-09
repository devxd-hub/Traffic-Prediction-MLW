"""ROADGUARD Knowledge Ingestion Pipeline & Source Metadata Modules (B1–B7)."""

from .pipeline import (
    DEFAULT_QUALITY_REPORT_MD,
    DocumentIngestionSummary,
    QualityCheckIssue,
    discover_knowledge_files,
    ensure_knowledge_directories,
    run_knowledge_ingestion,
)
from .schemas import (
    DocumentMetadata,
    ExtractedDocument,
    ExtractedPage,
    ExtractedTable,
    IngestionValidationError,
    KnowledgeSourceRecord,
    SUPPORTED_CATEGORIES,
    SUPPORTED_EXTENSIONS,
)
from .sources import (
    AUTHORITATIVE_SOURCES,
    DEFAULT_DOCS_ML_DIR,
    DEFAULT_KNOWLEDGE_DIR,
    DEFAULT_METADATA_DIR,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    resolve_source_for_file,
)

__all__ = [
    "AUTHORITATIVE_SOURCES",
    "DEFAULT_DOCS_ML_DIR",
    "DEFAULT_KNOWLEDGE_DIR",
    "DEFAULT_METADATA_DIR",
    "DEFAULT_PROCESSED_DIR",
    "DEFAULT_QUALITY_REPORT_MD",
    "DEFAULT_RAW_DIR",
    "DocumentIngestionSummary",
    "DocumentMetadata",
    "ExtractedDocument",
    "ExtractedPage",
    "ExtractedTable",
    "IngestionValidationError",
    "KnowledgeSourceRecord",
    "QualityCheckIssue",
    "SUPPORTED_CATEGORIES",
    "SUPPORTED_EXTENSIONS",
    "discover_knowledge_files",
    "ensure_knowledge_directories",
    "resolve_source_for_file",
    "run_knowledge_ingestion",
]
