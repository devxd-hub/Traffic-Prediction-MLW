"""Re-export shared RAG ingestion schemas without circular package dependencies."""

from backend.app.rag.schemas import (
    DocumentMetadata,
    ExtractedDocument,
    ExtractedPage,
    ExtractedTable,
    IngestionValidationError,
    KnowledgeSourceRecord,
    SUPPORTED_CATEGORIES,
    SUPPORTED_EXTENSIONS,
)

__all__ = [
    "DocumentMetadata",
    "ExtractedDocument",
    "ExtractedPage",
    "ExtractedTable",
    "IngestionValidationError",
    "KnowledgeSourceRecord",
    "SUPPORTED_CATEGORIES",
    "SUPPORTED_EXTENSIONS",
]
