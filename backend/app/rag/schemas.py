"""Shared schemas for ROADGUARD Group B knowledge extraction, cleaning, and metadata."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

SUPPORTED_CATEGORIES: Tuple[str, ...] = (
    "laws_and_regulations",
    "government_reports",
    "road_safety_guidelines",
    "research_papers",
    "technical_documentation",
)

SUPPORTED_EXTENSIONS: Tuple[str, ...] = (".pdf", ".md", ".txt", ".docx")


class IngestionValidationError(ValueError):
    """Raised when required knowledge metadata or document structure fails validation."""


@dataclass(frozen=True)
class KnowledgeSourceRecord:
    """Authoritative source definition (B1/B3) with explicit licensing & reliability."""

    source_id: str
    title: str
    publisher: str
    source_url: str
    publication_date: Optional[str]
    document_identifier: str
    category: str
    licensing_and_access: str
    authority_level: str
    reliability_score: str
    acquisition_status: str
    local_relpath: Optional[str] = None
    notes: str = ""

    def __post_init__(self) -> None:
        if self.category not in SUPPORTED_CATEGORIES:
            raise IngestionValidationError(f"Unsupported category '{self.category}'.")
        if not self.title.strip() or not self.publisher.strip():
            raise IngestionValidationError("Source title and publisher must be non-empty.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DocumentMetadata:
    """Metadata attached to every extracted document and unit (B7)."""

    doc_id: str
    source: str
    title: str
    page: Optional[int]
    total_pages: int
    section: Optional[str]
    publication_date: Optional[str]
    category: str
    source_authority: str
    document_identifier: str
    source_url: str
    file_path: str
    file_format: str
    sha256: str
    file_size_bytes: int
    ocr_status: str

    def validate(self) -> List[str]:
        """Return list of metadata or page reference issues (empty if valid)."""
        issues: List[str] = []
        for req_name, val in (
            ("doc_id", self.doc_id),
            ("source", self.source),
            ("title", self.title),
            ("category", self.category),
            ("source_authority", self.source_authority),
            ("document_identifier", self.document_identifier),
            ("sha256", self.sha256),
        ):
            if not isinstance(val, str) or not val.strip():
                issues.append(f"Missing required metadata field '{req_name}'.")
        if self.category not in SUPPORTED_CATEGORIES:
            issues.append(f"Invalid category '{self.category}'.")
        if self.total_pages < 1:
            issues.append(f"Invalid total_pages={self.total_pages} (must be >= 1).")
        if self.page is not None and (self.page < 1 or self.page > self.total_pages):
            issues.append(f"Invalid page reference page={self.page} outside [1, {self.total_pages}].")
        return issues

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExtractedTable:
    """Structured table extracted from PDF, Markdown, or DOCX."""

    page_number: int
    table_index: int
    headers: List[str]
    rows: List[List[str]]
    markdown: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ExtractedPage:
    """Extracted & cleaned text for a single page or section-unit with attached metadata."""

    page_number: int
    raw_text: str
    cleaned_text: str
    headings: List[str] = field(default_factory=list)
    active_section: Optional[str] = None
    tables: List[ExtractedTable] = field(default_factory=list)
    raw_char_count: int = 0
    cleaned_char_count: int = 0
    image_count: int = 0
    needs_ocr: bool = False
    ocr_applied: bool = False
    ocr_error: Optional[str] = None
    metadata: Optional[DocumentMetadata] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "page_number": self.page_number,
            "raw_char_count": self.raw_char_count,
            "cleaned_char_count": self.cleaned_char_count,
            "headings": list(self.headings),
            "active_section": self.active_section,
            "image_count": self.image_count,
            "needs_ocr": self.needs_ocr,
            "ocr_applied": self.ocr_applied,
            "ocr_error": self.ocr_error,
            "tables": [t.to_dict() for t in self.tables],
            "cleaned_text": self.cleaned_text,
            "metadata": self.metadata.to_dict() if self.metadata else None,
        }


@dataclass
class ExtractedDocument:
    """Full processed document bundle stored under data/knowledge/processed/."""

    metadata: DocumentMetadata
    pages: List[ExtractedPage]
    headings_index: List[Dict[str, Any]] = field(default_factory=list)
    extraction_method: str = ""
    extraction_success: bool = True
    extraction_error: Optional[str] = None
    ocr_required_pages: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metadata": self.metadata.to_dict(),
            "extraction_method": self.extraction_method,
            "extraction_success": self.extraction_success,
            "extraction_error": self.extraction_error,
            "ocr_required_pages": list(self.ocr_required_pages),
            "headings_index": list(self.headings_index),
            "pages": [p.to_dict() for p in self.pages],
        }
