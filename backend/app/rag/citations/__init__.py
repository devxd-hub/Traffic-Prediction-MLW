"""Citation generation and two-tier metadata + semantic support validation (B19–B20)."""

from .citation_manager import (
    Citation,
    CitationValidationIssue,
    CitationValidationResult,
    format_citations_block,
    generate_citations,
    validate_citations,
)

__all__ = [
    "Citation",
    "CitationValidationIssue",
    "CitationValidationResult",
    "format_citations_block",
    "generate_citations",
    "validate_citations",
]
