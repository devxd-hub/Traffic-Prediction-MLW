"""Unified Knowledge Collection, Extraction, Cleaning & Quality Pipeline (B2–B7)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from backend.app.rag.extraction import (
    ExtractionResult,
    check_ocr_backend_availability,
    extract_document,
)
from .schemas import (
    DocumentMetadata,
    ExtractedDocument,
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
    PROJECT_ROOT,
    resolve_source_for_file,
)

DEFAULT_QUALITY_REPORT_MD = PROJECT_ROOT / "reports" / "rag" / "KNOWLEDGE_INGESTION_QUALITY_REPORT.md"


@dataclass(frozen=True)
class QualityCheckIssue:
    """Single quality/validation finding recorded during ingestion."""

    check_type: str  # empty_document | duplicate_file | failed_extraction | missing_metadata | invalid_page_ref | unsupported_format | ocr_required_or_failed
    severity: str    # ERROR | WARNING
    file_path: str
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DocumentIngestionSummary:
    """Per-file outcome summary recorded inside quality_report.json."""

    doc_id: str
    file_path: str
    category: str
    file_format: str
    sha256: str
    file_size_bytes: int
    status: str  # PROCESSED | SKIPPED_DUPLICATE | FAILED | UNSUPPORTED
    total_pages: int
    valid_pages: int
    empty_pages: int
    raw_chars_total: int
    cleaned_chars_total: int
    tables_extracted: int
    headings_count: int
    ocr_status: str
    ocr_required_pages: List[int] = field(default_factory=list)
    processed_json_path: Optional[str] = None
    issues: List[QualityCheckIssue] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            **{k: v for k, v in asdict(self).items() if k != "issues"},
            "issues": [i.to_dict() for i in self.issues],
        }


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def ensure_knowledge_directories(
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    metadata_dir: Path = DEFAULT_METADATA_DIR,
) -> None:
    """Create category folders cleanly under data/knowledge/."""
    for base in (raw_dir, processed_dir):
        base.mkdir(parents=True, exist_ok=True)
        for cat in SUPPORTED_CATEGORIES:
            (base / cat).mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)


def discover_knowledge_files(
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    include_repo_technical_docs: bool = True,
    docs_ml_dir: Path = DEFAULT_DOCS_ML_DIR,
) -> List[Tuple[Path, str]]:
    """Discover raw external knowledge files plus existing in-place technical docs without copying."""
    discovered: List[Tuple[Path, str]] = []
    seen_resolved: set[Path] = set()

    if raw_dir.exists():
        for cat in SUPPORTED_CATEGORIES:
            cat_dir = raw_dir / cat
            if not cat_dir.exists():
                continue
            for p in sorted(cat_dir.rglob("*")):
                if not p.is_file() or p.name.startswith(".") or p.name == ".gitkeep":
                    continue
                rp = p.resolve()
                if rp not in seen_resolved:
                    seen_resolved.add(rp)
                    discovered.append((p, cat))

    if include_repo_technical_docs and docs_ml_dir.exists():
        for p in sorted(docs_ml_dir.rglob("*.md")):
            if not p.is_file() or p.name.startswith("."):
                continue
            rp = p.resolve()
            if rp not in seen_resolved:
                seen_resolved.add(rp)
                discovered.append((p, "technical_documentation"))

    return discovered


def _validate_extracted_document(
    doc: ExtractedDocument,
) -> List[QualityCheckIssue]:
    """Run B7 structural, metadata, page-reference, emptiness, and OCR quality checks."""
    issues: List[QualityCheckIssue] = []
    rel_path = doc.metadata.file_path

    if not doc.extraction_success:
        issues.append(QualityCheckIssue(
            check_type="failed_extraction",
            severity="ERROR",
            file_path=rel_path,
            message=doc.extraction_error or "Unknown extraction failure.",
        ))
        return issues

    for msg in doc.metadata.validate():
        issues.append(QualityCheckIssue(
            check_type="missing_metadata",
            severity="ERROR",
            file_path=rel_path,
            message=msg,
        ))

    if doc.metadata.file_size_bytes == 0:
        issues.append(QualityCheckIssue(
            check_type="empty_document",
            severity="ERROR",
            file_path=rel_path,
            message="File has 0 bytes.",
        ))

    total_clean_chars = sum(p.cleaned_char_count for p in doc.pages)
    if total_clean_chars == 0:
        issues.append(QualityCheckIssue(
            check_type="empty_document",
            severity="ERROR",
            file_path=rel_path,
            message="Document yielded 0 cleaned characters across all pages.",
        ))

    seen_pages: set[int] = set()
    for p in doc.pages:
        if p.page_number < 1 or p.page_number > doc.metadata.total_pages or p.page_number in seen_pages:
            issues.append(QualityCheckIssue(
                check_type="invalid_page_ref",
                severity="ERROR",
                file_path=rel_path,
                message=f"Invalid or duplicate page_number={p.page_number} (total_pages={doc.metadata.total_pages}).",
            ))
        seen_pages.add(p.page_number)

        if p.metadata is not None:
            for msg in p.metadata.validate():
                issues.append(QualityCheckIssue(
                    check_type="missing_metadata",
                    severity="ERROR",
                    file_path=rel_path,
                    message=f"Page {p.page_number}: {msg}",
                ))

        if p.needs_ocr and not p.ocr_applied:
            issues.append(QualityCheckIssue(
                check_type="ocr_required_or_failed",
                severity="WARNING",
                file_path=rel_path,
                message=f"Page {p.page_number} has <40 chars & {p.image_count} image(s) (image cover/diagram or scan): {p.ocr_error or 'OCR not applied'}.",
            ))

    return issues


def run_knowledge_ingestion(
    *,
    raw_dir: Path = DEFAULT_RAW_DIR,
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    metadata_dir: Path = DEFAULT_METADATA_DIR,
    quality_report_md_path: Path = DEFAULT_QUALITY_REPORT_MD,
    include_repo_technical_docs: bool = True,
    docs_ml_dir: Path = DEFAULT_DOCS_ML_DIR,
    run_ocr_if_needed: bool = False,
) -> Dict[str, Any]:
    """Execute complete B1–B7 collection verification, extraction, cleaning, and quality audit."""
    ensure_knowledge_directories(raw_dir, processed_dir, metadata_dir)
    files = discover_knowledge_files(
        raw_dir=raw_dir,
        include_repo_technical_docs=include_repo_technical_docs,
        docs_ml_dir=docs_ml_dir,
    )

    ocr_env = check_ocr_backend_availability()
    seen_hashes: Dict[str, str] = {}
    doc_summaries: List[DocumentIngestionSummary] = []
    documents_metadata_index: List[Dict[str, Any]] = []
    all_issues: List[QualityCheckIssue] = []

    for f_path, category in files:
        try:
            rel_path = f_path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except ValueError:
            rel_path = f_path.as_posix()

        file_bytes = f_path.stat().st_size
        file_sha = _sha256_file(f_path)
        ext = f_path.suffix.lower()

        if ext not in SUPPORTED_EXTENSIONS:
            issue = QualityCheckIssue(
                check_type="unsupported_format",
                severity="WARNING",
                file_path=rel_path,
                message=f"Skipping unsupported file format '{ext}'. Supported: {SUPPORTED_EXTENSIONS}.",
            )
            all_issues.append(issue)
            doc_summaries.append(DocumentIngestionSummary(
                doc_id=f"unsupported_{file_sha[:12]}",
                file_path=rel_path,
                category=category,
                file_format=ext.lstrip(".") or "unknown",
                sha256=file_sha,
                file_size_bytes=file_bytes,
                status="UNSUPPORTED",
                total_pages=0,
                valid_pages=0,
                empty_pages=0,
                raw_chars_total=0,
                cleaned_chars_total=0,
                tables_extracted=0,
                headings_count=0,
                ocr_status="UNSUPPORTED_FORMAT",
                issues=[issue],
            ))
            continue

        # Duplicate SHA-256 detection
        if file_sha in seen_hashes:
            issue = QualityCheckIssue(
                check_type="duplicate_file",
                severity="WARNING",
                file_path=rel_path,
                message=f"Duplicate SHA-256 identical to '{seen_hashes[file_sha]}'; skipping redundant processing.",
            )
            all_issues.append(issue)
            doc_summaries.append(DocumentIngestionSummary(
                doc_id=f"dup_{file_sha[:12]}",
                file_path=rel_path,
                category=category,
                file_format=ext.lstrip("."),
                sha256=file_sha,
                file_size_bytes=file_bytes,
                status="SKIPPED_DUPLICATE",
                total_pages=0,
                valid_pages=0,
                empty_pages=0,
                raw_chars_total=0,
                cleaned_chars_total=0,
                tables_extracted=0,
                headings_count=0,
                ocr_status="SKIPPED_DUPLICATE",
                issues=[issue],
            ))
            continue

        seen_hashes[file_sha] = rel_path

        # Extract & clean
        ext_res: ExtractionResult = extract_document(
            f_path, run_ocr_if_needed=run_ocr_if_needed
        )
        src_rec = resolve_source_for_file(f_path, category, PROJECT_ROOT)
        doc_id = f"{category}_{f_path.stem}_{file_sha[:8]}"

        doc_meta = DocumentMetadata(
            doc_id=doc_id,
            source=src_rec.publisher,
            title=src_rec.title if src_rec.source_id != "uncatalogued_local_file" else ext_res.document_title,
            page=None,
            total_pages=max(1, ext_res.total_pages) if ext_res.success else 0,
            section=ext_res.pages[0].active_section if ext_res.pages else None,
            publication_date=src_rec.publication_date,
            category=category,
            source_authority=f"{src_rec.authority_level} ({src_rec.reliability_score})",
            document_identifier=src_rec.document_identifier,
            source_url=src_rec.source_url,
            file_path=rel_path,
            file_format=ext_res.file_format,
            sha256=file_sha,
            file_size_bytes=file_bytes,
            ocr_status=ext_res.ocr_status,
        )

        # Attach page-level DocumentMetadata (exact page number + active section)
        headings_index: List[Dict[str, Any]] = []
        for pg in ext_res.pages:
            pg.metadata = DocumentMetadata(
                doc_id=doc_id,
                source=doc_meta.source,
                title=doc_meta.title,
                page=pg.page_number,
                total_pages=doc_meta.total_pages,
                section=pg.active_section,
                publication_date=doc_meta.publication_date,
                category=doc_meta.category,
                source_authority=doc_meta.source_authority,
                document_identifier=doc_meta.document_identifier,
                source_url=doc_meta.source_url,
                file_path=doc_meta.file_path,
                file_format=doc_meta.file_format,
                sha256=doc_meta.sha256,
                file_size_bytes=doc_meta.file_size_bytes,
                ocr_status=doc_meta.ocr_status,
            )
            for h in pg.headings:
                headings_index.append({"page": pg.page_number, "heading": h})

        proc_doc = ExtractedDocument(
            metadata=doc_meta,
            pages=ext_res.pages,
            headings_index=headings_index,
            extraction_method=ext_res.extraction_method,
            extraction_success=ext_res.success,
            extraction_error=ext_res.error,
            ocr_required_pages=ext_res.ocr_required_pages,
        )

        doc_issues = _validate_extracted_document(proc_doc)
        if src_rec.source_id == "uncatalogued_local_file":
            doc_issues.append(QualityCheckIssue(
                check_type="missing_metadata",
                severity="WARNING",
                file_path=rel_path,
                message="File not matched in AUTHORITATIVE_SOURCES registry; defaulted to UNVERIFIED_LOCAL_SOURCE.",
            ))
        all_issues.extend(doc_issues)

        has_fatal = any(i.severity == "ERROR" for i in doc_issues)
        out_json_path: Optional[Path] = None
        if ext_res.success and not has_fatal:
            out_json_path = processed_dir / category / f"{doc_id}.json"
            out_json_path.parent.mkdir(parents=True, exist_ok=True)
            out_json_path.write_text(json.dumps(proc_doc.to_dict(), indent=2), encoding="utf-8")
            documents_metadata_index.append({
                **doc_meta.to_dict(),
                "processed_json_path": str(out_json_path),
                "tables_extracted": sum(len(p.tables) for p in ext_res.pages),
                "headings_count": len(headings_index),
            })

        valid_pgs = sum(1 for p in ext_res.pages if p.cleaned_char_count > 0)
        empty_pgs = sum(1 for p in ext_res.pages if p.cleaned_char_count == 0)
        doc_summaries.append(DocumentIngestionSummary(
            doc_id=doc_id,
            file_path=rel_path,
            category=category,
            file_format=ext_res.file_format,
            sha256=file_sha,
            file_size_bytes=file_bytes,
            status="PROCESSED" if (ext_res.success and not has_fatal) else "FAILED",
            total_pages=ext_res.total_pages,
            valid_pages=valid_pgs,
            empty_pages=empty_pgs,
            raw_chars_total=sum(p.raw_char_count for p in ext_res.pages),
            cleaned_chars_total=sum(p.cleaned_char_count for p in ext_res.pages),
            tables_extracted=sum(len(p.tables) for p in ext_res.pages),
            headings_count=len(headings_index),
            ocr_status=ext_res.ocr_status,
            ocr_required_pages=ext_res.ocr_required_pages,
            processed_json_path=str(out_json_path) if out_json_path else None,
            issues=doc_issues,
        ))

    # Write canonical metadata & quality artifacts (B1–B7 deliverables)
    source_inventory_payload = {
        "generated_at_utc": _utc_now_iso(),
        "total_catalogued_sources": len(AUTHORITATIVE_SOURCES),
        "sources": [s.to_dict() for s in AUTHORITATIVE_SOURCES],
    }
    (metadata_dir / "source_inventory.json").write_text(
        json.dumps(source_inventory_payload, indent=2), encoding="utf-8"
    )

    docs_meta_payload = {
        "generated_at_utc": _utc_now_iso(),
        "total_indexed_documents": len(documents_metadata_index),
        "documents": documents_metadata_index,
    }
    (metadata_dir / "documents_metadata.json").write_text(
        json.dumps(docs_meta_payload, indent=2), encoding="utf-8"
    )

    processed_cnt = sum(1 for d in doc_summaries if d.status == "PROCESSED")
    failed_cnt = sum(1 for d in doc_summaries if d.status == "FAILED")
    dup_cnt = sum(1 for d in doc_summaries if d.status == "SKIPPED_DUPLICATE")
    unsup_cnt = sum(1 for d in doc_summaries if d.status == "UNSUPPORTED")

    quality_payload = {
        "generated_at_utc": _utc_now_iso(),
        "ocr_environment": ocr_env,
        "summary": {
            "total_files_scanned": len(doc_summaries),
            "processed_documents": processed_cnt,
            "failed_documents": failed_cnt,
            "duplicate_files_skipped": dup_cnt,
            "unsupported_files_skipped": unsup_cnt,
            "total_pages_processed": sum(d.total_pages for d in doc_summaries if d.status == "PROCESSED"),
            "total_valid_text_pages": sum(d.valid_pages for d in doc_summaries if d.status == "PROCESSED"),
            "total_tables_extracted": sum(d.tables_extracted for d in doc_summaries if d.status == "PROCESSED"),
            "total_cleaned_characters": sum(d.cleaned_chars_total for d in doc_summaries if d.status == "PROCESSED"),
            "error_issues_count": sum(1 for i in all_issues if i.severity == "ERROR"),
            "warning_issues_count": sum(1 for i in all_issues if i.severity == "WARNING"),
        },
        "documents": [d.to_dict() for d in doc_summaries],
        "issues": [i.to_dict() for i in all_issues],
    }
    (metadata_dir / "quality_report.json").write_text(
        json.dumps(quality_payload, indent=2), encoding="utf-8"
    )

    _write_quality_markdown(quality_payload, source_inventory_payload, quality_report_md_path)
    return quality_payload


def _write_quality_markdown(
    q_payload: Mapping[str, Any],
    src_payload: Mapping[str, Any],
    out_md: Path,
) -> Path:
    out_md.parent.mkdir(parents=True, exist_ok=True)
    s = q_payload["summary"]
    ocr = q_payload["ocr_environment"]

    lines: List[str] = [
        "# ROADGUARD — Group B Knowledge Ingestion & Quality Report (B1–B7)",
        "",
        f"**Generated At (UTC):** `{q_payload['generated_at_utc']}`",
        "",
        "## 1. Summary Metrics",
        f"- **Files Scanned:** `{s['total_files_scanned']}`",
        f"- **Successfully Processed & Extracted:** `{s['processed_documents']}`",
        f"- **Failed:** `{s['failed_documents']}` | **Duplicates Skipped:** `{s['duplicate_files_skipped']}` | **Unsupported Skipped:** `{s['unsupported_files_skipped']}`",
        f"- **Total Pages / Units:** `{s['total_pages_processed']}` (`{s['total_valid_text_pages']}` with extractable text)",
        f"- **Tables Extracted:** `{s['total_tables_extracted']}` | **Total Cleaned Characters:** `{s['total_cleaned_characters']:,}`",
        f"- **OCR Environment:** `paddleocr={ocr['paddleocr_installed']}`, `pytesseract={ocr['pytesseract_installed']}`",
        "",
        "## 2. Authoritative Knowledge Sources (B1 & B3)",
        "| ID | Title | Publisher | Category | Date | Acquisition Status | Reliability |",
        "|---|---|---|---|---|---|---|",
    ]
    for src in src_payload["sources"]:
        lines.append(
            f"| `{src['source_id']}` | {src['title']} | {src['publisher']} | `{src['category']}` | {src['publication_date'] or '-'} | `{src['acquisition_status']}` | {src['reliability_score']} |"
        )

    lines.extend([
        "",
        "## 3. Extracted Document Inventory & Quality Checks (B4–B7)",
        "| Doc ID | Category | Format | Status | Pages (Valid/Total) | Cleaned Chars | Tables | OCR Status |",
        "|---|---|---|---|---:|---:|---:|---|",
    ])
    for d in q_payload["documents"]:
        lines.append(
            f"| `{d['doc_id']}` | `{d['category']}` | `{d['file_format']}` | `{d['status']}` | {d['valid_pages']}/{d['total_pages']} | {d['cleaned_chars_total']:,} | {d['tables_extracted']} | `{d['ocr_status']}` |"
        )

    if q_payload["issues"]:
        lines.extend([
            "",
            "## 4. Quality Findings & Warnings",
            "| Severity | Check Type | File | Message |",
            "|---|---|---|---|",
        ])
        for iss in q_payload["issues"]:
            lines.append(f"| `{iss['severity']}` | `{iss['check_type']}` | `{iss['file_path']}` | {iss['message']} |")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_md
