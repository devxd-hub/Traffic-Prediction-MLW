"""Tests for ROADGUARD Group B B1-B7 Knowledge Collection, Extraction, Cleaning & Quality Checks."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import zipfile

import pymupdf
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.rag.extraction import (  # noqa: E402
    clean_page_lines,
    detect_repeated_headers_footers,
    extract_document,
)
from backend.app.rag.ingestion import (  # noqa: E402
    AUTHORITATIVE_SOURCES,
    DEFAULT_METADATA_DIR,
    DEFAULT_PROCESSED_DIR,
    DEFAULT_QUALITY_REPORT_MD,
    DocumentMetadata,
    run_knowledge_ingestion,
)


def _create_docx(path: Path) -> None:
    xml_body = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Road Safety Policy Overview</w:t></w:r></w:p>
    <w:p><w:r><w:t>Speed limits on urban arterials are enforced at 50 km/h.</w:t></w:r></w:p>
    <w:tbl>
      <w:tr><w:tc><w:p><w:r><w:t>Zone</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Limit</w:t></w:r></w:p></w:tc></w:tr>
      <w:tr><w:tc><w:p><w:r><w:t>School</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>25 km/h</w:t></w:r></w:p></w:tc></w:tr>
    </w:tbl>
  </w:body>
</w:document>"""
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", xml_body)


def test_authoritative_source_catalog_completeness() -> None:
    assert len(AUTHORITATIVE_SOURCES) >= 8
    cats = {s.category for s in AUTHORITATIVE_SOURCES}
    assert {"laws_and_regulations", "government_reports", "road_safety_guidelines", "research_papers", "technical_documentation"}.issubset(cats)
    for src in AUTHORITATIVE_SOURCES:
        assert src.title and src.publisher and src.source_url and src.document_identifier
        assert src.licensing_and_access and src.authority_level and src.reliability_score


def test_text_cleaning_boilerplate_removal_and_metadata_validation() -> None:
    pages = [
        "MINISTRY DRAFT HEADER\nCHAPTER I\nSection 1 Short title.\nword-\nwrap test.\nPage 1",
        "MINISTRY DRAFT HEADER\nSection 2 Definitions and scope.\nPage 2",
        "MINISTRY DRAFT HEADER\nSection 3 Licensing rules.\nPage 3",
        "MINISTRY DRAFT HEADER\nSection 4 Registration procedures.\nPage 4",
    ]
    boilerplate = detect_repeated_headers_footers(pages)
    assert "MINISTRY DRAFT HEADER" in boilerplate
    cleaned = clean_page_lines(pages[0], repeated_boilerplate=boilerplate)
    assert "MINISTRY DRAFT HEADER" not in cleaned
    assert "wordwrap test." in cleaned
    assert "Section 1 Short title." in cleaned

    bad_meta = DocumentMetadata(
        doc_id="",
        source="Pub",
        title="Title",
        page=12,
        total_pages=5,
        section=None,
        publication_date=None,
        category="laws_and_regulations",
        source_authority="High",
        document_identifier="ID-1",
        source_url="https://example.org",
        file_path="a.pdf",
        file_format="pdf",
        sha256="abc",
        file_size_bytes=10,
        ocr_status="NOT_NEEDED",
    )
    errs = bad_meta.validate()
    assert any("doc_id" in e for e in errs)
    assert any("page=12" in e for e in errs)


def test_extraction_formats_and_scanned_pdf_ocr_detection(tmp_path: Path) -> None:
    # 1. Text-based synthetic multi-page PDF
    pdf_path = tmp_path / "sample_law.pdf"
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "CHAPTER I\nSection 112 Limits of speed.\nNo person shall drive faster than notified.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Section 185 Driving by a drunken person.\nEnforced strictly on highways.")
    doc.save(pdf_path)
    doc.close()

    res_pdf = extract_document(pdf_path)
    assert res_pdf.success is True
    assert res_pdf.total_pages == 2
    assert res_pdf.ocr_status == "NOT_NEEDED_TEXT_EXTRACTABLE"
    assert "Section 112" in res_pdf.pages[0].cleaned_text

    # 2. Image-only (scanned simulation) PDF triggers OCR need honestly without crashing
    scan_pdf = tmp_path / "scanned_doc.pdf"
    sdoc = pymupdf.open()
    sp1 = sdoc.new_page()
    # Embed 1-pixel PNG raster image with zero text layer
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 10, 10), False)
    pix.clear_with(255)
    sp1.insert_image(pymupdf.Rect(50, 50, 150, 150), pixmap=pix)
    sdoc.save(scan_pdf)
    sdoc.close()

    res_scan = extract_document(scan_pdf, run_ocr_if_needed=True)
    assert res_scan.success is True
    assert res_scan.ocr_required_pages == [1]
    assert res_scan.pages[0].needs_ocr is True

    # 3. DOCX extraction
    docx_path = tmp_path / "guideline.docx"
    _create_docx(docx_path)
    res_docx = extract_document(docx_path)
    assert res_docx.success is True
    assert "School" in res_docx.pages[0].cleaned_text
    assert len(res_docx.pages[0].tables) == 1

    # 4. Markdown extraction
    md_path = tmp_path / "notes.md"
    md_path.write_text("# Model Card\n\n| Metric | Value |\n|---|---|\n| MAE | 3.15 |\n", encoding="utf-8")
    res_md = extract_document(md_path)
    assert res_md.success is True
    assert len(res_md.pages[0].tables) == 1


def test_quality_checks_empty_duplicate_corrupt_unsupported(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    proc = tmp_path / "proc"
    meta = tmp_path / "meta"
    md_rep = tmp_path / "quality.md"

    (raw / "laws_and_regulations").mkdir(parents=True)
    (raw / "laws_and_regulations" / "valid_a.txt").write_text("Section 112 Speed Limits on Highways.", encoding="utf-8")
    (raw / "laws_and_regulations" / "valid_dup.txt").write_text("Section 112 Speed Limits on Highways.", encoding="utf-8")
    (raw / "laws_and_regulations" / "empty_file.txt").write_text("", encoding="utf-8")
    (raw / "laws_and_regulations" / "corrupt.pdf").write_bytes(b"NOT_A_REAL_PDF")
    (raw / "laws_and_regulations" / "weird.xyz").write_bytes(b"12345")

    report = run_knowledge_ingestion(
        raw_dir=raw,
        processed_dir=proc,
        metadata_dir=meta,
        quality_report_md_path=md_rep,
        include_repo_technical_docs=False,
    )
    s = report["summary"]
    assert s["total_files_scanned"] == 5
    assert s["processed_documents"] == 1
    assert s["duplicate_files_skipped"] == 1
    assert s["unsupported_files_skipped"] == 1
    assert s["failed_documents"] == 2  # empty_file.txt + corrupt.pdf

    issue_types = {i["check_type"] for i in report["issues"]}
    assert {"duplicate_file", "unsupported_format", "empty_document", "failed_extraction"}.issubset(issue_types)


def test_real_knowledge_corpus_artifacts_generated_and_valid() -> None:
    assert (DEFAULT_METADATA_DIR / "source_inventory.json").exists()
    assert (DEFAULT_METADATA_DIR / "documents_metadata.json").exists()
    assert (DEFAULT_METADATA_DIR / "quality_report.json").exists()
    assert DEFAULT_QUALITY_REPORT_MD.exists()

    q = json.loads((DEFAULT_METADATA_DIR / "quality_report.json").read_text(encoding="utf-8"))
    s = q["summary"]
    assert s["failed_documents"] == 0
    assert s["processed_documents"] >= 30  # 7 authoritative PDFs + 27+ docs/ml/*.md files
    assert s["total_cleaned_characters"] > 500_000

    docs_meta = json.loads((DEFAULT_METADATA_DIR / "documents_metadata.json").read_text(encoding="utf-8"))
    pdf_docs = [d for d in docs_meta["documents"] if d["file_format"] == "pdf"]
    assert len(pdf_docs) == 7
    for pd_rec in pdf_docs:
        assert Path(pd_rec["processed_json_path"]).exists()
