"""Document extraction (PyMuPDF PDF, Markdown, TXT, DOCX) & conditional OCR gate (B4–B5)."""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET
import zipfile

import pymupdf

from backend.app.rag.schemas import ExtractedPage, ExtractedTable, SUPPORTED_EXTENSIONS
from .cleaner import (
    clean_page_lines,
    detect_repeated_headers_footers,
    extract_headings_from_text,
    table_to_markdown,
)

# Minimum extractable characters before flagging a PDF page as needing OCR
DEFAULT_OCR_CHAR_THRESHOLD = 40


@dataclass
class ExtractionResult:
    """Raw + cleaned extraction container prior to metadata binding."""

    file_path: Path
    file_format: str
    document_title: str
    total_pages: int
    pages: List[ExtractedPage]
    extraction_method: str
    success: bool
    error: Optional[str] = None
    ocr_status: str = "NOT_NEEDED_TEXT_EXTRACTABLE"
    ocr_required_pages: List[int] = field(default_factory=list)


def check_ocr_backend_availability() -> Dict[str, Any]:
    """Detect optional OCR packages without importing or installing heavy runtimes needlessly."""
    has_paddle = importlib.util.find_spec("paddleocr") is not None
    has_tesseract = importlib.util.find_spec("pytesseract") is not None
    return {
        "paddleocr_installed": has_paddle,
        "pytesseract_installed": has_tesseract,
        "any_ocr_available": has_paddle or has_tesseract,
    }


def _extract_pdf_font_headings(page: pymupdf.Page) -> List[str]:
    """Use PyMuPDF span font sizes to detect larger title/section headings."""
    try:
        page_dict = page.get_text("dict")
    except Exception:
        return []

    spans: List[Tuple[float, str]] = []  # type: ignore[name-defined]
    font_sizes: List[float] = []
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            line_texts: List[str] = []
            max_sz = 0.0
            for sp in line.get("spans", []):
                txt = str(sp.get("text", "")).strip()
                sz = float(sp.get("size", 0.0))
                if txt and sz > 0:
                    font_sizes.append(sz)
                    line_texts.append(txt)
                    max_sz = max(max_sz, sz)
            joined = " ".join(line_texts).strip()
            if joined:
                spans.append((max_sz, joined))

    if not font_sizes:
        return []
    font_sizes.sort()
    median_sz = font_sizes[len(font_sizes) // 2]
    heading_cutoff = median_sz * 1.18
    return [txt for sz, txt in spans if sz >= heading_cutoff and 3 <= len(txt) <= 130]


def _extract_pdf_tables(page: pymupdf.Page, page_number: int) -> List[ExtractedTable]:
    """Extract clean Markdown tables from text-based PDF pages when available."""
    tables_out: List[ExtractedTable] = []
    if not hasattr(page, "find_tables"):
        return tables_out
    try:
        found = page.find_tables()
        t_list = list(found.tables) if found else []
    except Exception:
        return tables_out

    for idx, tbl in enumerate(t_list):
        try:
            raw_rows = tbl.extract()
            if not raw_rows or len(raw_rows) < 2:
                continue
            headers, body, md = table_to_markdown(raw_rows)
            if md and headers:
                tables_out.append(
                    ExtractedTable(
                        page_number=page_number,
                        table_index=idx,
                        headers=headers,
                        rows=body,
                        markdown=md,
                    )
                )
        except Exception:
            continue
    return tables_out


def _attempt_ocr_on_page(page: pymupdf.Page) -> tuple[bool, str, Optional[str]]:
    """Run OCR strictly for scanned/empty PDF pages when an OCR engine is installed."""
    avail = check_ocr_backend_availability()
    if not avail["any_ocr_available"]:
        return (
            False,
            "",
            "OCR required for scanned/low-text page, but neither paddleocr nor pytesseract is installed.",
        )

    pix = page.get_pixmap(dpi=200)
    if avail["paddleocr_installed"]:
        try:
            import numpy as np
            from PIL import Image
            from paddleocr import PaddleOCR  # type: ignore import-not-found

            ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            res = ocr.ocr(np.asarray(img), cls=True)
            lines = [line[1][0] for block in (res or []) for line in (block or [])]
            return True, "\n".join(lines), None
        except Exception as exc:
            return False, "", f"PaddleOCR failed: {exc}"

    if avail["pytesseract_installed"]:
        try:
            from PIL import Image
            import pytesseract  # type: ignore import-not-found

            img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            txt = pytesseract.image_to_string(img)
            return True, txt, None
        except Exception as exc:
            return False, "", f"pytesseract OCR failed: {exc}"

    return False, "", "No working OCR engine."


def extract_pdf(
    path: Path,
    *,
    ocr_char_threshold: int = DEFAULT_OCR_CHAR_THRESHOLD,
    run_ocr_if_needed: bool = True,
) -> ExtractionResult:
    """Extract per-page text, headings, and tables from a PDF using PyMuPDF."""
    try:
        doc = pymupdf.open(path)
    except Exception as exc:
        return ExtractionResult(
            file_path=path,
            file_format="pdf",
            document_title=path.stem.replace("_", " "),
            total_pages=0,
            pages=[],
            extraction_method="pymupdf",
            success=False,
            error=f"Failed to open PDF '{path.name}': {exc}",
            ocr_status="FAILED",
        )

    try:
        total_pages = len(doc)
        if total_pages == 0:
            return ExtractionResult(
                file_path=path,
                file_format="pdf",
                document_title=path.stem.replace("_", " "),
                total_pages=0,
                pages=[],
                extraction_method="pymupdf",
                success=False,
                error=f"PDF '{path.name}' has 0 pages.",
                ocr_status="FAILED",
            )

        meta_title = str((doc.metadata or {}).get("title") or "").strip()
        raw_texts: List[str] = []
        font_headings_per_page: List[List[str]] = []
        tables_per_page: List[List[ExtractedTable]] = []
        image_counts: List[int] = []

        for page_idx in range(total_pages):
            pg = doc[page_idx]
            txt = pg.get_text("text") or ""
            raw_texts.append(txt)
            font_headings_per_page.append(_extract_pdf_font_headings(pg))
            tables_per_page.append(_extract_pdf_tables(pg, page_idx + 1))
            image_counts.append(len(pg.get_images(full=False)))

        boilerplate = detect_repeated_headers_footers(raw_texts)
        pages_out: List[ExtractedPage] = []
        ocr_pages: List[int] = []
        ocr_failed_pages: List[int] = []
        ocr_applied_pages: List[int] = []
        current_section: Optional[str] = None

        for page_idx in range(total_pages):
            p_num = page_idx + 1
            raw_txt = raw_texts[page_idx]
            raw_chars = len(raw_txt.strip())
            img_cnt = image_counts[page_idx]

            # A page is scanned / needs OCR only if extractable text is nearly empty AND images are present (or zero text mid-doc)
            needs_ocr = (raw_chars < ocr_char_threshold and img_cnt > 0) or (raw_chars == 0 and total_pages > 1)
            ocr_applied = False
            ocr_err: Optional[str] = None

            if needs_ocr:
                ocr_pages.append(p_num)
                if run_ocr_if_needed:
                    ok_ocr, ocr_txt, ocr_err = _attempt_ocr_on_page(doc[page_idx])
                    if ok_ocr and ocr_txt.strip():
                        raw_txt = ocr_txt
                        ocr_applied = True
                        ocr_applied_pages.append(p_num)
                    else:
                        ocr_failed_pages.append(p_num)

            cleaned = clean_page_lines(raw_txt, repeated_boilerplate=boilerplate)
            headings = extract_headings_from_text(
                cleaned, extra_font_headings=font_headings_per_page[page_idx]
            )
            if headings:
                current_section = headings[0]

            pages_out.append(
                ExtractedPage(
                    page_number=p_num,
                    raw_text=raw_txt,
                    cleaned_text=cleaned,
                    headings=headings,
                    active_section=current_section,
                    tables=tables_per_page[page_idx],
                    raw_char_count=len(raw_txt),
                    cleaned_char_count=len(cleaned),
                    image_count=img_cnt,
                    needs_ocr=needs_ocr,
                    ocr_applied=ocr_applied,
                    ocr_error=ocr_err,
                )
            )

        # Infer fallback title cleanly if PDF metadata title missing or generic
        doc_title = meta_title
        if not doc_title or doc_title.lower() in ("untitled", "document"):
            first_headings = pages_out[0].headings if pages_out else []
            doc_title = first_headings[0] if first_headings else path.stem.replace("_", " ").title()

        if not ocr_pages:
            ocr_status = "NOT_NEEDED_TEXT_EXTRACTABLE"
        elif len(ocr_applied_pages) == len(ocr_pages):
            ocr_status = f"OCR_APPLIED ({len(ocr_applied_pages)}/{total_pages} pages)"
        elif ocr_failed_pages:
            avail = check_ocr_backend_availability()
            if not avail["any_ocr_available"]:
                ocr_status = f"OCR_NEEDED_NO_ENGINE ({len(ocr_pages)} low-text/image pages)"
            else:
                ocr_status = f"OCR_PARTIAL_OR_FAILED ({len(ocr_failed_pages)} failed)"
        else:
            ocr_status = f"OCR_SKIPPED ({len(ocr_pages)} low-text/image pages)"

        return ExtractionResult(
            file_path=path,
            file_format="pdf",
            document_title=doc_title,
            total_pages=total_pages,
            pages=pages_out,
            extraction_method="pymupdf",
            success=True,
            ocr_status=ocr_status,
            ocr_required_pages=ocr_pages,
        )
    finally:
        doc.close()


def _parse_markdown_tables(text: str, page_number: int = 1) -> List[ExtractedTable]:
    """Extract GitHub-flavored Markdown pipe tables cleanly."""
    lines = text.splitlines()
    tables: List[ExtractedTable] = []
    i = 0
    t_idx = 0
    while i + 1 < len(lines):
        if "|" in lines[i] and re.match(r"^\s*\|?[\s:\-|]+\|[\s:\-|]*$", lines[i + 1]):
            block: List[List[str]] = []
            j = i
            while j < len(lines) and "|" in lines[j]:
                if j == i + 1:
                    j += 1
                    continue
                cells = [c.strip() for c in lines[j].strip().strip("|").split("|")]
                block.append(cells)
                j += 1
            if len(block) >= 2:
                headers, body, md = table_to_markdown(block)
                if md:
                    tables.append(
                        ExtractedTable(
                            page_number=page_number,
                            table_index=t_idx,
                            headers=headers,
                            rows=body,
                            markdown=md,
                        )
                    )
                    t_idx += 1
            i = j
        else:
            i += 1
    return tables


def extract_text_or_markdown(path: Path) -> ExtractionResult:
    """Extract structured headings, tables, and normalized text from .md or .txt files."""
    ext = path.suffix.lower().lstrip(".")
    try:
        raw_text = path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return ExtractionResult(
            file_path=path,
            file_format=ext,
            document_title=path.stem.replace("_", " "),
            total_pages=0,
            pages=[],
            extraction_method="text_utf8",
            success=False,
            error=f"Failed reading text/markdown '{path.name}': {exc}",
            ocr_status="FAILED",
        )

    cleaned = clean_page_lines(raw_text)
    headings = extract_headings_from_text(cleaned)
    tables = _parse_markdown_tables(cleaned, page_number=1) if ext == "md" else []
    title = headings[0] if headings else path.stem.replace("_", " ").title()

    page = ExtractedPage(
        page_number=1,
        raw_text=raw_text,
        cleaned_text=cleaned,
        headings=headings,
        active_section=headings[0] if headings else None,
        tables=tables,
        raw_char_count=len(raw_text),
        cleaned_char_count=len(cleaned),
        image_count=0,
        needs_ocr=False,
        ocr_applied=False,
    )
    return ExtractionResult(
        file_path=path,
        file_format=ext,
        document_title=title,
        total_pages=1,
        pages=[page],
        extraction_method="markdown_parser" if ext == "md" else "plain_text",
        success=True,
        ocr_status="NOT_APPLICABLE_TEXT_FILE",
    )


def extract_docx(path: Path) -> ExtractionResult:
    """Extract paragraphs, headings, and tables from .docx via stdlib zipfile/XML (zero extra deps)."""
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    try:
        with zipfile.ZipFile(path, "r") as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
    except Exception as exc:
        return ExtractionResult(
            file_path=path,
            file_format="docx",
            document_title=path.stem.replace("_", " "),
            total_pages=0,
            pages=[],
            extraction_method="stdlib_docx_xml",
            success=False,
            error=f"Failed reading DOCX '{path.name}': {exc}",
            ocr_status="FAILED",
        )

    body = root.find("w:body", ns)
    paragraphs: List[str] = []
    headings: List[str] = []
    tables_out: List[ExtractedTable] = []

    if body is not None:
        t_idx = 0
        for child in body:
            tag = child.tag.split("}")[-1]
            if tag == "p":
                texts = [t.text or "" for t in child.findall(".//w:t", ns)]
                line = "".join(texts).strip()
                if line:
                    pstyle = child.find("./w:pPr/w:pStyle", ns)
                    val = pstyle.attrib.get(f"{{{ns['w']}}}val", "") if pstyle is not None else ""
                    if val.lower().startswith("heading") or val.lower() == "title":
                        headings.append(line)
                        paragraphs.append(f"## {line}")
                    else:
                        paragraphs.append(line)
            elif tag == "tbl":
                tbl_rows: List[List[str]] = []
                for tr in child.findall("./w:tr", ns):
                    r_cells = []
                    for tc in tr.findall("./w:tc", ns):
                        c_txt = "".join(t.text or "" for t in tc.findall(".//w:t", ns)).strip()
                        r_cells.append(c_txt)
                    tbl_rows.append(r_cells)
                if len(tbl_rows) >= 2:
                    headers, rows_body, md = table_to_markdown(tbl_rows)
                    if md:
                        tables_out.append(
                            ExtractedTable(
                                page_number=1,
                                table_index=t_idx,
                                headers=headers,
                                rows=rows_body,
                                markdown=md,
                            )
                        )
                        paragraphs.append(md)
                        t_idx += 1

    raw_text = "\n\n".join(paragraphs)
    cleaned = clean_page_lines(raw_text)
    all_headings = extract_headings_from_text(cleaned, extra_font_headings=headings)
    title = all_headings[0] if all_headings else path.stem.replace("_", " ").title()
    page = ExtractedPage(
        page_number=1,
        raw_text=raw_text,
        cleaned_text=cleaned,
        headings=all_headings,
        active_section=all_headings[0] if all_headings else None,
        tables=tables_out,
        raw_char_count=len(raw_text),
        cleaned_char_count=len(cleaned),
    )
    return ExtractionResult(
        file_path=path,
        file_format="docx",
        document_title=title,
        total_pages=1,
        pages=[page],
        extraction_method="stdlib_docx_xml",
        success=True,
        ocr_status="NOT_APPLICABLE_DOCX_XML",
    )


def extract_document(
    path: Path,
    *,
    ocr_char_threshold: int = DEFAULT_OCR_CHAR_THRESHOLD,
    run_ocr_if_needed: bool = True,
) -> ExtractionResult:
    """Dispatch document extraction by verified file extension."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return ExtractionResult(
            file_path=p,
            file_format="missing",
            document_title=p.stem,
            total_pages=0,
            pages=[],
            extraction_method="none",
            success=False,
            error=f"File does not exist: '{p}'.",
            ocr_status="FAILED",
        )

    ext = p.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        return ExtractionResult(
            file_path=p,
            file_format=ext.lstrip(".") or "unknown",
            document_title=p.stem,
            total_pages=0,
            pages=[],
            extraction_method="none",
            success=False,
            error=f"Unsupported format '{ext}'. Supported extensions: {SUPPORTED_EXTENSIONS}.",
            ocr_status="UNSUPPORTED_FORMAT",
        )

    if ext == ".pdf":
        return extract_pdf(
            p, ocr_char_threshold=ocr_char_threshold, run_ocr_if_needed=run_ocr_if_needed
        )
    if ext in (".md", ".txt"):
        return extract_text_or_markdown(p)
    return extract_docx(p)
