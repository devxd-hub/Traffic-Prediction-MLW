"""Text normalization, boilerplate removal, and structure-preserving cleaning (B6)."""

from __future__ import annotations

from collections import Counter
import re
import unicodedata
from typing import Iterable, List, Optional, Sequence, Set, Tuple

# Statutory, guideline, and technical heading patterns preserved explicitly during cleaning
_HEADING_PATTERNS = (
    re.compile(r"^#{1,6}\s+.+$"),
    re.compile(r"^(CHAPTER|PART|SCHEDULE|ANNEXURE|APPENDIX)\s+[IVXLC0-9A-Z]+.*$", re.IGNORECASE),
    re.compile(r"^(Section|Rule|Regulation|Article)\s+\d+[A-Z]?\b.*$", re.IGNORECASE),
    re.compile(r"^\d+(?:\.\d+){0,3}\s+[A-Z][A-Za-z0-9 ,():;/\-]{3,90}$"),
)

_PAGE_NUMBER_ONLY_RE = re.compile(r"^(?:page\s*)?[-–—]?\s*\d{1,4}\s*[-–—]?$", re.IGNORECASE)
_HYPHEN_LINEBREAK_RE = re.compile(r"([A-Za-z]{2,})-\n([a-z]{2,})")


def normalize_unicode_and_control(text: str) -> str:
    """Apply NFKC normalization and strip NUL/control bytes while preserving newlines/tabs."""
    norm = unicodedata.normalize("NFKC", text)
    cleaned_chars = []
    for ch in norm:
        if ch in ("\n", "\t"):
            cleaned_chars.append(ch)
        elif unicodedata.category(ch).startswith("C"):
            continue
        else:
            cleaned_chars.append(ch)
    out = "".join(cleaned_chars)
    out = out.replace("\r\n", "\n").replace("\r", "\n")
    return out


def detect_repeated_headers_footers(
    pages_text: Sequence[str],
    *,
    min_pages: int = 4,
    min_repeat_ratio: float = 0.40,
) -> Set[str]:
    """Identify running headers/footers repeated across many pages (excluding headings)."""
    if len(pages_text) < min_pages:
        return set()

    edge_counter: Counter[str] = Counter()
    for raw in pages_text:
        lines = [ln.strip() for ln in normalize_unicode_and_control(raw).splitlines() if ln.strip()]
        if not lines:
            continue
        candidates = set(lines[:2] + lines[-2:])
        for cand in candidates:
            if len(cand) > 120 or _PAGE_NUMBER_ONLY_RE.match(cand):
                continue
            if any(p.match(cand) for p in _HEADING_PATTERNS[:3]):
                continue
            edge_counter[cand] += 1

    threshold = max(3, int(len(pages_text) * min_repeat_ratio))
    return {line for line, cnt in edge_counter.items() if cnt >= threshold}


def clean_page_lines(
    raw_text: str,
    *,
    repeated_boilerplate: Optional[Set[str]] = None,
) -> str:
    """Clean one page/document preserving legal numbering, lists, tables, and headings."""
    norm = normalize_unicode_and_control(raw_text)
    boilerplate = repeated_boilerplate or set()

    kept_lines: List[str] = []
    for line in norm.splitlines():
        stripped = line.strip()
        if not stripped:
            kept_lines.append("")
            continue
        if stripped in boilerplate or _PAGE_NUMBER_ONLY_RE.match(stripped):
            continue
        # Collapse runs of internal spaces (outside leading markdown/code indentation or table pipes)
        if "|" in stripped or stripped.startswith(("-", "*", "#")):
            kept_lines.append(re.sub(r"[ \t]{2,}", " ", stripped))
        else:
            kept_lines.append(re.sub(r"[ \t]+", " ", stripped))

    joined = "\n".join(kept_lines)
    joined = _HYPHEN_LINEBREAK_RE.sub(r"\1\2", joined)
    # Collapse >=3 consecutive blank lines to 2
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def clean_text_block(raw_text: str) -> str:
    """Clean standalone text or markdown block."""
    return clean_page_lines(raw_text, repeated_boilerplate=None)


def extract_headings_from_text(
    text: str,
    *,
    extra_font_headings: Optional[Iterable[str]] = None,
) -> List[str]:
    """Detect structured section headings deterministically without inventing titles."""
    headings: List[str] = []
    seen: Set[str] = set()

    def _add(cand: str) -> None:
        c = re.sub(r"\s+", " ", cand.lstrip("# ").strip())
        if 3 <= len(c) <= 140 and c not in seen:
            seen.add(c)
            headings.append(c)

    if extra_font_headings:
        for h in extra_font_headings:
            if isinstance(h, str) and not _PAGE_NUMBER_ONLY_RE.match(h.strip()):
                _add(h)

    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if any(pat.match(s) for pat in _HEADING_PATTERNS):
            _add(s)
    return headings


def table_to_markdown(rows: Sequence[Sequence[Optional[str]]]) -> Tuple[List[str], List[List[str]], str]:
    """Convert raw 2D extracted cells into sanitized headers, rows, and Markdown."""
    if not rows:
        return [], [], ""
    cleaned_rows: List[List[str]] = []
    max_cols = 0
    for row in rows:
        c_row = [re.sub(r"\s+", " ", str(cell or "")).strip().replace("|", "\\|") for cell in row]
        if any(c_row):
            cleaned_rows.append(c_row)
            max_cols = max(max_cols, len(c_row))
    if not cleaned_rows or max_cols == 0:
        return [], [], ""

    padded = [r + [""] * (max_cols - len(r)) for r in cleaned_rows]
    headers = padded[0]
    body = padded[1:] if len(padded) > 1 else []

    md_lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for r in body:
        md_lines.append("| " + " | ".join(r) + " |")
    return headers, body, "\n".join(md_lines)
