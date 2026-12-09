"""Structure-aware, reproducible knowledge chunking preserving page and section metadata (B8)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import uuid

from backend.app.rag.ingestion.sources import (
    DEFAULT_KNOWLEDGE_DIR,
    DEFAULT_METADATA_DIR,
    DEFAULT_PROCESSED_DIR,
    PROJECT_ROOT,
)

DEFAULT_CHUNKS_DIR = DEFAULT_KNOWLEDGE_DIR / "chunks"

_LEGAL_OR_SECTION_BREAK = re.compile(
    r"^(?:#{1,6}\s+|CHAPTER\s+[IVXLC0-9]+|PART\s+[IVXLC0-9]+|Section\s+\d+|Rule\s+\d+|\d+\.\d+\s+[A-Z])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ChunkingConfig:
    """Reproducible chunking parameters tuned for BAAI/bge-small-en-v1.5 (512 tokens ~ 1200-1800 chars)."""

    chunk_size_chars: int = 1200
    chunk_overlap_chars: int = 200
    min_chunk_chars: int = 50
    include_tables: bool = True
    version: str = "B8.1.0"

    def __post_init__(self) -> None:
        if self.chunk_size_chars < 200:
            raise ValueError("chunk_size_chars must be >= 200.")
        if not (0 <= self.chunk_overlap_chars < self.chunk_size_chars):
            raise ValueError("chunk_overlap_chars must satisfy 0 <= overlap < chunk_size_chars.")
        if self.min_chunk_chars < 1:
            raise ValueError("min_chunk_chars must be >= 1.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TextChunk:
    """Self-contained chunk unit preserving document identity, page, section, and B7 metadata."""

    chunk_id: str          # Deterministic UUIDv5 string compatible with Qdrant point IDs
    chunk_key: str         # Human-readable key: <doc_id>::p<page>::c<idx>
    doc_id: str
    page: int
    total_pages: int
    section: Optional[str]
    text: str
    char_count: int
    content_sha256: str
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _split_long_paragraph(paragraph: str, max_chars: int, overlap_chars: int) -> List[str]:
    """Split oversized single blocks along sentence or word boundaries safely."""
    p = paragraph.strip()
    if len(p) <= max_chars:
        return [p] if p else []

    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", p)
    parts: List[str] = []
    cur = ""
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) > max_chars:
            if cur:
                parts.append(cur.strip())
                cur = ""
            # Hard sliding fallback only for giant unbroken token blobs
            step = max(1, max_chars - overlap_chars)
            for start in range(0, len(sent), step):
                frag = sent[start : start + max_chars].strip()
                if frag:
                    parts.append(frag)
        elif not cur:
            cur = sent
        elif len(cur) + 1 + len(sent) <= max_chars:
            cur = f"{cur} {sent}"
        else:
            parts.append(cur.strip())
            tail = cur[-overlap_chars:].strip() if overlap_chars > 0 else ""
            if tail and " " in tail:
                tail = tail[tail.find(" ") + 1 :]
            cur = f"{tail} {sent}".strip() if (tail and len(tail) + 1 + len(sent) <= max_chars) else sent
    if cur:
        parts.append(cur.strip())
    return parts


def _split_page_text_into_segments(text: str, cfg: ChunkingConfig) -> List[str]:
    """Pack paragraphs while respecting section/heading boundaries and overlap."""
    raw_paras = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    expanded: List[str] = []
    for p in raw_paras:
        expanded.extend(_split_long_paragraph(p, cfg.chunk_size_chars, cfg.chunk_overlap_chars))

    segments: List[str] = []
    buf: List[str] = []
    buf_len = 0

    def _flush() -> None:
        nonlocal buf, buf_len
        if buf:
            joined = "\n\n".join(buf).strip()
            if joined:
                segments.append(joined)
            buf = []
            buf_len = 0

    for unit in expanded:
        # Flush cleanly before starting a major structural heading if current buffer has content
        if _LEGAL_OR_SECTION_BREAK.match(unit) and buf and buf_len >= cfg.min_chunk_chars * 2:
            _flush()

        add_len = len(unit) + (2 if buf else 0)
        if buf and buf_len + add_len > cfg.chunk_size_chars:
            prev_text = "\n\n".join(buf)
            _flush()
            if cfg.chunk_overlap_chars > 0:
                tail = prev_text[-cfg.chunk_overlap_chars :].strip()
                if tail and "\n" in tail:
                    tail = tail[tail.find("\n") + 1 :].strip()
                elif tail and " " in tail:
                    tail = tail[tail.find(" ") + 1 :].strip()
                if tail and len(tail) + 2 + len(unit) <= cfg.chunk_size_chars:
                    buf = [tail, unit]
                    buf_len = len(tail) + 2 + len(unit)
                    continue
        buf.append(unit)
        buf_len += add_len

    _flush()
    return segments


def chunk_extracted_document(
    doc_payload: Mapping[str, Any],
    cfg: ChunkingConfig = ChunkingConfig(),
    *,
    seen_hashes: Optional[set[str]] = None,
) -> List[TextChunk]:
    """Chunk a validated B1-B7 processed JSON document into metadata-rich chunks."""
    if not doc_payload.get("extraction_success", False):
        return []

    doc_meta = dict(doc_payload["metadata"])
    doc_id = str(doc_meta["doc_id"])
    total_pages = int(doc_meta["total_pages"])
    pages = doc_payload.get("pages", [])
    global_hashes = seen_hashes if seen_hashes is not None else set()
    chunks_out: List[TextChunk] = []

    for pg in pages:
        p_num = int(pg["page_number"])
        cleaned = str(pg.get("cleaned_text") or "").strip()
        pg_tables = pg.get("tables", []) if cfg.include_tables else []
        if pg_tables and not any(t.get("markdown", "").strip() in cleaned for t in pg_tables):
            tbl_md = "\n\n".join(t["markdown"] for t in pg_tables if t.get("markdown"))
            if tbl_md:
                cleaned = f"{cleaned}\n\n{tbl_md}".strip() if cleaned else tbl_md

        if len(cleaned) < cfg.min_chunk_chars:
            continue

        pg_meta = dict(pg.get("metadata") or doc_meta)
        active_sec = pg_meta.get("section") or pg.get("active_section") or doc_meta.get("title")
        segments = _split_page_text_into_segments(cleaned, cfg)

        c_idx = 0
        for seg in segments:
            seg_clean = seg.strip()
            if len(seg_clean) < cfg.min_chunk_chars:
                continue
            # Detect local heading in segment to tighten section metadata
            first_line = seg_clean.splitlines()[0].strip()
            is_heading_line = (
                bool(_LEGAL_OR_SECTION_BREAK.match(first_line))
                and len(first_line) <= 100
                and not first_line.endswith(".")
            )
            seg_section = (
                first_line.lstrip("# ").strip()
                if is_heading_line
                else active_sec
            )
            content_hash = hashlib.sha256(seg_clean.encode("utf-8")).hexdigest()
            dedup_key = f"{doc_id}:{content_hash}"
            if dedup_key in global_hashes:
                continue
            global_hashes.add(dedup_key)

            chunk_key = f"{doc_id}::p{p_num}::c{c_idx}"
            chunk_uuid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk_key}:{content_hash}"))
            meta_payload = {
                "doc_id": doc_id,
                "source": pg_meta.get("source"),
                "title": pg_meta.get("title"),
                "page": p_num,
                "total_pages": total_pages,
                "section": seg_section,
                "publication_date": pg_meta.get("publication_date"),
                "category": pg_meta.get("category"),
                "source_authority": pg_meta.get("source_authority"),
                "document_identifier": pg_meta.get("document_identifier"),
                "source_url": pg_meta.get("source_url"),
                "file_path": pg_meta.get("file_path"),
                "file_format": pg_meta.get("file_format"),
                "ocr_status": pg_meta.get("ocr_status"),
            }
            chunks_out.append(
                TextChunk(
                    chunk_id=chunk_uuid,
                    chunk_key=chunk_key,
                    doc_id=doc_id,
                    page=p_num,
                    total_pages=total_pages,
                    section=seg_section,
                    text=seg_clean,
                    char_count=len(seg_clean),
                    content_sha256=content_hash,
                    metadata=meta_payload,
                )
            )
            c_idx += 1

    return chunks_out


def chunk_all_processed_documents(
    *,
    metadata_dir: Path = DEFAULT_METADATA_DIR,
    chunks_dir: Path = DEFAULT_CHUNKS_DIR,
    config: ChunkingConfig = ChunkingConfig(),
    save: bool = True,
) -> Dict[str, Any]:
    """Chunk every valid processed B1-B7 document (skipping any failed/empty docs)."""
    docs_index_path = Path(metadata_dir) / "documents_metadata.json"
    if not docs_index_path.exists():
        raise FileNotFoundError(
            f"Missing B1-B7 metadata index at '{docs_index_path}'. Run `python -B -m training.rag_ingest` first."
        )

    docs_index = json.loads(docs_index_path.read_text(encoding="utf-8"))
    all_chunks: List[TextChunk] = []
    seen_hashes: set[str] = set()
    docs_chunked = 0
    skipped_docs: List[str] = []
    chunks_per_category: Dict[str, int] = {}

    for item in docs_index.get("documents", []):
        p_json = Path(item["processed_json_path"])
        if not p_json.exists():
            skipped_docs.append(item["doc_id"])
            continue
        doc_payload = json.loads(p_json.read_text(encoding="utf-8"))
        doc_chunks = chunk_extracted_document(doc_payload, config, seen_hashes=seen_hashes)
        if not doc_chunks:
            skipped_docs.append(item["doc_id"])
            continue
        docs_chunked += 1
        cat = str(item.get("category", "unknown"))
        chunks_per_category[cat] = chunks_per_category.get(cat, 0) + len(doc_chunks)
        all_chunks.extend(doc_chunks)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": config.to_dict(),
        "documents_chunked": docs_chunked,
        "skipped_empty_or_missing_docs": skipped_docs,
        "total_chunks": len(all_chunks),
        "avg_chunk_chars": round(
            sum(c.char_count for c in all_chunks) / max(1, len(all_chunks)), 2
        ),
        "chunks_per_category": chunks_per_category,
    }

    if save:
        chunks_dir_p = Path(chunks_dir)
        chunks_dir_p.mkdir(parents=True, exist_ok=True)
        (chunks_dir_p / "chunking_config.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        (chunks_dir_p / "chunks.json").write_text(
            json.dumps([c.to_dict() for c in all_chunks], indent=2), encoding="utf-8"
        )

    return {"summary": summary, "chunks": all_chunks}


def load_chunks(chunks_dir: Path = DEFAULT_CHUNKS_DIR) -> List[TextChunk]:
    """Load persisted TextChunks cleanly from disk."""
    p = Path(chunks_dir) / "chunks.json"
    if not p.exists():
        raise FileNotFoundError(f"Chunks file not found at '{p}'.")
    raw = json.loads(p.read_text(encoding="utf-8"))
    return [TextChunk(**item) for item in raw]
