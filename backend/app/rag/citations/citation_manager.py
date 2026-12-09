"""Traceable Citation Generation (B19) & Strict Two-Tier Validation (B20)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from backend.app.rag.ingestion.sources import DEFAULT_METADATA_DIR
from backend.app.rag.retrieval.retriever import RetrievedChunk

_WORD_RE = re.compile(r"[a-z0-9]{3,}", re.IGNORECASE)
_STOPWORDS: Set[str] = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "been", "into", "under", "shall", "not", "may", "such",
    "any", "all", "about", "which", "when", "where", "what", "how", "why",
}
_INLINE_MARKER_RE = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True)
class Citation:
    """Standardized source citation built strictly from retrieved chunk metadata."""

    citation_number: int
    citation_id: str
    marker: str
    doc_id: str
    chunk_id: str
    chunk_key: str
    title: str
    source: str
    page: Optional[int]
    section: Optional[str]
    document_identifier: Optional[str]
    source_url: Optional[str]
    category: Optional[str]
    quoted_excerpt: str
    formatted_reference: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CitationValidationIssue:
    """Single metadata or semantic-support finding recorded by CitationValidator."""

    citation_id: str
    layer: str          # metadata_validation | semantic_support_validation
    check_name: str
    severity: str       # ERROR | WARNING
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CitationValidationResult:
    """Structured two-tier citation audit distinguishing metadata from support heuristics."""

    total_citations: int
    metadata_valid_count: int
    metadata_all_valid: bool
    semantic_support_summary: Dict[str, int]
    per_citation: List[Dict[str, Any]]
    dangling_markers_in_text: List[str]
    issues: List[CitationValidationIssue] = field(default_factory=list)
    disclaimer: str = (
        "Metadata validation verifies provenance traceability against actually retrieved chunks. "
        "Semantic support validation measures embedding/lexical overlap heuristics only and "
        "does NOT guarantee factual or legal correctness."
    )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_citations": self.total_citations,
            "metadata_valid_count": self.metadata_valid_count,
            "metadata_all_valid": self.metadata_all_valid,
            "semantic_support_summary": dict(self.semantic_support_summary),
            "dangling_markers_in_text": list(self.dangling_markers_in_text),
            "per_citation": list(self.per_citation),
            "issues": [i.to_dict() for i in self.issues],
            "disclaimer": self.disclaimer,
        }


def _clean_opt_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    if not s or s.lower() in {"none", "null", "nan"}:
        return None
    return s


def _make_excerpt(text: str, max_chars: int = 180) -> str:
    collapsed = re.sub(r"\s+", " ", text).strip()
    if len(collapsed) <= max_chars:
        return collapsed
    cut = collapsed[:max_chars].rsplit(" ", 1)[0]
    return f"{cut}..."


def _format_reference_line(
    num: int,
    title: str,
    source: str,
    page: Optional[int],
    section: Optional[str],
    doc_ident: Optional[str],
    url: Optional[str],
) -> str:
    parts = [f"[{num}] {title}", source]
    if page is not None:
        parts.append(f"p. {page}")
    if section:
        parts.append(f"Section: {section}")
    ref = " — ".join([parts[0], ", ".join(parts[1:])])
    extras: List[str] = []
    if doc_ident:
        extras.append(f"ID: {doc_ident}")
    if url:
        extras.append(f"URL: {url}")
    if extras:
        ref = f"{ref} ({'; '.join(extras)})"
    return ref


def generate_citations(
    chunks: Sequence[Union[RetrievedChunk, Mapping[str, Any]]],
) -> List[Citation]:
    """Generate B19 citations strictly from actual retrieved chunk metadata without inventing fields."""
    citations: List[Citation] = []
    for idx, item in enumerate(chunks, start=1):
        if isinstance(item, RetrievedChunk):
            meta = dict(item.metadata)
            doc_id = item.doc_id
            chunk_id = item.chunk_id
            chunk_key = item.chunk_key
            title = _clean_opt_str(item.title) or _clean_opt_str(meta.get("title")) or doc_id
            source = _clean_opt_str(item.source) or _clean_opt_str(meta.get("source")) or "UNKNOWN_SOURCE"
            page = int(item.page) if item.page is not None else None
            section = _clean_opt_str(item.section) or _clean_opt_str(meta.get("section"))
            doc_ident = _clean_opt_str(item.document_identifier) or _clean_opt_str(meta.get("document_identifier"))
            url = _clean_opt_str(meta.get("source_url"))
            category = _clean_opt_str(item.category) or _clean_opt_str(meta.get("category"))
            text = item.text
        else:
            meta = dict(item.get("metadata") or item)
            doc_id = str(item.get("doc_id") or meta.get("doc_id") or "")
            chunk_id = str(item.get("chunk_id") or meta.get("chunk_id") or "")
            chunk_key = str(item.get("chunk_key") or meta.get("chunk_key") or "")
            title = _clean_opt_str(item.get("title") or meta.get("title")) or doc_id
            source = _clean_opt_str(item.get("source") or meta.get("source")) or "UNKNOWN_SOURCE"
            raw_pg = item.get("page") if item.get("page") is not None else meta.get("page")
            page = int(raw_pg) if raw_pg is not None else None
            section = _clean_opt_str(item.get("section") or meta.get("section"))
            doc_ident = _clean_opt_str(item.get("document_identifier") or meta.get("document_identifier"))
            url = _clean_opt_str(item.get("source_url") or meta.get("source_url"))
            category = _clean_opt_str(item.get("category") or meta.get("category"))
            text = str(item.get("text") or "")

        formatted = _format_reference_line(idx, title, source, page, section, doc_ident, url)
        citations.append(
            Citation(
                citation_number=idx,
                citation_id=f"CIT-{idx}",
                marker=f"[{idx}]",
                doc_id=doc_id,
                chunk_id=chunk_id,
                chunk_key=chunk_key,
                title=title,
                source=source,
                page=page,
                section=section,
                document_identifier=doc_ident,
                source_url=url,
                category=category,
                quoted_excerpt=_make_excerpt(text),
                formatted_reference=formatted,
            )
        )
    return citations


def format_citations_block(citations: Sequence[Citation]) -> str:
    """Render clean Markdown/plain-text Sources block for RAG answers."""
    if not citations:
        return "Sources: None retrieved."
    return "Sources:\n" + "\n".join(c.formatted_reference for c in citations)


def _content_tokens(text: str) -> Set[str]:
    return {t.lower() for t in _WORD_RE.findall(text) if t.lower() not in _STOPWORDS}


def _load_known_doc_index(metadata_dir: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    if metadata_dir is None:
        return {}
    p = Path(metadata_dir) / "documents_metadata.json"
    if not p.exists():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return {str(d["doc_id"]): dict(d) for d in data.get("documents", [])}
    except Exception:
        return {}


def validate_citations(
    citations: Sequence[Citation],
    retrieved_chunks: Sequence[RetrievedChunk],
    *,
    claims_by_citation_number: Optional[Mapping[int, str]] = None,
    answer_text: Optional[str] = None,
    metadata_dir: Optional[Path] = DEFAULT_METADATA_DIR,
    embedding_service: Optional[Any] = None,
    min_semantic_similarity: float = 0.45,
    min_lexical_overlap: float = 0.15,
) -> CitationValidationResult:
    """Perform B20 Citation Validation clearly separating metadata checks from semantic support checks."""
    chunks_by_id: Dict[str, RetrievedChunk] = {c.chunk_id: c for c in retrieved_chunks}
    known_docs = _load_known_doc_index(metadata_dir)

    issues: List[CitationValidationIssue] = []
    per_citation_rows: List[Dict[str, Any]] = []
    support_counts = {"SUPPORTED": 0, "WEAK_OVERLAP": 0, "UNSUPPORTED": 0, "NOT_CHECKED": 0}
    metadata_valid_count = 0

    for cit in citations:
        cit_errors: List[str] = []

        # ------------------------------------------------------------------
        # TIER 1: STRICT METADATA & PROVENANCE TRACEABILITY VALIDATION
        # ------------------------------------------------------------------
        backing = chunks_by_id.get(cit.chunk_id)
        if backing is None:
            msg = f"chunk_id '{cit.chunk_id}' was not present in retrieved chunks."
            cit_errors.append(msg)
            issues.append(CitationValidationIssue(cit.citation_id, "metadata_validation", "chunk_retrieved", "ERROR", msg))

        doc_exists = (cit.doc_id in known_docs) if known_docs else (backing is not None and backing.doc_id == cit.doc_id)
        if known_docs and cit.doc_id not in known_docs:
            msg = f"doc_id '{cit.doc_id}' not found in documents_metadata.json index."
            cit_errors.append(msg)
            issues.append(CitationValidationIssue(cit.citation_id, "metadata_validation", "source_exists", "ERROR", msg))

        if not cit.title.strip() or not cit.source.strip() or cit.source == "UNKNOWN_SOURCE":
            msg = "Missing document title or publisher/source metadata."
            cit_errors.append(msg)
            issues.append(CitationValidationIssue(cit.citation_id, "metadata_validation", "required_fields", "ERROR", msg))

        if cit.marker != f"[{cit.citation_number}]":
            msg = f"Inconsistent citation marker '{cit.marker}' vs citation_number={cit.citation_number}."
            cit_errors.append(msg)
            issues.append(CitationValidationIssue(cit.citation_id, "metadata_validation", "format_consistency", "ERROR", msg))

        if backing is not None:
            if backing.doc_id != cit.doc_id:
                msg = f"doc_id mismatch: citation has '{cit.doc_id}', chunk has '{backing.doc_id}'."
                cit_errors.append(msg)
                issues.append(CitationValidationIssue(cit.citation_id, "metadata_validation", "doc_match", "ERROR", msg))
            if cit.page is None or cit.page < 1 or cit.page > int(backing.metadata.get("total_pages", cit.page)) or int(backing.page) != int(cit.page):
                msg = f"page mismatch or out of bounds: citation page={cit.page}, retrieved chunk page={backing.page}."
                cit_errors.append(msg)
                issues.append(CitationValidationIssue(cit.citation_id, "metadata_validation", "page_match", "ERROR", msg))
            if cit.title != backing.title:
                msg = f"title mismatch: citation='{cit.title}' vs chunk='{backing.title}'."
                cit_errors.append(msg)
                issues.append(CitationValidationIssue(cit.citation_id, "metadata_validation", "title_match", "ERROR", msg))
            if cit.source != backing.source:
                msg = f"source mismatch: citation='{cit.source}' vs chunk='{backing.source}'."
                cit_errors.append(msg)
                issues.append(CitationValidationIssue(cit.citation_id, "metadata_validation", "source_match", "ERROR", msg))

        if cit.doc_id in known_docs and cit.page is not None:
            doc_total = int(known_docs[cit.doc_id].get("total_pages", 1))
            if cit.page < 1 or cit.page > doc_total:
                msg = f"page={cit.page} exceeds document total_pages={doc_total}."
                cit_errors.append(msg)
                issues.append(CitationValidationIssue(cit.citation_id, "metadata_validation", "total_pages_bounds", "ERROR", msg))

        meta_ok = len(cit_errors) == 0
        if meta_ok:
            metadata_valid_count += 1

        # ------------------------------------------------------------------
        # TIER 2: SEMANTIC & LEXICAL SUPPORT HEURISTIC (NOT FACTUAL GUARANTEE)
        # ------------------------------------------------------------------
        claim_txt = (claims_by_citation_number or {}).get(cit.citation_number)
        if not claim_txt and answer_text:
            # Extract sentence(s) containing marker [N] if claim mapping omitted
            sents = re.split(r"(?<=[.!?])\s+", answer_text)
            matched_sents = [s for s in sents if cit.marker in s]
            claim_txt = " ".join(matched_sents).strip() if matched_sents else None

        sem_sim: Optional[float] = None
        lex_ovl: Optional[float] = None
        if claim_txt and backing is not None:
            c_toks = _content_tokens(re.sub(r"\[\d+\]", "", claim_txt))
            p_toks = _content_tokens(backing.text)
            lex_ovl = round(len(c_toks & p_toks) / max(1, len(c_toks)), 4) if c_toks else 0.0

            if embedding_service is not None:
                try:
                    vecs = embedding_service.embed_texts([claim_txt, backing.text], batch_size=2)
                    sem_sim = round(float(np.dot(vecs[0], vecs[1])), 4)
                except Exception:
                    sem_sim = None

            if (sem_sim is not None and sem_sim >= min_semantic_similarity and lex_ovl >= min_lexical_overlap) or (
                sem_sim is None and lex_ovl >= max(0.25, min_lexical_overlap)
            ):
                supp_status = "SUPPORTED"
            elif (
                sem_sim is not None
                and ((lex_ovl > 0.0 and sem_sim >= min_semantic_similarity * 0.8) or sem_sim >= max(min_semantic_similarity, 0.55))
            ) or lex_ovl >= min_lexical_overlap:
                supp_status = "WEAK_OVERLAP"
                issues.append(CitationValidationIssue(
                    cit.citation_id,
                    "semantic_support_validation",
                    "weak_claim_evidence_overlap",
                    "WARNING",
                    f"Weak evidence overlap for {cit.marker}: sem_sim={sem_sim}, lex_overlap={lex_ovl}.",
                ))
            else:
                supp_status = "UNSUPPORTED"
                issues.append(CitationValidationIssue(
                    cit.citation_id,
                    "semantic_support_validation",
                    "unsupported_claim_text",
                    "WARNING",
                    f"Claim text poorly grounded in cited chunk {cit.chunk_key}: sem_sim={sem_sim}, lex_overlap={lex_ovl}.",
                ))
        else:
            supp_status = "NOT_CHECKED"

        support_counts[supp_status] += 1
        per_citation_rows.append({
            "citation_id": cit.citation_id,
            "marker": cit.marker,
            "doc_id": cit.doc_id,
            "page": cit.page,
            "metadata_valid": meta_ok,
            "metadata_errors": cit_errors,
            "semantic_support_status": supp_status,
            "semantic_similarity": sem_sim,
            "lexical_overlap_ratio": lex_ovl,
        })

    # Detect dangling inline markers [N] in answer_text lacking a citation object
    dangling: List[str] = []
    if answer_text:
        valid_nums = {c.citation_number for c in citations}
        for num_str in _INLINE_MARKER_RE.findall(answer_text):
            if int(num_str) not in valid_nums:
                marker = f"[{num_str}]"
                if marker not in dangling:
                    dangling.append(marker)
                    issues.append(CitationValidationIssue(
                        citation_id="UNMAPPED",
                        layer="metadata_validation",
                        check_name="dangling_marker",
                        severity="ERROR",
                        message=f"Answer text references inline citation marker '{marker}' with no backing Citation entry.",
                    ))

    metadata_all_valid = (metadata_valid_count == len(citations)) and (len(dangling) == 0)
    return CitationValidationResult(
        total_citations=len(citations),
        metadata_valid_count=metadata_valid_count,
        metadata_all_valid=metadata_all_valid,
        semantic_support_summary=support_counts,
        per_citation=per_citation_rows,
        dangling_markers_in_text=dangling,
        issues=issues,
    )
