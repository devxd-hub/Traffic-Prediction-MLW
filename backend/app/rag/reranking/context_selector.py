"""Context Selection & Redundancy Pruning for LLM Input (B18)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any, Dict, List, Optional, Sequence, Set

from backend.app.rag.retrieval.retriever import RetrievedChunk

_WORD_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)


@dataclass(frozen=True)
class ContextSelectionConfig:
    """Budget and diversity constraints governing B18 LLM context construction."""

    max_chunks: int = 5
    max_context_chars: int = 4800
    max_chunks_per_doc: int = 3
    near_duplicate_jaccard_threshold: float = 0.72
    min_relevance_score: float = 0.0
    relative_score_cutoff: float = 0.55  # Prunes steep score-drop unrelated tail chunks relative to rank-1

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SelectedContextBundle:
    """Deduplicated, budget-compliant LLM context with full chunk & provenance tracking."""

    selected_chunks: List[RetrievedChunk]
    formatted_context: str
    total_chars: int
    duplicates_removed: int
    unrelated_tail_pruned: int
    budget_truncated_count: int
    unique_documents: List[str]
    config: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_selected": len(self.selected_chunks),
            "total_chars": self.total_chars,
            "duplicates_removed": self.duplicates_removed,
            "unrelated_tail_pruned": self.unrelated_tail_pruned,
            "budget_truncated_count": self.budget_truncated_count,
            "unique_documents": list(self.unique_documents),
            "config": dict(self.config),
            "selected_chunks": [c.to_dict() for c in self.selected_chunks],
            "formatted_context": self.formatted_context,
        }


def _token_set(text: str) -> Set[str]:
    return set(_WORD_RE.findall(text.lower()))


def _jaccard_similarity(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def select_context_chunks(
    candidates: Sequence[RetrievedChunk],
    config: ContextSelectionConfig = ContextSelectionConfig(),
) -> SelectedContextBundle:
    """Select concise, non-redundant, high-relevance context preserving source & page/section metadata."""
    if not candidates:
        return SelectedContextBundle(
            selected_chunks=[],
            formatted_context="",
            total_chars=0,
            duplicates_removed=0,
            unrelated_tail_pruned=0,
            budget_truncated_count=0,
            unique_documents=[],
            config=config.to_dict(),
        )

    top_score = max(float(c.score) for c in candidates)
    seen_chunk_ids: Set[str] = set()
    seen_sha: Set[str] = set()
    accepted_token_sets: List[Set[str]] = []
    per_doc_counts: Dict[str, int] = {}

    selected: List[RetrievedChunk] = []
    formatted_blocks: List[str] = []
    cur_chars = 0
    dups_removed = 0
    tail_pruned = 0
    budget_pruned = 0

    for ch in candidates:
        text_clean = ch.text.strip()
        if not text_clean:
            dups_removed += 1
            continue

        sha = str(ch.metadata.get("content_sha256") or "")
        if ch.chunk_id in seen_chunk_ids or (sha and sha in seen_sha):
            dups_removed += 1
            continue

        # Enforce absolute floor & relative score floor cleanly (never discard rank-1 itself)
        if len(selected) >= 1:
            if float(ch.score) < config.min_relevance_score:
                tail_pruned += 1
                continue
            if top_score > 0 and float(ch.score) < top_score * config.relative_score_cutoff:
                tail_pruned += 1
                continue

        # Check overlapping / near-duplicate text against already selected passages
        toks = _token_set(text_clean)
        if any(_jaccard_similarity(toks, prev) >= config.near_duplicate_jaccard_threshold for prev in accepted_token_sets):
            dups_removed += 1
            continue

        # Diversity guard: avoid letting a single large PDF monopolize all context slots
        if per_doc_counts.get(ch.doc_id, 0) >= config.max_chunks_per_doc:
            tail_pruned += 1
            continue

        if len(selected) >= config.max_chunks:
            budget_pruned += 1
            continue

        idx_num = len(selected) + 1
        sec_str = f", Section: {ch.section}" if ch.section else ""
        header = f"[{idx_num}] {ch.title} ({ch.source}, p. {ch.page}{sec_str})"
        block = f"{header}\n{text_clean}"

        sep_len = 2 if formatted_blocks else 0
        if cur_chars + sep_len + len(block) > config.max_context_chars:
            # If zero chunks selected yet, trim neatly at sentence/space boundary to fit budget
            if not selected:
                allowed = max(120, config.max_context_chars - len(header) - 4)
                trimmed = text_clean[:allowed].rsplit(" ", 1)[0].strip()
                block = f"{header}\n{trimmed}..."
            else:
                budget_pruned += 1
                continue

        seen_chunk_ids.add(ch.chunk_id)
        if sha:
            seen_sha.add(sha)
        accepted_token_sets.append(toks)
        per_doc_counts[ch.doc_id] = per_doc_counts.get(ch.doc_id, 0) + 1
        selected.append(ch)
        formatted_blocks.append(block)
        cur_chars += sep_len + len(block)

    formatted_ctx = "\n\n".join(formatted_blocks)
    return SelectedContextBundle(
        selected_chunks=selected,
        formatted_context=formatted_ctx,
        total_chars=len(formatted_ctx),
        duplicates_removed=dups_removed,
        unrelated_tail_pruned=tail_pruned,
        budget_truncated_count=budget_pruned,
        unique_documents=sorted({c.doc_id for c in selected}),
        config=config.to_dict(),
    )
