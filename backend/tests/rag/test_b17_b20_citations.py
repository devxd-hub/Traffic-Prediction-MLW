"""Tests for ROADGUARD Group B B17-B20 Reranking, Context Selection, Citation Generation & Validation."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.rag.citations import (  # noqa: E402
    Citation,
    format_citations_block,
    generate_citations,
    validate_citations,
)
from backend.app.rag.reranking import (  # noqa: E402
    ContextSelectionConfig,
    CrossEncoderReranker,
    DEFAULT_RERANKER_BENCHMARK_JSON,
    DEFAULT_RERANKER_ENABLED,
    RerankerConfig,
    retrieve_with_optional_rerank,
    select_context_chunks,
)
from backend.app.rag.retrieval import KnowledgeRetriever, RetrievedChunk  # noqa: E402


def _make_chunk(
    cid: str,
    doc_id: str,
    page: int,
    text: str,
    score: float = 0.85,
    section: str = "Section 112",
    title: str = "Motor Vehicles Act",
    source: str = "India Code",
    doc_ident: str = "Act 59 of 1988",
    url: str | None = "https://www.indiacode.nic.in",
    sha: str = "sha_x",
    total_pages: int = 111,
) -> RetrievedChunk:
    return RetrievedChunk(
        rank=1,
        chunk_id=cid,
        chunk_key=f"{doc_id}::p{page}::c0",
        doc_id=doc_id,
        score=score,
        dense_score=score,
        lexical_score=None,
        retrieval_mode="hybrid_rrf",
        page=page,
        section=section,
        title=title,
        category="laws_and_regulations",
        source=source,
        document_identifier=doc_ident,
        text=text,
        metadata={
            "doc_id": doc_id,
            "page": page,
            "total_pages": total_pages,
            "section": section,
            "title": title,
            "source": source,
            "document_identifier": doc_ident,
            "source_url": url,
            "content_sha256": sha,
            "category": "laws_and_regulations",
        },
    )


def test_reranker_preserving_metadata_and_default_decision() -> None:
    assert DEFAULT_RERANKER_ENABLED is False
    c1 = _make_chunk("id1", "doc_weather", 1, "Rainfall forecast patterns across mountain passes.", score=0.90, sha="s1")
    c2 = _make_chunk(
        "id2",
        "laws_and_regulations_motor_vehicles_act_1988_1515b622",
        89,
        "Section 185 prescribes imprisonment and fine for driving under alcohol over 30 mg per 100 ml of blood.",
        score=0.80,
        section="Section 185",
        sha="s2",
    )
    reranker = CrossEncoderReranker(RerankerConfig(enabled=True, candidate_k=2, final_k=2))
    out = reranker.rerank("Section 185 blood alcohol limit driving", [c1, c2], final_k=2)
    assert len(out) == 2
    assert out[0].chunk_id == "id2"
    assert out[0].page == 89
    assert out[0].metadata["pre_rerank_score"] == 0.80
    assert "+rerank" in out[0].retrieval_mode


def test_context_selector_deduplication_tail_pruning_and_limits() -> None:
    base_txt = "Section 112 empowers authorities to notify maximum speed limits on national highways and expressways."
    c_main = _make_chunk("c1", "doc_mv", 60, base_txt, score=0.95, sha="sha1")
    c_exact_dup = _make_chunk("c1", "doc_mv", 60, base_txt, score=0.92, sha="sha1")
    # Overlapping boundary duplicate (>0.72 Jaccard)
    c_near_dup = _make_chunk("c2", "doc_mv", 61, base_txt + " Vehicles shall obey notified signs.", score=0.90, sha="sha2")
    # Valid distinct chunk on second page
    c_page2 = _make_chunk("c3", "doc_mv", 89, "Section 185 forbids driving with alcohol exceeding 30 mg per 100 ml.", score=0.88, sha="sha3")
    # Low-relevance unrelated tail
    c_tail = _make_chunk("c4", "doc_other", 5, "Unrelated administrative procurement form appendix.", score=0.20, sha="sha4")

    bundle = select_context_chunks(
        [c_main, c_exact_dup, c_near_dup, c_page2, c_tail],
        ContextSelectionConfig(max_chunks=3, max_context_chars=2500, relative_score_cutoff=0.55),
    )
    assert len(bundle.selected_chunks) == 2
    assert bundle.duplicates_removed == 2
    assert bundle.unrelated_tail_pruned == 1
    assert "p. 60" in bundle.formatted_context and "p. 89" in bundle.formatted_context

    # Strict character budget enforcement cleanly truncates or caps chunks
    tight = select_context_chunks([c_main, c_page2], ContextSelectionConfig(max_chunks=2, max_context_chars=180))
    assert len(tight.selected_chunks) == 1
    assert tight.total_chars <= 185


def test_citation_generation_missing_metadata_and_validation_tiers() -> None:
    # Chunk intentionally lacking URL & section must NOT invent them
    c_no_url = _make_chunk(
        "c_a", "doc_alpha", 4,
        "Highway safety audits evaluate geometry, signage, and roadside hazards across corridor stages.",
        section="", url=None, sha="sa", total_pages=20,
    )
    c_multi = _make_chunk(
        "c_b", "doc_alpha", 12,
        "Blackspot remediation reduces crash severity by installing rumble strips and chevron signs.",
        section="Blackspots", url="https://nhai.gov.in/manual.pdf", sha="sb", total_pages=20,
    )
    cits = generate_citations([c_no_url, c_multi])
    assert len(cits) == 2
    assert cits[0].source_url is None
    assert cits[0].section is None
    assert "URL:" not in cits[0].formatted_reference
    assert "p. 4" in cits[0].formatted_reference and "p. 12" in cits[1].formatted_reference
    assert "Sources:" in format_citations_block(cits)

    # Supported claim vs Unsupported claim validation (distinguishing metadata from support)
    res = validate_citations(
        cits,
        [c_no_url, c_multi],
        claims_by_citation_number={
            1: "Highway safety audits assess corridor geometry, signage, and roadside hazards.",
            2: "Quantum computing qubits operate at cryogenic millikelvin temperatures.",
        },
        answer_text="Audit checks signage [1]. Qubits are cryogenic [2].",
        metadata_dir=None,  # isolated unit check using backing chunks directly
    )
    assert res.metadata_all_valid is True
    assert res.semantic_support_summary["SUPPORTED"] == 1
    assert res.semantic_support_summary["UNSUPPORTED"] == 1
    assert "does NOT guarantee factual" in res.disclaimer

    # Fabricated citation errors caught strictly at metadata layer
    bad_cit = Citation(
        citation_number=1,
        citation_id="CIT-1",
        marker="[1]",
        doc_id="wrong_doc",
        chunk_id="nonexistent_chunk",
        chunk_key="x",
        title="Wrong Title",
        source="UNKNOWN_SOURCE",
        page=999,
        section=None,
        document_identifier=None,
        source_url=None,
        category=None,
        quoted_excerpt="fake",
        formatted_reference="fake",
    )
    bad_res = validate_citations(
        [bad_cit],
        [c_no_url],
        answer_text="Claim [1] and dangling [9].",
        metadata_dir=None,
    )
    assert bad_res.metadata_all_valid is False
    assert "[9]" in bad_res.dangling_markers_in_text
    issue_checks = {i.check_name for i in bad_res.issues}
    assert {"chunk_retrieved", "required_fields", "dangling_marker"}.issubset(issue_checks)


def test_real_end_to_end_retrieval_selection_citation_and_benchmark_report() -> None:
    assert DEFAULT_RERANKER_BENCHMARK_JSON.exists()
    bench = json.loads(DEFAULT_RERANKER_BENCHMARK_JSON.read_text(encoding="utf-8"))
    assert bench["baseline_hybrid_rrf"]["recall_at_3"] >= bench["hybrid_with_reranker"]["recall_at_3"]

    with KnowledgeRetriever() as ret:
        hits = retrieve_with_optional_rerank(
            ret,
            "Section 112 and Section 185 Motor Vehicles Act 1988 speed limits drunken driving",
            final_k=6,
            use_hybrid=True,
        )
        bundle = select_context_chunks(hits, ContextSelectionConfig(max_chunks=4, max_context_chars=4500))
        assert len(bundle.selected_chunks) >= 2
        pages = {c.page for c in bundle.selected_chunks}
        assert len(pages) >= 2  # Multi-page preservation verified on real MV Act retrieval

        cits = generate_citations(bundle.selected_chunks)
        val = validate_citations(
            cits,
            bundle.selected_chunks,
            claims_by_citation_number={1: bundle.selected_chunks[0].text[:160]},
            embedding_service=ret.embedding_service,
        )
        assert val.metadata_all_valid is True
        assert val.per_citation[0]["semantic_support_status"] == "SUPPORTED"
