"""Retrieval Evaluation Benchmark comparing Semantic vs Hybrid Retrieval & Filtering (B16)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from backend.app.rag.ingestion.sources import PROJECT_ROOT
from .retriever import KnowledgeRetriever, MetadataFilter, RetrievedChunk

DEFAULT_RETRIEVAL_EVAL_JSON = PROJECT_ROOT / "reports" / "rag" / "retrieval_evaluation_results.json"
DEFAULT_RETRIEVAL_EVAL_MD = PROJECT_ROOT / "reports" / "rag" / "RETRIEVAL_EVALUATION_REPORT.md"


@dataclass(frozen=True)
class RetrievalEvalCase:
    """Single representative evaluation query with strict document + content grounding."""

    query_id: str
    query: str
    category: str
    expected_doc_prefixes: Tuple[str, ...]
    expected_keywords: Tuple[str, ...]
    description: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# 15 representative queries spanning all 5 ROADGUARD knowledge categories
RETRIEVAL_EVAL_BENCHMARK: Tuple[RetrievalEvalCase, ...] = (
    RetrievalEvalCase(
        query_id="law_01_speed_limits",
        query="What does Section 112 of the Motor Vehicles Act 1988 state about maximum speed limits?",
        category="laws_and_regulations",
        expected_doc_prefixes=("laws_and_regulations_motor_vehicles_act_1988",),
        expected_keywords=("112", "speed"),
        description="Statutory speed-limit authority check",
    ),
    RetrievalEvalCase(
        query_id="law_02_drunk_driving_185",
        query="What is the blood alcohol concentration limit and punishment under Section 185 for driving by a drunken person?",
        category="laws_and_regulations",
        expected_doc_prefixes=("laws_and_regulations_motor_vehicles_act_1988", "laws_and_regulations_motor_vehicles_amendment_act_2019"),
        expected_keywords=("185", "alcohol", "30 mg"),
        description="Drunk driving statutory offence & amended penalty",
    ),
    RetrievalEvalCase(
        query_id="law_03_good_samaritan_2019",
        query="Protection of Good Samaritans from civil or criminal liability under Section 134A Motor Vehicles Amendment Act 2019",
        category="laws_and_regulations",
        expected_doc_prefixes=("laws_and_regulations_motor_vehicles_amendment_act_2019",),
        expected_keywords=("134a", "good samaritan"),
        description="2019 Amendment Act Good Samaritan provision",
    ),
    RetrievalEvalCase(
        query_id="law_04_helmet_seatbelt_penalty",
        query="Updated penalty fines for driving without protective headgear helmet or safety belt in Motor Vehicles Amendment Act 2019",
        category="laws_and_regulations",
        expected_doc_prefixes=("laws_and_regulations_motor_vehicles_amendment_act_2019", "laws_and_regulations_motor_vehicles_act_1988"),
        expected_keywords=("194b", "194d", "safety belt", "protective headgear", "one thousand rupees"),
        description="Amended safety device penalty retrieval",
    ),
    RetrievalEvalCase(
        query_id="gov_01_rsa_stages",
        query="What are the stages of a Road Safety Audit on National Highways from planning to existing roads?",
        category="government_reports",
        expected_doc_prefixes=("government_reports_nhai_road_safety_audit_manual",),
        expected_keywords=("stage", "audit", "feasibility", "preliminary", "detailed design"),
        description="NHAI Road Safety Audit lifecycle stages",
    ),
    RetrievalEvalCase(
        query_id="gov_02_blackspot_audit",
        query="How are accident blackspots and hazardous highway locations audited and mitigated in the NHAI manual?",
        category="government_reports",
        expected_doc_prefixes=("government_reports_nhai_road_safety_audit_manual",),
        expected_keywords=("black spot", "blackspot", "crash", "audit", "collision"),
        description="NHAI crash investigation / blackspot audit methodology",
    ),
    RetrievalEvalCase(
        query_id="who_01_india_profile",
        query="Global Status Report on Road Safety 2023 road traffic fatalities trends and legislation",
        category="road_safety_guidelines",
        expected_doc_prefixes=("road_safety_guidelines_who_global_status_report_road_safety_2023",),
        expected_keywords=("death", "fatality", "fatalities", "speed", "legislation"),
        description="WHO 2023 report global traffic fatality burden",
    ),
    RetrievalEvalCase(
        query_id="who_02_save_lives_speed",
        query="WHO Save LIVES technical package speed management interventions and urban speed limits",
        category="road_safety_guidelines",
        expected_doc_prefixes=("road_safety_guidelines_who_save_lives_road_safety_package",),
        expected_keywords=("speed", "save lives", "management", "traffic calming"),
        description="WHO Save LIVES speed management intervention",
    ),
    RetrievalEvalCase(
        query_id="who_03_post_crash_care",
        query="Save LIVES emergency pre-hospital survival post-crash trauma care interventions",
        category="road_safety_guidelines",
        expected_doc_prefixes=("road_safety_guidelines_who_save_lives_road_safety_package", "road_safety_guidelines_who_global_status_report_road_safety_2023"),
        expected_keywords=("survival", "emergency", "post-crash", "trauma"),
        description="Post-crash care safety guidelines",
    ),
    RetrievalEvalCase(
        query_id="res_01_dcrnn_metr_la",
        query="How does DCRNN model traffic speed as a diffusion process on METR-LA and PEMS-BAY sensor graphs?",
        category="research_papers",
        expected_doc_prefixes=("research_papers_dcrnn_traffic_forecasting_li_2018",),
        expected_keywords=("diffusion", "metr-la", "pems-bay", "random walk"),
        description="DCRNN benchmark graph formulation",
    ),
    RetrievalEvalCase(
        query_id="res_02_graph_wavenet_adaptive",
        query="How does Graph WaveNet learn a self-adaptive adjacency matrix using dilated causal convolution?",
        category="research_papers",
        expected_doc_prefixes=("research_papers_graph_wavenet_wu_2019",),
        expected_keywords=("self-adaptive", "adjacency", "dilated", "wavenet"),
        description="Graph WaveNet architecture mechanism",
    ),
    RetrievalEvalCase(
        query_id="tech_01_xgboost_forecast",
        query="Why was XGBoost selected as primary model for ROADGUARD traffic speed forecasting over LSTM?",
        category="technical_documentation",
        expected_doc_prefixes=("technical_documentation_traffic_xgboost", "technical_documentation_MODEL_CATALOGUE", "technical_documentation_GROUP_A_COMPLETION_AUDIT"),
        expected_keywords=("xgboost", "rmse", "mae", "primary", "35.8x"),
        description="ROADGUARD traffic model selection evidence",
    ),
    RetrievalEvalCase(
        query_id="tech_02_graph_blocked",
        query="Why is Graph WaveNet blocked in ROADGUARD A21 and why is graph explainability not applicable in A34?",
        category="technical_documentation",
        expected_doc_prefixes=("technical_documentation_GRAPH_EXPLAINABILITY", "technical_documentation_MODEL_CATALOGUE", "technical_documentation_GROUP_A_FINAL_ML_READINESS_AUDIT"),
        expected_keywords=("0/532", "coordinates", "blocked", "road_network"),
        description="ROADGUARD A21/A34 blocker governance",
    ),
    RetrievalEvalCase(
        query_id="tech_03_risk_uncalibrated",
        query="Why are ROADGUARD accident risk logistic regression predictions labeled NOT_CALIBRATED?",
        category="technical_documentation",
        expected_doc_prefixes=("technical_documentation_accident_risk_logistic_regression", "technical_documentation_RISK_EVALUATION", "technical_documentation_ACCIDENT_RISK_TARGET"),
        expected_keywords=("not_calibrated", "platt", "117", "relative"),
        description="Accident risk calibration & relative score semantics",
    ),
    RetrievalEvalCase(
        query_id="tech_04_anomaly_isoforest",
        query="How does ROADGUARD Isolation Forest handle sensor outages and lack of incident labels on METR-LA?",
        category="technical_documentation",
        expected_doc_prefixes=("technical_documentation_anomaly_isolation_forest", "technical_documentation_ANOMALY_DEFINITION", "technical_documentation_ANOMALY_EVALUATION"),
        expected_keywords=("outage", "isolation", "0.0", "label"),
        description="Anomaly outage exclusion & unlabeled evaluation",
    ),
)


def _is_chunk_relevant(chunk: RetrievedChunk, case: RetrievalEvalCase) -> bool:
    doc_match = any(chunk.doc_id.startswith(pref) for pref in case.expected_doc_prefixes)
    if not doc_match:
        return False
    haystack = f"{chunk.section or ''} {chunk.text}".lower()
    return any(kw.lower() in haystack for kw in case.expected_keywords)


def evaluate_retrieval_mode(
    retriever: KnowledgeRetriever,
    cases: Sequence[RetrievalEvalCase] = RETRIEVAL_EVAL_BENCHMARK,
    *,
    mode: str = "semantic",
    top_k: int = 5,
) -> Dict[str, Any]:
    """Evaluate Recall@1/3/5, Precision@3/5, MRR@5, and coverage for a retrieval mode."""
    per_query: List[Dict[str, Any]] = []
    recalls_1: List[float] = []
    recalls_3: List[float] = []
    recalls_5: List[float] = []
    precs_3: List[float] = []
    precs_5: List[float] = []
    mrrs_5: List[float] = []
    latencies_ms: List[float] = []
    covered_categories: set[str] = set()
    retrieved_unique_docs: set[str] = set()

    for case in cases:
        t0 = time.perf_counter()
        if mode == "semantic":
            hits = retriever.retrieve_semantic(case.query, top_k=top_k)
        elif mode == "hybrid":
            hits = retriever.retrieve_hybrid(case.query, top_k=top_k)
        else:
            raise ValueError(f"Unsupported mode '{mode}'.")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        rels = [_is_chunk_relevant(h, case) for h in hits]
        for h in hits:
            retrieved_unique_docs.add(h.doc_id)

        r1 = 1.0 if any(rels[:1]) else 0.0
        r3 = 1.0 if any(rels[:3]) else 0.0
        r5 = 1.0 if any(rels[:5]) else 0.0
        p3 = sum(rels[:3]) / min(3, max(1, len(hits)))
        p5 = sum(rels[:5]) / min(5, max(1, len(hits)))
        rr = 0.0
        for idx, is_rel in enumerate(rels[:5], start=1):
            if is_rel:
                rr = 1.0 / idx
                break

        if r5 > 0.0:
            covered_categories.add(case.category)

        recalls_1.append(r1)
        recalls_3.append(r3)
        recalls_5.append(r5)
        precs_3.append(p3)
        precs_5.append(p5)
        mrrs_5.append(rr)

        per_query.append({
            "query_id": case.query_id,
            "category": case.category,
            "query": case.query,
            "hit_at_1": bool(r1),
            "hit_at_3": bool(r3),
            "hit_at_5": bool(r5),
            "precision_at_3": round(p3, 4),
            "precision_at_5": round(p5, 4),
            "reciprocal_rank": round(rr, 4),
            "latency_ms": round(dt_ms, 2),
            "top_results": [
                {
                    "rank": h.rank,
                    "doc_id": h.doc_id,
                    "page": h.page,
                    "score": h.score,
                    "relevant": rel,
                }
                for h, rel in zip(hits, rels)
            ],
        })

    all_cats = {c.category for c in cases}
    return {
        "mode": mode,
        "num_queries": len(cases),
        "metrics": {
            "recall_at_1": round(float(np.mean(recalls_1)), 4),
            "recall_at_3": round(float(np.mean(recalls_3)), 4),
            "recall_at_5": round(float(np.mean(recalls_5)), 4),
            "precision_at_3": round(float(np.mean(precs_3)), 4),
            "precision_at_5": round(float(np.mean(precs_5)), 4),
            "mrr_at_5": round(float(np.mean(mrrs_5)), 4),
            "category_coverage_pct": round(len(covered_categories) / max(1, len(all_cats)) * 100.0, 2),
            "unique_docs_surfaced": len(retrieved_unique_docs),
            "mean_latency_ms": round(float(np.mean(latencies_ms)), 2),
        },
        "per_query": per_query,
    }


def verify_metadata_filtering(retriever: KnowledgeRetriever) -> Dict[str, Any]:
    """Verify B15 metadata filters enforce strict zero-leakage across categories & sources."""
    checks = [
        ("laws_only", "speed limit offence penalties", MetadataFilter(categories=["laws_and_regulations"])),
        ("research_only", "graph adjacency traffic forecasting", MetadataFilter(categories=["research_papers"])),
        ("tech_only", "XGBoost RMSE accident risk calibration", MetadataFilter(categories=["technical_documentation"])),
        ("who_only", "speed management fatality prevention", MetadataFilter(categories=["road_safety_guidelines"])),
        ("gov_only", "road safety audit blackspot", MetadataFilter(categories=["government_reports"])),
    ]
    rows: List[Dict[str, Any]] = []
    all_pure = True
    for name, q, flt in checks:
        sem_hits = retriever.retrieve_semantic(q, top_k=5, metadata_filter=flt)
        hyb_hits = retriever.retrieve_hybrid(q, top_k=5, metadata_filter=flt)
        expected_cats = set(flt.categories or [])
        sem_pure = bool(sem_hits) and all(h.category in expected_cats for h in sem_hits)
        hyb_pure = bool(hyb_hits) and all(h.category in expected_cats for h in hyb_hits)
        if not (sem_pure and hyb_pure):
            all_pure = False
        rows.append({
            "filter_name": name,
            "expected_categories": sorted(expected_cats),
            "semantic_count": len(sem_hits),
            "semantic_100pct_pure": sem_pure,
            "hybrid_count": len(hyb_hits),
            "hybrid_100pct_pure": hyb_pure,
        })
    return {"all_filters_passed_purity": all_pure, "checks": rows}


def run_retrieval_evaluation(
    retriever: KnowledgeRetriever,
    *,
    out_json: Path = DEFAULT_RETRIEVAL_EVAL_JSON,
    out_md: Path = DEFAULT_RETRIEVAL_EVAL_MD,
) -> Dict[str, Any]:
    """Run full B16 Semantic vs Hybrid evaluation + metadata filtering verification."""
    sem_res = evaluate_retrieval_mode(retriever, mode="semantic", top_k=5)
    hyb_res = evaluate_retrieval_mode(retriever, mode="hybrid", top_k=5)
    flt_res = verify_metadata_filtering(retriever)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "embedding_model": retriever.embedding_service.model_name,
        "embedding_version": retriever.embedding_service.model_version,
        "collection_name": retriever.store.collection_name,
        "total_points_indexed": retriever.store.collection_count(),
        "semantic_only": sem_res,
        "hybrid_rrf": hyb_res,
        "metadata_filtering_verification": flt_res,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    ms, mh = sem_res["metrics"], hyb_res["metrics"]
    lines = [
        "# ROADGUARD — Group B Retrieval Evaluation Report (B16)",
        "",
        f"**Generated At (UTC):** `{payload['generated_at_utc']}`  ",
        f"**Embedding Model:** `{payload['embedding_model']}` (`{payload['embedding_version']}`)  ",
        f"**Qdrant Collection:** `{payload['collection_name']}` (`{payload['total_points_indexed']}` chunks)  ",
        f"**Benchmark Size:** `{sem_res['num_queries']}` grounded queries across `5` knowledge categories",
        "",
        "## 1. Semantic-Only vs. Hybrid (Dense Cosine + BM25 RRF) Comparison",
        "| Mode | Recall@1 | Recall@3 | Recall@5 | Precision@3 | Precision@5 | MRR@5 | Cat Coverage (%) | Docs Surfaced | Mean Latency (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| `semantic` (Qdrant Cosine) | {ms['recall_at_1']:.4f} | {ms['recall_at_3']:.4f} | {ms['recall_at_5']:.4f} | {ms['precision_at_3']:.4f} | {ms['precision_at_5']:.4f} | {ms['mrr_at_5']:.4f} | {ms['category_coverage_pct']}% | {ms['unique_docs_surfaced']} | {ms['mean_latency_ms']:.2f} |",
        f"| `hybrid_rrf` (Dense + BM25) | {mh['recall_at_1']:.4f} | {mh['recall_at_3']:.4f} | {mh['recall_at_5']:.4f} | {mh['precision_at_3']:.4f} | {mh['precision_at_5']:.4f} | {mh['mrr_at_5']:.4f} | {mh['category_coverage_pct']}% | {mh['unique_docs_surfaced']} | {mh['mean_latency_ms']:.2f} |",
        "",
        "## 2. Metadata Filtering Isolation Checks (B15)",
        f"- **All Filtered Queries 100% Pure:** `{flt_res['all_filters_passed_purity']}`",
        "",
        "| Filter | Expected Category | Semantic Hits | Semantic Pure | Hybrid Hits | Hybrid Pure |",
        "|---|---|---:|---|---:|---|",
    ]
    for chk in flt_res["checks"]:
        lines.append(
            f"| `{chk['filter_name']}` | `{chk['expected_categories']}` | {chk['semantic_count']} | `{chk['semantic_100pct_pure']}` | {chk['hybrid_count']} | `{chk['hybrid_100pct_pure']}` |"
        )

    lines.extend([
        "",
        "## 3. Per-Query Breakdown (Hybrid RRF)",
        "| Query ID | Category | Hit@1 | Hit@3 | Hit@5 | P@3 | P@5 | MRR |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for pq in hyb_res["per_query"]:
        lines.append(
            f"| `{pq['query_id']}` | `{pq['category']}` | {pq['hit_at_1']} | {pq['hit_at_3']} | {pq['hit_at_5']} | {pq['precision_at_3']:.4f} | {pq['precision_at_5']:.4f} | {pq['reciprocal_rank']:.4f} |"
        )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload
