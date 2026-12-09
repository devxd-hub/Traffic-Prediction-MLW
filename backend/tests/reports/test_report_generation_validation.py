"""Comprehensive Verification Tests for ROADGUARD AI Report Generation & Validation (B38–B39)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.intelligence.report_generator import (  # noqa: E402
    GeneratedReport,
    SUPPORTED_REPORT_TYPES,
    generate_accident_risk_report,
    generate_anomaly_report,
    generate_general_knowledge_report,
    generate_scenario_comparison_report,
    generate_traffic_forecast_report,
    validate_generated_report,
)
from backend.app.intelligence.scenario_engine import ScenarioDefinition, run_scenario_simulation  # noqa: E402
from backend.app.llm.tools import execute_validated_tool  # noqa: E402
from backend.app.rag.citations import Citation, generate_citations  # noqa: E402
from backend.app.rag.retrieval import KnowledgeRetriever, MetadataFilter  # noqa: E402
from training.ml_runner import _sample_risk_payload, _sample_traffic_payload  # noqa: E402


# ==============================================================================
# 1. ALL FIVE REPORT TYPES & STRUCTURED SERIALIZATION (B38)
# ==============================================================================


def test_valid_reports_all_five_domains_with_real_ml_and_rag() -> None:
    """Verify valid JSON + Markdown report construction & validation across all 5 report types."""
    assert set(SUPPORTED_REPORT_TYPES) == {
        "traffic_forecasting",
        "accident_risk",
        "anomaly_detection",
        "scenario_comparison",
        "general_road_safety",
    }

    # 1. Traffic forecasting (partial result omitting explanation -> marked UNAVAILABLE without fake values)
    fc_res = execute_validated_tool("get_traffic_forecast", {"dataset_id": "metr_la", "model": "xgboost", "horizon_minutes": 15, "test_index": 0})
    r_tr = generate_traffic_forecast_report(fc_res["data"], explanation=None, citations=[])
    v_tr = validate_generated_report(r_tr)
    assert v_tr.valid is True and v_tr.markdown_preview_ok is True
    assert "`UNAVAILABLE`" in r_tr.to_markdown()
    assert json.loads(r_tr.to_json())["prediction_identifier"] == fc_res["data"]["prediction_id"]

    # 2. Accident risk + SHAP
    rk_res = execute_validated_tool("get_risk_explanation", _sample_risk_payload())
    r_rk = generate_accident_risk_report(rk_res["data"]["prediction"], explanation=rk_res["data"]["explanation"])
    assert validate_generated_report(r_rk).valid is True
    assert "NOT_CALIBRATED" in r_rk.to_markdown()

    # 3. Anomaly detection
    r_an = generate_anomaly_report({
        "event_id": "ev-real-check-1",
        "dataset_id": "metr_la",
        "sensor_id": "773869",
        "road_segment_id": None,
        "model_name": "isolation_forest",
        "model_version": "A30.1.0-isolation_forest",
        "anomaly_score": 0.6919,
        "detection_threshold": 0.6203,
        "detection_status": "STATISTICAL_ANOMALY",
        "traffic_observation": {"traffic_speed_mph": 39.2},
    })
    assert validate_generated_report(r_an).valid is True

    # 4. Scenario comparison (real XGBoost + SHAP + RAG)
    base_tr = _sample_traffic_payload("metr_la")
    base_tr["forecast_horizon_minutes"] = 15
    sim = run_scenario_simulation(
        base_tr,
        ScenarioDefinition(scenario_type="reduced_road_speed", domain="traffic_forecasting"),
        include_explanation=True,
        include_knowledge=True,
        knowledge_top_k=2,
    )
    r_sc = generate_scenario_comparison_report(sim)
    assert validate_generated_report(r_sc).valid is True
    assert sim.model_version in r_sc.to_markdown()

    # 5. Knowledge-based general road safety with real backing chunks
    with KnowledgeRetriever() as ret:
        hits = ret.retrieve_hybrid("Section 185 drunken driving blood alcohol limit", top_k=2, metadata_filter=MetadataFilter(categories=["laws_and_regulations"]))
    cits = generate_citations(hits)
    r_gen = generate_general_knowledge_report(
        "What is the legal blood alcohol limit under Section 185?",
        synthesized_answer="Under Section 185 [1], driving with blood alcohol over 30 mg per 100 ml is an offence.",
        supporting_knowledge=hits[0].text,
        citations=cits,
    )
    assert validate_generated_report(r_gen, backing_chunks=hits).valid is True


# ==============================================================================
# 2. REJECTED / INVALID REPORT CONDITIONS (B39)
# ==============================================================================


def test_missing_prediction_missing_citations_and_malformed_inputs_rejected() -> None:
    """Verify missing prediction provenance, missing citations, malformed citations, and dangling [N] fail."""
    # Empty prediction dict must NOT invent model_version or prediction_id -> validation fails
    r_empty_fc = generate_traffic_forecast_report({})
    assert r_empty_fc.model_version is None and r_empty_fc.prediction_identifier is None
    val_empty_fc = validate_generated_report(r_empty_fc)
    assert val_empty_fc.valid is False
    codes = {i.code for i in val_empty_fc.issues}
    assert {"missing_model_version", "missing_prediction_id"}.issubset(codes)

    # Knowledge report without citations fails strictly
    r_nocit = generate_general_knowledge_report(
        "Speed limit rules?",
        synthesized_answer="Drive safely.",
        supporting_knowledge="",
        citations=[],
    )
    val_nocit = validate_generated_report(r_nocit)
    assert val_nocit.valid is False
    assert any(i.code == "missing_citations_for_knowledge_report" for i in val_nocit.issues)

    # Dangling inline citation & malformed citation dict & wrong report_type
    bad_rep = GeneratedReport(
        report_id="bad-struct-1",
        report_type="unknown_type",
        title="Malformed",
        generated_at_utc="2026-12-08T12:00:00+00:00",
        model_name="XGBoost",
        model_version="v1",
        prediction_identifier="pid-1",
        sections={"overview": "Claim [9]."},  # Missing 6 required keys
        citations=[{"citation_number": 1}],  # Malformed Citation dict
    )
    val_bad = validate_generated_report(bad_rep)
    assert val_bad.valid is False
    bad_codes = {i.code for i in val_bad.issues}
    assert {"invalid_report_type", "missing_sections", "malformed_citation", "dangling_citation_reference"}.issubset(bad_codes)


def test_invalid_timestamp_and_empty_section_values_strictly_rejected() -> None:
    """Audit check: invalid ISO timestamp and empty section values should fail validate_generated_report."""
    bad_ts_rep = GeneratedReport(
        report_id="ts-bad-1",
        report_type="general_road_safety",
        title="Invalid Timestamp & Empty Overview",
        generated_at_utc="NOT_A_VALID_ISO_TIMESTAMP",
        model_name="KnowledgeRetriever",
        model_version="B8-B20",
        prediction_identifier=None,
        sections={
            "overview": "",
            "road_or_segment_details": "NOT APPLICABLE",
            "prediction_results": "NOT APPLICABLE",
            "risk_indicators": "NOT APPLICABLE",
            "model_explanation": None,
            "supporting_knowledge": "",
            "limitations": [],
        },
        citations=[
            Citation(
                citation_number=1,
                citation_id="CIT-1",
                marker="[1]",
                doc_id="laws_and_regulations_motor_vehicles_act_1988_1515b622",
                chunk_id="cid-1",
                chunk_key="k1",
                title="Motor Vehicles Act 1988",
                source="India Code",
                page=1,
                section="Chapter I",
                document_identifier="Act 59",
                source_url=None,
                category="laws_and_regulations",
                quoted_excerpt="Excerpt.",
                formatted_reference="[1] MV Act 1988",
            ).to_dict()
        ],
    )
    res = validate_generated_report(bad_ts_rep)
    assert res.valid is False, (
        f"Expected invalid timestamp 'NOT_A_VALID_ISO_TIMESTAMP' and empty overview/limitations to fail validation, got valid={res.valid}, issues={res.issues}"
    )


def test_invalid_road_identifier_and_unsupported_claims_strictly_rejected() -> None:
    """Audit check: fake road_segment_id on unmapped sensors and unsupported Graph WaveNet / causal claims should fail."""
    rep_fake = GeneratedReport(
        report_id="claim-bad-1",
        report_type="anomaly_detection",
        title="Bad Road ID & Unsupported Claims",
        generated_at_utc="2026-12-08T12:00:00+00:00",
        model_name="isolation_forest",
        model_version="A30.1.0",
        prediction_identifier="ev-bad-1",
        sections={
            "overview": "Graph WaveNet predicts 62 mph and confirms a crash causality proof on FAKE_NH44.",
            "road_or_segment_details": {"sensor_id": "773869", "road_segment_id": "FAKE_NH44"},
            "prediction_results": {"event_id": "ev-bad-1", "road_segment_id": "FAKE_NH44"},
            "risk_indicators": {"detection_status": "CONFIRMED_INCIDENT"},
            "model_explanation": None,
            "supporting_knowledge": None,
            "limitations": ["No limitations."],
        },
        citations=[],
    )
    res = validate_generated_report(rep_fake)
    assert res.valid is False, (
        f"Expected fabricated road_segment_id='FAKE_NH44' and Graph WaveNet / CONFIRMED_INCIDENT claims to fail validation, got valid={res.valid}, issues={res.issues}"
    )
