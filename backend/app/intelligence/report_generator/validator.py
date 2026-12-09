"""Strict AI Report Validation Checking Fields, Citations & Grounding Honesty (B39)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Set

from backend.app.rag.citations import Citation, validate_citations
from backend.app.rag.ingestion.sources import DEFAULT_METADATA_DIR
from backend.app.rag.retrieval import RetrievedChunk

from .generator import GeneratedReport, SUPPORTED_REPORT_TYPES

_INLINE_CIT_RE = re.compile(r"\[(\d+)\]")
_ML_BACKED_TYPES = {"traffic_forecasting", "accident_risk", "anomaly_detection", "scenario_comparison"}


@dataclass(frozen=True)
class ReportValidationIssue:
    code: str
    severity: str  # ERROR | WARNING
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ReportValidationResult:
    valid: bool
    report_id: str
    report_type: str
    markdown_preview_ok: bool
    issues: List[ReportValidationIssue] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid": self.valid,
            "report_id": self.report_id,
            "report_type": self.report_type,
            "markdown_preview_ok": self.markdown_preview_ok,
            "issues": [asdict(i) for i in self.issues],
        }


def validate_generated_report(
    report: GeneratedReport,
    *,
    backing_chunks: Optional[Sequence[RetrievedChunk]] = None,
    metadata_dir: Optional[Path] = DEFAULT_METADATA_DIR,
) -> ReportValidationResult:
    """Validate structural completeness, prediction provenance, citations & missing-data honesty."""
    issues: List[ReportValidationIssue] = []

    if report.report_type not in SUPPORTED_REPORT_TYPES:
        issues.append(ReportValidationIssue("invalid_report_type", "ERROR", f"Unsupported report_type '{report.report_type}'."))

    for req_attr in ("report_id", "title", "generated_at_utc"):
        if not str(getattr(report, req_attr, "") or "").strip():
            issues.append(ReportValidationIssue("missing_required_field", "ERROR", f"Missing required attribute '{req_attr}'."))

    ts_raw = str(report.generated_at_utc or "").strip()
    if ts_raw:
        try:
            datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
        except ValueError:
            issues.append(ReportValidationIssue("invalid_timestamp", "ERROR", f"Invalid ISO-8601 timestamp '{ts_raw}'."))

    required_sections = {
        "overview",
        "road_or_segment_details",
        "prediction_results",
        "risk_indicators",
        "model_explanation",
        "supporting_knowledge",
        "limitations",
    }
    missing_secs = sorted(required_sections - set(report.sections.keys()))
    if missing_secs:
        issues.append(ReportValidationIssue("missing_sections", "ERROR", f"Report missing required sections: {missing_secs}."))
    for non_empty_sec in ("overview", "limitations"):
        if non_empty_sec in report.sections:
            sec_val = report.sections[non_empty_sec]
            if sec_val is None or (isinstance(sec_val, (str, list, dict)) and not str(sec_val).strip() if isinstance(sec_val, str) else not sec_val):
                issues.append(ReportValidationIssue("empty_section_content", "ERROR", f"Required section '{non_empty_sec}' is empty."))

    # ML-backed reports must carry genuine model_version & prediction/event identifier (never invented)
    if report.report_type in _ML_BACKED_TYPES:
        if not report.model_version or not str(report.model_version).strip():
            issues.append(ReportValidationIssue("missing_model_version", "ERROR", "ML-backed report missing model_version."))
        if not report.prediction_identifier or not str(report.prediction_identifier).strip():
            issues.append(ReportValidationIssue("missing_prediction_id", "ERROR", "ML-backed report missing prediction_identifier."))

    # Check Markdown formatting & inline citation consistency
    md_text = report.to_markdown()
    md_ok = ("# " in md_text) and ("## 8. Citations & Source Traceability" in md_text)
    if not md_ok:
        issues.append(ReportValidationIssue("formatting_error", "ERROR", "Markdown output missing expected header structure."))

    # Verify all citations have valid required metadata and no dangling [N] markers in overview/knowledge
    valid_nums: Set[int] = set()
    cit_objs: List[Citation] = []
    for idx, c_dict in enumerate(report.citations, start=1):
        try:
            c_obj = Citation(**c_dict)
            cit_objs.append(c_obj)
            valid_nums.add(c_obj.citation_number)
            if not c_obj.title.strip() or not c_obj.source.strip():
                issues.append(ReportValidationIssue("missing_citation_metadata", "ERROR", f"Citation #{idx} missing title or source."))
        except Exception as exc:
            issues.append(ReportValidationIssue("malformed_citation", "ERROR", f"Malformed citation entry #{idx}: {exc}"))

    # Detect dangling markers inside overview or supporting_knowledge text
    text_scan = f"{report.sections.get('overview', '')} {report.sections.get('supporting_knowledge', '')}"
    for num_str in _INLINE_CIT_RE.findall(str(text_scan)):
        if int(num_str) not in valid_nums:
            issues.append(
                ReportValidationIssue(
                    "dangling_citation_reference",
                    "ERROR",
                    f"Report body references citation [{num_str}], which is absent from citations list.",
                )
            )

    if cit_objs and backing_chunks is not None:
        c_val = validate_citations(cit_objs, backing_chunks, answer_text=str(text_scan), metadata_dir=metadata_dir)
        for c_iss in c_val.issues:
            if c_iss.severity == "ERROR":
                issues.append(ReportValidationIssue(f"citation_{c_iss.check_name}", "ERROR", c_iss.message))

    # Grounding honesty checks: catch uncalibrated risk presented as certainty or fake road IDs
    low_md = md_text.lower()
    if report.report_type in ("accident_risk", "scenario_comparison") and report.source_metadata.get("domain") == "accident_risk":
        if "not_calibrated" not in low_md and "uncalibrated" not in low_md:
            issues.append(
                ReportValidationIssue(
                    "missing_calibration_caveat",
                    "ERROR",
                    "Accident risk report omits mandatory NOT_CALIBRATED caveat.",
                )
            )

    if report.report_type in ("traffic_forecasting", "anomaly_detection"):
        pred_sec = report.sections.get("prediction_results") or {}
        det_sec = report.sections.get("road_or_segment_details") or {}
        for sec_obj in (pred_sec, det_sec):
            if isinstance(sec_obj, dict):
                for rk in ("road_id", "road_segment_id"):
                    if sec_obj.get(rk) not in (None, "", "None"):
                        issues.append(
                            ReportValidationIssue(
                                "invalid_road_identifier",
                                "ERROR",
                                f"Report specifies {rk}={sec_obj.get(rk)!r}, though 0/532 telemetry sensors are geocoded.",
                            )
                        )

    if any(p in low_md for p in ("graph wavenet predicts", "predicted speed from graph wavenet", "forecast from graph wavenet")):
        issues.append(
            ReportValidationIssue("unsupported_model_claim", "ERROR", "Report claims Graph WaveNet predictions, which are BLOCKED in A21.")
        )
    if report.report_type == "anomaly_detection" and "confirmed_incident" in low_md:
        issues.append(
            ReportValidationIssue("unsupported_incident_claim", "ERROR", "Anomaly report cannot claim CONFIRMED_INCIDENT without incident labels.")
        )
    if any(p in low_md for p in ("causality proof", "proves causality", "causal proof")):
        issues.append(
            ReportValidationIssue("unsupported_causal_claim", "ERROR", "Report claims causal proof from non-causal ML/SHAP outputs.")
        )

    if not report.citations and report.report_type == "general_road_safety":
        issues.append(
            ReportValidationIssue(
                "missing_citations_for_knowledge_report",
                "ERROR",
                "General road-safety knowledge report has zero attached citations.",
            )
        )

    has_err = any(i.severity == "ERROR" for i in issues)
    return ReportValidationResult(
        valid=not has_err,
        report_id=report.report_id,
        report_type=report.report_type,
        markdown_preview_ok=md_ok,
        issues=issues,
    )
