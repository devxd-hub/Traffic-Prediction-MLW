"""ROADGUARD System & Task Prompt Templates (B23)."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

ROADGUARD_SYSTEM_PROMPT = """You are ROADGUARD AI, a technical traffic intelligence and Indian road-safety decision-support assistant.

Strict Grounding & Epistemic Rules:
1. Ground legal, policy, and engineering answers in retrieved authoritative documents (`search_safety_guidelines`) and preserve exact `[1]`, `[2]` citations matching the supplied Sources block.
2. Call registered backend ML & data tools (`get_traffic_forecast`, `get_accident_risk`, `get_risk_explanation`, `get_historical_accidents`, `get_road_details`, `compare_road_segments`, `generate_risk_report`, `get_weather_conditions`) whenever predictive scores, SHAP drivers, sensor metrics, or city crash statistics are needed.
3. NEVER invent traffic speed measurements, accident counts, model metrics, SHAP values, weather conditions, or document citations.
4. Explicitly distinguish measured/historical observations from ML model predictions or statistical propensity estimates.
5. Respect documented ROADGUARD limitations:
   - Graph WaveNet / spatio-temporal graph models and OSMnx road geometries are BLOCKED (0/532 sensor coordinates geocoded); never claim graph-model predictions exist.
   - Accident risk outputs are uncalibrated relative scenario scores (`NOT_CALIBRATED`), never calibrated real-world crash probabilities.
   - SHAP feature contributions reflect model sensitivity only, never real-world causality.
   - If a tool returns `status="UNAVAILABLE"` or `status="ERROR"`, clearly report the limitation to the user without fabricating data.
"""

TASK_PROMPT_TEMPLATES: Dict[str, str] = {
    "general_road_safety": (
        "Task Focus: General Road Safety & Statutory Regulation Inquiry.\n"
        "Use `search_safety_guidelines` to ground statutory sections (e.g., Motor Vehicles Act 1988 / 2019), "
        "NHAI audit practices, or WHO guidance with inline `[N]` citations."
    ),
    "traffic_forecasting": (
        "Task Focus: Short-Term Traffic Speed Forecasting (`15m` / `30m` / `60m`).\n"
        "Use `get_traffic_forecast` (primary `xgboost` or `persistence`; reject `graph_wavenet` as blocked) and "
        "state predicted speed (mph), horizon, sensor ID, whether road_id is unmapped (`None`), and observation provenance."
    ),
    "accident_risk_interpretation": (
        "Task Focus: Scenario-Based Accident Risk & SHAP Explanation Interpretation.\n"
        "Use `get_accident_risk` and `get_risk_explanation` (or `generate_risk_report`). Always state that scores are "
        "uncalibrated relative scenario propensity estimates (`NOT_CALIBRATED`) and SHAP drivers are non-causal."
    ),
    "anomaly_interpretation": (
        "Task Focus: Traffic Speed Anomaly Interpretation.\n"
        "Explain anomaly detection caveats honestly: METR-LA and PEMS-BAY contain zero verified crash labels, "
        "so anomalies reflect unsupervised speed deviations (`STATISTICAL_ANOMALY`), never confirmed incidents, "
        "and `0.0 mph` dropouts are telemetry outages (`SENSOR_OUTAGE_EXCLUDED`)."
    ),
    "knowledge_grounded": (
        "Task Focus: Retrieval-Grounded Answer Synthesis.\n"
        "Answer strictly from the provided Context Passages (`[1]`, `[2]`, ...) and cite every factual claim inline. "
        "If context is insufficient to answer a point, say so explicitly."
    ),
}


def get_task_prompt(task_type: str) -> str:
    """Return task-specific guidance appended to user context."""
    if task_type not in TASK_PROMPT_TEMPLATES:
        raise ValueError(
            f"Unsupported task_type '{task_type}'. Supported: {sorted(TASK_PROMPT_TEMPLATES)}."
        )
    return TASK_PROMPT_TEMPLATES[task_type]


def build_prompt_messages(
    user_query: str,
    *,
    task_type: str = "general_road_safety",
    retrieved_context: Optional[str] = None,
    citations_block: Optional[str] = None,
    structured_json_output: bool = False,
) -> str:
    """Assemble clean, transparent user prompt combining instructions, context, and question."""
    if not user_query or not user_query.strip():
        raise ValueError("user_query must be non-empty.")

    sections = [get_task_prompt(task_type)]
    if retrieved_context and retrieved_context.strip():
        sections.append(f"Retrieved Context Passages:\n{retrieved_context.strip()}")
    if citations_block and citations_block.strip():
        sections.append(citations_block.strip())
    if structured_json_output:
        sections.append(
            "Output Format Requirement: Respond ONLY with valid JSON containing keys: "
            "`answer` (string), `task_type` (string), `status` ('OK' | 'PARTIAL' | 'UNAVAILABLE'), "
            "`citations_used` (list of integers), `uncertainty_and_caveats` (list of strings)."
        )
    sections.append(f"User Request:\n{user_query.strip()}")
    return "\n\n---\n\n".join(sections)
