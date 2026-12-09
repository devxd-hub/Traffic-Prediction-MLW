"""Controlled ROADGUARD AI Tools with Strict Backend Validation (B25 & B27)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import threading
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.explainability import RoadguardExplainer, standardize_explanation  # noqa: E402
from backend.app.llm.provider.client import ToolDeclaration  # noqa: E402
from backend.app.ml.accident_risk.inference import AccidentRiskRequest  # noqa: E402
from backend.app.ml.traffic.forecasting_config import ForecastingConfig  # noqa: E402
from backend.app.ml.traffic.forecasting_data import load_prepared_splits  # noqa: E402
from backend.app.ml.traffic.inference import (  # noqa: E402
    ForecastInferenceError,
    ForecastRequest,
    TrafficForecastEngine,
)
from backend.app.rag.citations import generate_citations  # noqa: E402
from backend.app.rag.reranking import ContextSelectionConfig, select_context_chunks  # noqa: E402
from backend.app.rag.retrieval import KnowledgeRetriever, MetadataFilter  # noqa: E402
from training.ml_runner import _build_risk_engine  # noqa: E402

CITY_RISK_CSV = PROJECT_ROOT / "datasets" / "processed" / "accident_risk" / "indian_city_annual_risk_profile.csv"
STATE_RISK_CSV = PROJECT_ROOT / "datasets" / "processed" / "road-accidents-2024-states-road-accidents_cleaned.csv"
SENSOR_INVENTORY_CSV = PROJECT_ROOT / "datasets" / "processed" / "harmonized" / "sensor_metadata_inventory.csv"


# ==============================================================================
# STRICT PYDANTIC TOOL INPUT SCHEMAS (extra="forbid" prevents schema bypass)
# ==============================================================================


class TrafficForecastInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: Literal["metr_la", "pems_bay"] = "metr_la"
    model: str = Field(default="xgboost", description="Forecasting model: 'xgboost' (primary) or 'persistence'.")
    horizon_minutes: Literal[15, 30, 60] = 15
    sensor_id: Optional[str] = Field(default=None, description="Verified dataset sensor ID (e.g. '773869' for metr_la).")
    test_index: int = Field(default=0, ge=0, description="Aligned held-out test index when historical_observations is omitted.")
    historical_observations: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Optional 12 continuous 5-min {timestamp, traffic_speed} steps.",
    )


class AccidentScenarioInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: Literal["logistic_regression", "random_forest", "xgboost"] = "logistic_regression"
    Weather: str
    Road_Type: str
    Time_of_Day: str
    Traffic_Density: float
    Speed_Limit: float
    Number_of_Vehicles: float
    Driver_Alcohol: float
    Road_Condition: str
    Vehicle_Type: str
    Driver_Age: float
    Driver_Experience: float
    Road_Light_Condition: str


class HistoricalAccidentsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    location_name: Optional[str] = Field(
        default=None,
        description="Indian city or state name (e.g., 'Delhi', 'Bengaluru', 'Maharashtra').",
    )
    scope: Literal["city", "state"] = "city"
    top_n: int = Field(default=5, ge=1, le=20)


class RoadDetailsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sensor_id: str = Field(..., min_length=1, description="Verified traffic sensor ID (e.g. '773869', '400001').")
    dataset_id: Optional[Literal["metr_la", "pems_bay"]] = None


class WeatherConditionsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    location: str = Field(..., min_length=1, description="Location or corridor name.")
    timestamp: Optional[str] = None


class SafetyGuidelinesInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=2, description="Safety guideline, law, report, or ML question.")
    top_k: int = Field(default=4, ge=1, le=8)
    category: Optional[
        Literal[
            "laws_and_regulations",
            "government_reports",
            "road_safety_guidelines",
            "research_papers",
            "technical_documentation",
        ]
    ] = None


class CompareSegmentsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    identifiers: List[str] = Field(..., min_length=2, max_length=5, description="2-5 verified sensor IDs or Indian cities.")
    comparison_domain: Literal["traffic_sensors", "indian_cities"] = "traffic_sensors"
    dataset_id: Optional[Literal["metr_la", "pems_bay"]] = None


class RiskReportInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scenario: AccidentScenarioInput
    city_reference: Optional[str] = Field(default=None, description="Optional MoRTH 2024 Indian city name for regional macro context.")
    guideline_query: Optional[str] = Field(default=None, description="Optional legal/safety topic to cite alongside the risk scenario.")


# ==============================================================================
# TOOL HANDLER IMPLEMENTATIONS
# ==============================================================================


def _ok(tool_name: str, data: Any, warnings: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    return {
        "tool_name": tool_name,
        "status": "OK",
        "data": data,
        "warnings": list(warnings or ()),
    }


def _unavailable(tool_name: str, reason: str, data: Any = None) -> Dict[str, Any]:
    return {
        "tool_name": tool_name,
        "status": "UNAVAILABLE",
        "reason": reason,
        "data": data,
    }


def _error(tool_name: str, error: str) -> Dict[str, Any]:
    return {
        "tool_name": tool_name,
        "status": "ERROR",
        "error": error,
        "reason": error,
    }


def _exec_get_traffic_forecast(args: TrafficForecastInput) -> Dict[str, Any]:
    if args.model.lower().strip() in ("graph_wavenet", "dcrnn", "stgcn"):
        return _unavailable(
            "get_traffic_forecast",
            "Graph-based traffic forecasting ('graph_wavenet', 'dcrnn', 'stgcn') is BLOCKED in A21: "
            "0/532 sensor GPS coordinates available and OSMnx road_network has not been extracted. "
            "Use model='xgboost' (primary) or 'persistence'.",
        )
    if args.model.lower().strip() != "xgboost":
        return _unavailable(
            "get_traffic_forecast",
            f"Tool inference supports 'xgboost' (selected production engine). Requested model='{args.model}'.",
        )

    try:
        engine = TrafficForecastEngine(supported_horizons=(15, 30, 60))
        bundle = engine.load_dataset(args.dataset_id)
    except ForecastInferenceError as exc:
        return _error("get_traffic_forecast", f"Missing or invalid forecast artifact: {exc}")

    sid = args.sensor_id or next(iter(bundle.sensor_index_map.keys()), "773869")
    obs = args.historical_observations
    data_source = "USER_PROVIDED_SEQUENCE"

    if obs is None:
        # Load genuine contiguous 12-step held-out observation sequence from {dataset_id}_test.npz
        try:
            cfg = ForecastingConfig()
            panel, splits, _ = load_prepared_splits(args.dataset_id, cfg)
            s_idx = bundle.sensor_index_map.get(sid)
            if s_idx is None:
                return _error("get_traffic_forecast", f"Unknown sensor_id '{sid}' for '{args.dataset_id}'.")
            warm_start = splits.val_end + (cfg.history_window_steps - 1)
            max_origins = splits.total_timestamps - warm_start
            if args.test_index >= max_origins:
                return _error("get_traffic_forecast", f"test_index={args.test_index} out of bounds [0, {max_origins - 1}].")
            origin_idx = warm_start + int(args.test_index)
            hist_start = origin_idx - cfg.history_window_steps + 1
            speed_mat = panel.data[:, s_idx, panel.speed_index]
            obs = [
                {
                    "timestamp": pd.Timestamp(panel.timestamps[t]).isoformat(),
                    "traffic_speed": float(speed_mat[t]) if np.isfinite(speed_mat[t]) else None,
                }
                for t in range(hist_start, origin_idx + 1)
            ]
            data_source = f"HELD_OUT_TEST_SPLIT (test_index={args.test_index})"
        except Exception as exc:
            return _error("get_traffic_forecast", f"Failed loading prepared test sequence: {exc}")

    try:
        req = ForecastRequest(
            dataset_id=args.dataset_id,
            sensor_id=sid,
            forecast_horizon_minutes=args.horizon_minutes,
            historical_observations=obs,
        )
        pred = engine.predict(req)
        d = pred.to_dict()
        d["data_source"] = data_source
        return _ok(
            "get_traffic_forecast",
            d,
            warnings=["road_id is None (0/532 sensor coordinates geocoded); forecast is sensor-level mph prediction."],
        )
    except ForecastInferenceError as exc:
        return _error("get_traffic_forecast", str(exc))


def _scenario_dict(args: AccidentScenarioInput) -> Dict[str, Any]:
    return {
        "Weather": args.Weather,
        "Road_Type": args.Road_Type,
        "Time_of_Day": args.Time_of_Day,
        "Traffic_Density": args.Traffic_Density,
        "Speed_Limit": args.Speed_Limit,
        "Number_of_Vehicles": args.Number_of_Vehicles,
        "Driver_Alcohol": args.Driver_Alcohol,
        "Road_Condition": args.Road_Condition,
        "Vehicle_Type": args.Vehicle_Type,
        "Driver_Age": args.Driver_Age,
        "Driver_Experience": args.Driver_Experience,
        "Road_Light_Condition": args.Road_Light_Condition,
    }


def _exec_get_accident_risk(args: AccidentScenarioInput) -> Dict[str, Any]:
    try:
        engine = _build_risk_engine(args.model_id, None)
        req = AccidentRiskRequest.from_mapping(_scenario_dict(args))
        pred = engine.predict(req)
        return _ok("get_accident_risk", pred.to_dict(), warnings=pred.warnings)
    except Exception as exc:
        return _error("get_accident_risk", f"Accident risk inference failed: {exc}")


def _exec_get_risk_explanation(args: AccidentScenarioInput) -> Dict[str, Any]:
    try:
        explainer = RoadguardExplainer()
        req = AccidentRiskRequest.from_mapping(_scenario_dict(args))
        pred_obj, local_exp = explainer.explain_risk_local(req, model_id=args.model_id, top_k=5)
        std = standardize_explanation(local_exp, top_k=5, prediction_reference=pred_obj.to_dict())
        return _ok(
            "get_risk_explanation",
            {
                "prediction": pred_obj.to_dict(),
                "explanation": std.to_rag_summary(),
            },
            warnings=std.warnings_and_limitations,
        )
    except Exception as exc:
        return _error("get_risk_explanation", f"SHAP risk explanation failed: {exc}")


def _exec_get_historical_accidents(args: HistoricalAccidentsInput) -> Dict[str, Any]:
    if args.scope == "state":
        if not STATE_RISK_CSV.exists():
            return _unavailable("get_historical_accidents", f"State accident dataset missing at '{STATE_RISK_CSV}'.")
        df = pd.read_csv(STATE_RISK_CSV)
        state_col = df.columns[0]
        if args.location_name:
            sub = df[df[state_col].astype(str).str.contains(args.location_name.strip(), case=False, na=False)]
            if sub.empty:
                return _unavailable("get_historical_accidents", f"No MoRTH state record found matching '{args.location_name}'.")
            return _ok("get_historical_accidents", {"scope": "state", "source": "MoRTH 2024 State Road Accidents", "records": sub.head(args.top_n).to_dict(orient="records")})
        return _ok("get_historical_accidents", {"scope": "state", "source": "MoRTH 2024 State Road Accidents", "records": df.head(args.top_n).to_dict(orient="records")})

    if not CITY_RISK_CSV.exists():
        return _unavailable("get_historical_accidents", f"City macro risk profile missing at '{CITY_RISK_CSV}'.")
    df = pd.read_csv(CITY_RISK_CSV)
    cols = ["City", "accidents_2023", "accidents_2024", "fatalities_2024", "injuries_2024", "fatality_per_100_accidents_2024", "overspeeding_share_pct", "drunk_driving_share_pct", "relative_city_burden_index"]
    avail_cols = [c for c in cols if c in df.columns]
    if args.location_name:
        sub = df[df["City"].astype(str).str.contains(args.location_name.strip(), case=False, na=False)]
        if sub.empty:
            return _unavailable(
                "get_historical_accidents",
                f"No MoRTH 2024 Indian city record matching '{args.location_name}'. Only 50 major Indian cities are covered in the macro dataset.",
            )
        return _ok("get_historical_accidents", {"scope": "city", "source": "MoRTH 2024 Million-Plus Cities", "records": sub[avail_cols].to_dict(orient="records")})

    ranked = df.sort_values("fatalities_2024", ascending=False).head(args.top_n)
    return _ok("get_historical_accidents", {"scope": "city", "source": "MoRTH 2024 Million-Plus Cities (Top Ranked)", "records": ranked[avail_cols].to_dict(orient="records")})


def _exec_get_road_details(args: RoadDetailsInput) -> Dict[str, Any]:
    if not SENSOR_INVENTORY_CSV.exists():
        return _unavailable("get_road_details", f"Sensor metadata inventory missing at '{SENSOR_INVENTORY_CSV}'.")
    df = pd.read_csv(SENSOR_INVENTORY_CSV, dtype={"dataset_id": str, "sensor_id": str})
    sub = df[df["sensor_id"] == args.sensor_id.strip()]
    if args.dataset_id:
        sub = sub[sub["dataset_id"] == args.dataset_id]
    if sub.empty:
        return _unavailable(
            "get_road_details",
            f"No sensor_id='{args.sensor_id}' found in sensor_metadata_inventory.csv, and OSMnx road_network geometry is unavailable (A14-A16 blocked).",
        )
    row = sub.iloc[0].to_dict()
    # Replace NaN with None cleanly for strict JSON
    clean_row = {k: (None if pd.isna(v) else v) for k, v in row.items()}
    return _ok(
        "get_road_details",
        {
            "sensor_metadata": clean_row,
            "road_geometry_status": "UNAVAILABLE (0/532 sensors geocoded; OSMnx road_network blocked in A14-A16)",
        },
        warnings=["Sensor telemetry statistics are verified; latitude/longitude/road_id are Null because no sensor GPS coordinates exist."],
    )


def _exec_get_weather_conditions(args: WeatherConditionsInput) -> Dict[str, Any]:
    return _unavailable(
        "get_weather_conditions",
        f"Real weather observations unavailable for '{args.location}': ROADGUARD has no live or historical weather API/dataset integrated "
        "(Weather categories in the accident-risk model are synthetic Kaggle scenario inputs only).",
    )


_DEFAULT_KNOWLEDGE_RETRIEVER_CLS = KnowledgeRetriever
_SHARED_EMB: Optional[Any] = None
_SHARED_CHUNKS: Optional[Any] = None
_RETRIEVER_LOCK = threading.RLock()


def retrieve_guidelines_with_chunks(
    query: str,
    *,
    top_k: int = 4,
    category: Optional[str] = None,
) -> Tuple[Any, List[Any], Any]:
    """Thread-safe KnowledgeRetriever lookup caching ONNX/BM25 models & serializing local Qdrant access."""
    flt = MetadataFilter(categories=[category]) if category else None
    fetch_k = max(top_k * 2, 6)

    if KnowledgeRetriever is not _DEFAULT_KNOWLEDGE_RETRIEVER_CLS:
        with KnowledgeRetriever() as ret:
            hits = ret.retrieve_hybrid(query, top_k=fetch_k, metadata_filter=flt)
            emb_svc = getattr(ret, "embedding_service", None)
        bundle = select_context_chunks(hits, ContextSelectionConfig(max_chunks=top_k, max_context_chars=4200))
        cits = generate_citations(bundle.selected_chunks)
        return bundle, cits, emb_svc

    global _SHARED_EMB, _SHARED_CHUNKS
    from backend.app.rag.chunking import DEFAULT_CHUNKS_DIR, load_chunks
    from backend.app.rag.embeddings import EmbeddingService

    with _RETRIEVER_LOCK:
        if _SHARED_EMB is None:
            _SHARED_EMB = EmbeddingService()
        if _SHARED_CHUNKS is None:
            _SHARED_CHUNKS = load_chunks(DEFAULT_CHUNKS_DIR)
        with _DEFAULT_KNOWLEDGE_RETRIEVER_CLS(embedding_service=_SHARED_EMB, chunks=_SHARED_CHUNKS) as ret:
            hits = ret.retrieve_hybrid(query, top_k=fetch_k, metadata_filter=flt)
        emb_svc = _SHARED_EMB

    bundle = select_context_chunks(hits, ContextSelectionConfig(max_chunks=top_k, max_context_chars=4200))
    cits = generate_citations(bundle.selected_chunks)
    return bundle, cits, emb_svc


def _exec_search_safety_guidelines(args: SafetyGuidelinesInput) -> Dict[str, Any]:
    try:
        bundle, cits, _ = retrieve_guidelines_with_chunks(args.query, top_k=args.top_k, category=args.category)
        return _ok(
            "search_safety_guidelines",
            {
                "query": args.query,
                "total_hits": len(bundle.selected_chunks),
                "context_text": bundle.formatted_context,
                "citations": [c.to_dict() for c in cits],
            },
        )
    except Exception as exc:
        return _error("search_safety_guidelines", f"Knowledge retrieval failed: {exc}")


def _exec_compare_road_segments(args: CompareSegmentsInput) -> Dict[str, Any]:
    ids = [x.strip() for x in args.identifiers if x.strip()]
    if args.comparison_domain == "indian_cities":
        if not CITY_RISK_CSV.exists():
            return _unavailable("compare_road_segments", "City accident dataset unavailable.")
        df = pd.read_csv(CITY_RISK_CSV)
        matched = []
        missing = []
        for name in ids:
            sub = df[df["City"].astype(str).str.lower() == name.lower()]
            if sub.empty:
                missing.append(name)
            else:
                r = sub.iloc[0]
                matched.append({
                    "city": str(r["City"]),
                    "accidents_2024": int(r["accidents_2024"]),
                    "fatalities_2024": int(r["fatalities_2024"]),
                    "fatality_per_100_accidents_2024": float(r["fatality_per_100_accidents_2024"]),
                    "overspeeding_share_pct": float(r["overspeeding_share_pct"]),
                    "relative_city_burden_index": float(r["relative_city_burden_index"]),
                })
        if len(matched) < 2:
            return _unavailable("compare_road_segments", f"Need >=2 valid MoRTH cities to compare. Missing/unfound: {missing}.")
        return _ok("compare_road_segments", {"domain": "indian_cities", "compared": matched, "missing": missing})

    if not SENSOR_INVENTORY_CSV.exists():
        return _unavailable("compare_road_segments", "Sensor metadata inventory unavailable.")
    df = pd.read_csv(SENSOR_INVENTORY_CSV, dtype={"dataset_id": str, "sensor_id": str})
    if args.dataset_id:
        df = df[df["dataset_id"] == args.dataset_id]
    matched_s = []
    missing_s = []
    for sid in ids:
        sub = df[df["sensor_id"] == sid]
        if sub.empty:
            missing_s.append(sid)
        else:
            r = sub.iloc[0]
            matched_s.append({
                "sensor_id": str(r["sensor_id"]),
                "dataset_id": str(r["dataset_id"]),
                "mean_speed_nonzero_mph": round(float(r["mean_speed_nonzero"]), 3),
                "min_speed_mph": round(float(r["min_speed"]), 3),
                "max_speed_mph": round(float(r["max_speed"]), 3),
                "zero_reading_pct": round(float(r["zero_reading_pct"]), 3),
                "road_id": None,
            })
    if len(matched_s) < 2:
        return _unavailable("compare_road_segments", f"Need >=2 verified traffic sensor IDs to compare (0/532 sensors have road_id geometry). Missing: {missing_s}.")
    return _ok("compare_road_segments", {"domain": "traffic_sensors", "compared": matched_s, "missing": missing_s}, warnings=["Compared via sensor telemetry statistics; road_id/geometry is unmapped."])


def _exec_generate_risk_report(args: RiskReportInput) -> Dict[str, Any]:
    risk_res = _exec_get_accident_risk(args.scenario)
    if risk_res["status"] != "OK":
        return _error("generate_risk_report", f"Risk assessment step failed: {risk_res.get('error')}")
    exp_res = _exec_get_risk_explanation(args.scenario)
    city_ctx = None
    if args.city_reference:
        city_res = _exec_get_historical_accidents(HistoricalAccidentsInput(location_name=args.city_reference, scope="city", top_n=3))
        city_ctx = city_res
    guide_ctx = None
    if args.guideline_query:
        guide_ctx = _exec_search_safety_guidelines(SafetyGuidelinesInput(query=args.guideline_query, top_k=3))

    return _ok(
        "generate_risk_report",
        {
            "report_type": "scenario_risk_and_shap_report",
            "calibration_status": risk_res["data"]["calibration_status"],
            "risk_prediction": risk_res["data"],
            "shap_explanation": exp_res.get("data", {}).get("explanation") if exp_res["status"] == "OK" else None,
            "city_historical_context": city_ctx,
            "safety_guidelines_context": guide_ctx,
            "disclaimers": [
                "Scenario score is UNCALIBRATED relative propensity, not true crash probability.",
                "SHAP attributions do not establish real-world causality.",
            ],
        },
    )


# ==============================================================================
# TOOL DEFINITION REGISTRY (CLOSED ALLOWLIST)
# ==============================================================================


@dataclass(frozen=True)
class RegisteredTool:
    name: str
    description: str
    input_model: type[BaseModel]
    executor: Callable[[Any], Dict[str, Any]]

    def to_declaration(self) -> ToolDeclaration:
        return ToolDeclaration(
            name=self.name,
            description=self.description,
            parameters_json_schema=self.input_model.model_json_schema(),
        )


ROADGUARD_TOOLS: Dict[str, RegisteredTool] = {
    "get_traffic_forecast": RegisteredTool(
        name="get_traffic_forecast",
        description="Predict short-term traffic speed (mph) at 15m/30m/60m horizons using trained XGBoost (rejects blocked Graph WaveNet).",
        input_model=TrafficForecastInput,
        executor=_exec_get_traffic_forecast,
    ),
    "get_accident_risk": RegisteredTool(
        name="get_accident_risk",
        description="Compute uncalibrated relative accident-risk scenario score and tier across 12 standardized scenario features.",
        input_model=AccidentScenarioInput,
        executor=_exec_get_accident_risk,
    ),
    "get_risk_explanation": RegisteredTool(
        name="get_risk_explanation",
        description="Generate SHAP feature attribution summary explaining an accident-risk scenario prediction (non-causal).",
        input_model=AccidentScenarioInput,
        executor=_exec_get_risk_explanation,
    ),
    "get_historical_accidents": RegisteredTool(
        name="get_historical_accidents",
        description="Query MoRTH 2024 historical accident & fatality summaries across 50 Indian cities or Indian states.",
        input_model=HistoricalAccidentsInput,
        executor=_exec_get_historical_accidents,
    ),
    "get_road_details": RegisteredTool(
        name="get_road_details",
        description="Inspect verified traffic sensor metadata/telemetry stats (notes honestly where road geometry/coordinates are unmapped).",
        input_model=RoadDetailsInput,
        executor=_exec_get_road_details,
    ),
    "get_weather_conditions": RegisteredTool(
        name="get_weather_conditions",
        description="Check weather conditions for a location (returns explicit UNAVAILABLE status when no meteorological feed exists).",
        input_model=WeatherConditionsInput,
        executor=_exec_get_weather_conditions,
    ),
    "search_safety_guidelines": RegisteredTool(
        name="search_safety_guidelines",
        description="Hybrid search over ROADGUARD Qdrant knowledge base (MV Act 1988/2019, NHAI audit manual, WHO reports, research & model cards) with citations.",
        input_model=SafetyGuidelinesInput,
        executor=_exec_search_safety_guidelines,
    ),
    "compare_road_segments": RegisteredTool(
        name="compare_road_segments",
        description="Compare 2-5 verified traffic sensor IDs or MoRTH Indian cities using observed telemetry or crash burden metrics.",
        input_model=CompareSegmentsInput,
        executor=_exec_compare_road_segments,
    ),
    "generate_risk_report": RegisteredTool(
        name="generate_risk_report",
        description="Generate combined accident-risk scenario report with SHAP drivers, optional city historical context, and safety citations.",
        input_model=RiskReportInput,
        executor=_exec_generate_risk_report,
    ),
}


def get_tool_declarations() -> List[ToolDeclaration]:
    """Return provider-agnostic declarations for the 9 registered tools."""
    return [t.to_declaration() for t in ROADGUARD_TOOLS.values()]


def execute_validated_tool(tool_name: str, raw_arguments: Mapping[str, Any]) -> Dict[str, Any]:
    """Enforce allowlist + strict Pydantic validation prior to executing any ROADGUARD tool."""
    if not isinstance(tool_name, str) or tool_name not in ROADGUARD_TOOLS:
        return _error(
            str(tool_name),
            f"Unauthorized or unknown tool '{tool_name}'. Allowed tools: {sorted(ROADGUARD_TOOLS)}.",
        )
    if not isinstance(raw_arguments, Mapping):
        return _error(tool_name, f"Tool arguments must be a JSON object/mapping, got {type(raw_arguments).__name__}.")

    reg = ROADGUARD_TOOLS[tool_name]
    try:
        validated = reg.input_model.model_validate(dict(raw_arguments))
    except ValidationError as exc:
        return _error(tool_name, f"Invalid tool arguments for '{tool_name}': {exc}")

    try:
        return reg.executor(validated)
    except Exception as exc:
        return _error(tool_name, f"Unexpected execution error in '{tool_name}': {exc}")
