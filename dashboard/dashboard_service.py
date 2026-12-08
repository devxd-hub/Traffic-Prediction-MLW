"""Backend ML & evaluation integration helpers for the ROADGUARD Streamlit Dashboard.

Strictly reuses existing ROADGUARD modules (`backend/app/ml/*` and `training/ml_runner.py`)
without re-implementing training, preprocessing, inference, or metrics computation.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if "KERAS_HOME" not in os.environ:
    _keras_dir = Path(tempfile.gettempdir()) / "roadguard_keras"
    _keras_dir.mkdir(parents=True, exist_ok=True)
    os.environ["KERAS_HOME"] = str(_keras_dir)

from backend.app.data.preprocessing import ACCIDENT_PREDICTION_SCHEMA  # noqa: E402
from backend.app.ml.accident_risk.baseline_models import (  # noqa: E402
    extract_feature_matrix,
    load_validated_risk_splits,
)
from backend.app.ml.accident_risk.config import AccidentRiskConfig, TARGET_COLUMN  # noqa: E402
from backend.app.ml.accident_risk.inference import (  # noqa: E402
    AccidentRiskRequest,
    REQUIRED_RAW_INPUT_FIELDS,
    RiskInferenceError,
)
from backend.app.ml.anomaly.events import (  # noqa: E402
    AnomalyEventService,
    AnomalyEventValidationError,
    build_anomaly_event,
)
from backend.app.ml.anomaly.features import (  # noqa: E402
    ANOMALY_FEATURE_NAMES,
    AnomalyBaselineStats,
    build_anomaly_feature_slice,
)
from backend.app.ml.anomaly.models import (  # noqa: E402
    DEFAULT_ANOMALY_MODELS_DIR,
    score_observations_with_model,
)
from backend.app.ml.evaluation import (  # noqa: E402
    DEFAULT_EVALUATION_REPORTS_DIR,
    evaluate_regression,
)
from backend.app.ml.registry import ArtifactManager  # noqa: E402
from backend.app.ml.registry.model_cards import (  # noqa: E402
    BLOCKED_OR_EXCLUDED_CATALOGUE_MODELS,
    MODEL_CARD_ENTRIES,
)
from backend.app.ml.traffic.baselines import (  # noqa: E402
    fit_historical_mean,
    predict_persistence,
)
from backend.app.ml.traffic.forecasting_config import ForecastingConfig  # noqa: E402
from backend.app.ml.traffic.forecasting_data import (  # noqa: E402
    build_horizon_targets,
    load_prepared_splits,
)
from backend.app.ml.traffic.lstm_model import (  # noqa: E402
    DEFAULT_LSTM_MODELS_DIR,
    build_lstm_feature_grid,
    load_lstm_model,
    predict_lstm_on_grid,
)
from backend.app.ml.traffic.xgboost_model import (  # noqa: E402
    DEFAULT_XGBOOST_MODELS_DIR,
    build_feature_matrix_for_slice,
    load_xgboost_model,
    predict_on_feature_tensor,
)
from training.ml_runner import (  # noqa: E402
    CANONICAL_EVALUATION_JSON,
    RunnerError,
    _build_risk_engine,
    _compute_features_from_observation_window,
    _run_single_traffic_user_or_smoke,
    _sample_anomaly_payload,
    _sample_risk_payload,
    _sample_traffic_payload,
)


class DashboardDataError(RuntimeError):
    """Controlled exception surfaced cleanly in UI alerts and unit tests."""


# Map UI model slugs to evaluation report `model_name` entries
TRAFFIC_EVAL_NAME_MAP: Dict[str, str] = {
    "xgboost": "XGBoost",
    "lstm": "LSTM (Multi-Horizon)",
    "persistence": "Persistence",
    "historical_mean": "Historical Mean",
    "seasonal_naive": "Seasonal Naive (24h)",
}


def load_evaluation_report_safe(
    json_path: Path = CANONICAL_EVALUATION_JSON,
) -> Dict[str, Any]:
    """Safely load canonical Group A final evaluation JSON without crashing on missing files."""
    path = Path(json_path)
    if not path.exists():
        return {
            "available": False,
            "path": str(path),
            "error": f"Evaluation report JSON not found at '{path}'. Run `python -B training/run_unified_evaluation.py` to generate it.",
            "traffic_forecasting": [],
            "accident_risk": [],
            "anomaly_detection_unsupervised": [],
            "anomaly_controlled_synthetic_benchmark": {},
            "dataset_dimensions": {},
            "plots": {},
        }
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Root JSON payload must be an object.")
        return {
            "available": True,
            "path": str(path),
            "error": None,
            **data,
        }
    except Exception as exc:
        return {
            "available": False,
            "path": str(path),
            "error": f"Failed to read evaluation report '{path}': {exc}",
            "traffic_forecasting": [],
            "accident_risk": [],
            "anomaly_detection_unsupervised": [],
            "anomaly_controlled_synthetic_benchmark": {},
            "dataset_dimensions": {},
            "plots": {},
        }


def load_overview_summary(
    eval_json_path: Path = CANONICAL_EVALUATION_JSON,
    tracking_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build Page 1 dynamic model counts, inventory table rows, and dataset availability."""
    mgr = ArtifactManager() if tracking_dir is None else ArtifactManager(tracking_dir=tracking_dir)
    bundles = mgr.list_bundles()
    bundle_validation: Dict[str, Tuple[int, int]] = {}
    bundles_by_key: Dict[Tuple[str, str], List[Tuple[str, bool]]] = {}
    for b in bundles:
        valid = mgr.validate_bundle_record(b).valid
        bundles_by_key.setdefault((b.model_family, b.model_name), []).append((b.scope, valid))
        t_cur, v_cur = bundle_validation.get(b.model_family, (0, 0))
        bundle_validation[b.model_family] = (t_cur + 1, v_cur + (1 if valid else 0))

    eval_report = load_evaluation_report_safe(eval_json_path)
    last_eval_utc = eval_report.get("generated_at_utc") if eval_report.get("available") else None

    inventory_rows: List[Dict[str, Any]] = []
    for entry in MODEL_CARD_ENTRIES:
        fam = entry.model_family
        base_name = entry.model_name.split(" ")[0].lower()
        matched = bundles_by_key.get((fam, entry.model_name)) or bundles_by_key.get((fam, base_name), [])
        if matched:
            ok_cnt = sum(1 for _, ok in matched if ok)
            artifact_note = f"{ok_cnt}/{len(matched)} bundle(s) valid"
        elif entry.has_trained_binary:
            artifact_note = "Missing in ArtifactManager"
        else:
            artifact_note = "Non-parametric / stats-backed"

        if entry.inference_ready:
            inf_text = "Ready (API & Dashboard)"
        elif entry.has_trained_binary:
            inf_text = "Callable via Dashboard/CLI"
        else:
            inf_text = "Baseline Reference"

        inventory_rows.append({
            "Model Key": entry.model_key,
            "Model": entry.model_name,
            "Family": entry.model_family,
            "Task": f"{entry.task_id} ({entry.model_family.replace('_', ' ').title()})",
            "Status": entry.status,
            "Evaluation": "Evaluated (Held-Out)" if (entry.evaluated and eval_report.get("available")) else ("Card Only" if entry.evaluated else "Not Evaluated"),
            "Inference": inf_text,
            "Artifacts": artifact_note,
            "has_trained_binary": entry.has_trained_binary,
            "evaluated": entry.evaluated,
            "inference_ready": entry.inference_ready,
        })

    blocked_rows: List[Dict[str, str]] = [
        {
            "Model": name,
            "Status": "BLOCKED / EXCLUDED",
            "Reason": reason,
        }
        for name, reason in BLOCKED_OR_EXCLUDED_CATALOGUE_MODELS.items()
    ]

    f_cfg = ForecastingConfig()
    r_cfg = AccidentRiskConfig()
    dataset_status = [
        {
            "Dataset": "METR-LA (metr_la)",
            "Task": "Traffic Forecasting & Anomaly Detection",
            "Path": str(f_cfg.splits_dir / "metr_la_test.npz"),
            "Available": (f_cfg.splits_dir / "metr_la_test.npz").exists(),
            "Notes": "207 sensors, 5-min sampling, 0/207 sensors geocoded",
        },
        {
            "Dataset": "PEMS-BAY (pems_bay)",
            "Task": "Traffic Forecasting & Anomaly Detection",
            "Path": str(f_cfg.splits_dir / "pems_bay_test.npz"),
            "Available": (f_cfg.splits_dir / "pems_bay_test.npz").exists(),
            "Notes": "325 sensors, 5-min sampling, 0/325 sensors geocoded",
        },
        {
            "Dataset": "Accident Prediction India (Kaggle)",
            "Task": "Accident Risk Classification",
            "Path": str(r_cfg.processed_dir / "splits" / "test.parquet"),
            "Available": (r_cfg.processed_dir / "splits" / "test.parquet").exists(),
            "Notes": "784 clean rows (549 train / 117 val / 118 test), 59 model-ready features, uncalibrated",
        },
        {
            "Dataset": "Regional Road Network (OSMnx)",
            "Task": "Graph Forecasting (A14-A16 / A21)",
            "Path": str(r_cfg.road_network_dir),
            "Available": r_cfg.road_network_dir.exists(),
            "Notes": "BLOCKED: missing sensor GPS coordinates & OSMnx/GeoPandas",
        },
    ]

    total_valid_bundles = sum(1 for b in bundles if mgr.validate_bundle_record(b).valid)
    return {
        "counts": {
            "total_implemented": len(MODEL_CARD_ENTRIES),
            "total_trained": sum(1 for e in MODEL_CARD_ENTRIES if e.has_trained_binary),
            "total_primary_inference": sum(1 for e in MODEL_CARD_ENTRIES if e.inference_ready),
            "total_callable_in_dashboard": sum(1 for e in MODEL_CARD_ENTRIES if e.inference_ready or e.has_trained_binary),
            "total_evaluated": sum(1 for e in MODEL_CARD_ENTRIES if e.evaluated),
            "total_blocked_or_excluded": len(BLOCKED_OR_EXCLUDED_CATALOGUE_MODELS),
            "valid_artifact_bundles": total_valid_bundles,
            "total_artifact_bundles": len(bundles),
        },
        "last_evaluation_utc": last_eval_utc,
        "evaluation_report_available": bool(eval_report.get("available")),
        "evaluation_report_error": eval_report.get("error"),
        "inventory_rows": inventory_rows,
        "blocked_rows": blocked_rows,
        "dataset_status": dataset_status,
        "dataset_dimensions": eval_report.get("dataset_dimensions", {}),
    }


def get_traffic_eval_metrics(
    eval_report: Mapping[str, Any],
    dataset_id: str,
    model_id: str,
    horizon_minutes: int,
) -> Optional[Dict[str, Any]]:
    """Fetch exact reported MAE/RMSE/R2/MAPE metrics for a (dataset, model, horizon) tuple."""
    target_name = TRAFFIC_EVAL_NAME_MAP.get(model_id)
    if not target_name or not eval_report.get("available"):
        return None
    for rec in eval_report.get("traffic_forecasting", []):
        if (
            rec.get("dataset_reference") == dataset_id
            and rec.get("model_name") == target_name
            and int(rec.get("horizon_minutes") or 0) == int(horizon_minutes)
        ):
            return {
                "model_name": rec.get("model_name"),
                "model_version": rec.get("model_version"),
                **rec.get("metrics", {}),
                "baseline_comparison": rec.get("baseline_comparison"),
            }
    return None


def get_traffic_split_info(dataset_id: str) -> Dict[str, Any]:
    """Return available aligned test origins and sensor IDs for a traffic dataset."""
    cfg = ForecastingConfig()
    if dataset_id not in cfg.dataset_specs:
        raise DashboardDataError(f"Unsupported traffic dataset '{dataset_id}'.")
    try:
        panel, splits, _ = load_prepared_splits(dataset_id, cfg)
    except Exception as exc:
        raise DashboardDataError(f"Failed to load prepared splits for '{dataset_id}': {exc}") from exc
    warm_start = splits.val_end + (cfg.history_window_steps - 1)
    max_origins = splits.total_timestamps - warm_start
    return {
        "dataset_id": dataset_id,
        "max_origins": max_origins,
        "test_total_steps": splits.total_timestamps - splits.val_end,
        "num_sensors": len(panel.sensor_ids),
        "sensor_ids": list(panel.sensor_ids),
    }


def run_traffic_forecast_demo(
    *,
    dataset_id: str,
    model_id: str,
    horizon_minutes: int,
    mode: str = "held_out_test",
    test_index: int = 0,
    sensor_index: int = 0,
    window_len: int = 12,
    user_payload: Optional[Mapping[str, Any]] = None,
    models_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run genuine traffic forecasting via saved artifacts or return a clear blocker error."""
    if model_id == "graph_wavenet":
        raise DashboardDataError(
            "Graph WaveNet (A21) is BLOCKED / NOT IMPLEMENTED: 0/532 sensor GPS coordinates available, "
            "OSMnx road_network extraction is missing, and zero trained weights exist. "
            "Select `xgboost`, `lstm`, or `persistence`."
        )

    cfg = ForecastingConfig()
    if dataset_id not in cfg.dataset_specs:
        raise DashboardDataError(f"Unsupported dataset '{dataset_id}'.")
    if horizon_minutes not in cfg.horizons_minutes:
        raise DashboardDataError(f"Unsupported horizon '{horizon_minutes}'.")
    spec = cfg.dataset_specs[dataset_id]

    if mode in ("user_input", "demo_sample"):
        payload = dict(_sample_traffic_payload(dataset_id) if user_payload is None else user_payload)
        source_tag = "DEMONSTRATION_INPUT (REAL MODEL)" if mode == "demo_sample" else "NEW_USER_PREDICTION (REAL MODEL)"
        try:
            rec = _run_single_traffic_user_or_smoke(
                dataset=dataset_id,
                model_name=model_id,
                horizon=int(horizon_minutes),
                payload=payload,
                source_label=source_tag,
            )
        except RunnerError as exc:
            raise DashboardDataError(str(exc)) from exc
        obs_list = payload.get("historical_observations") or []
        hist_df = pd.DataFrame([
            {
                "timestamp": pd.Timestamp(o["timestamp"]),
                "observed_speed_mph": float(o["traffic_speed"]),
            }
            for o in obs_list
            if isinstance(o, Mapping) and o.get("traffic_speed") is not None
        ])
        return {
            "data_source": source_tag,
            "model_name": rec["model_name"],
            "model_version": rec["model_version"],
            "dataset_id": dataset_id,
            "sensor_id": rec["sensor_id"],
            "road_id": rec.get("road_id"),
            "horizon_minutes": int(horizon_minutes),
            "records": [rec],
            "history_df": hist_df,
            "slice_metrics": None,
        }

    # Held-out test split real observations
    try:
        panel, splits, _ = load_prepared_splits(dataset_id, cfg)
    except Exception as exc:
        raise DashboardDataError(f"Prepared traffic split unavailable for '{dataset_id}': {exc}") from exc

    warm_start = splits.val_end + (cfg.history_window_steps - 1)
    max_origins = splits.total_timestamps - warm_start
    if test_index < 0 or test_index >= max_origins:
        raise DashboardDataError(f"test_index={test_index} out of bounds [0, {max_origins - 1}].")
    if sensor_index < 0 or sensor_index >= len(panel.sensor_ids):
        raise DashboardDataError(f"sensor_index={sensor_index} out of bounds [0, {len(panel.sensor_ids) - 1}].")
    eff_len = max(1, min(int(window_len), max_origins - int(test_index)))

    origin_start = warm_start + int(test_index)
    origin_end = origin_start + eff_len
    speed_mat = panel.data[:, :, panel.speed_index]
    y_all, _ = build_horizon_targets(
        panel.timestamps,
        speed_mat,
        horizon_minutes=int(horizon_minutes),
        zero_is_missing=spec.zero_is_missing,
    )

    xgb_base = (Path(models_root) / "xgb") if models_root else DEFAULT_XGBOOST_MODELS_DIR
    lstm_base = (Path(models_root) / "lstm") if models_root else DEFAULT_LSTM_MODELS_DIR

    if model_id == "xgboost":
        xgb_dir = xgb_base / dataset_id
        ckpt_path = xgb_dir / f"xgb_horizon_{horizon_minutes}min.ubj"
        pre_path = xgb_dir / "preprocessing_metadata.json"
        if not ckpt_path.exists() or not pre_path.exists():
            raise DashboardDataError(f"Missing XGBoost model or preprocessing artifact in '{xgb_dir}'.")
        pre_meta = json.loads(pre_path.read_text(encoding="utf-8"))
        x_slice = build_feature_matrix_for_slice(
            panel, origin_start, origin_end, pre_meta["scaler_params"], spec.zero_is_missing
        )
        xgb_model = load_xgboost_model(ckpt_path)
        preds_mat = predict_on_feature_tensor(xgb_model, x_slice)
        model_ver = f"xgboost-3.4.1-{dataset_id}"
    elif model_id == "lstm":
        lstm_dir = lstm_base / dataset_id
        ckpt_path = lstm_dir / "lstm_multihorizon.keras"
        scale_path = lstm_dir / "scaling_parameters.json"
        if not ckpt_path.exists() or not scale_path.exists():
            raise DashboardDataError(f"Missing LSTM checkpoint or scaling artifact in '{lstm_dir}'.")
        l_meta = json.loads(scale_path.read_text(encoding="utf-8"))
        lstm_model = load_lstm_model(ckpt_path)
        win = cfg.history_window_steps
        f_grid = build_lstm_feature_grid(
            panel,
            origin_start - (win - 1),
            origin_end,
            l_meta["scaler_params"],
            np.asarray(l_meta["train_sensor_means"], dtype=np.float32),
            zero_is_missing=spec.zero_is_missing,
        )
        full_preds, _ = predict_lstm_on_grid(
            lstm_model, f_grid, history_window_steps=win, num_horizons=len(cfg.horizons_minutes)
        )
        preds_mat = full_preds[win - 1 :, :, cfg.horizons_minutes.index(int(horizon_minutes))]
        model_ver = f"keras-lstm-{dataset_id}-a20"
    elif model_id == "persistence":
        train_means = fit_historical_mean(speed_mat, train_end=splits.train_end, zero_is_missing=spec.zero_is_missing)
        preds_mat = predict_persistence(
            speed_mat,
            start_idx=origin_start,
            end_idx=origin_end,
            history_window_steps=cfg.history_window_steps,
            zero_is_missing=spec.zero_is_missing,
            fallback_means=train_means,
        )
        model_ver = "persistence-baseline-a18"
    else:
        raise DashboardDataError(f"Unsupported traffic model '{model_id}'.")

    sid = str(panel.sensor_ids[sensor_index])
    records: List[Dict[str, Any]] = []
    for off in range(eff_len):
        t_idx = origin_start + off
        pred_val = float(preds_mat[off, sensor_index])
        raw_true = float(y_all[t_idx, sensor_index])
        has_true = bool(np.isfinite(raw_true) and (raw_true > 0.0 if spec.zero_is_missing else raw_true >= 0.0))
        actual_val = round(raw_true, 4) if has_true else None
        signed_err = round(pred_val - raw_true, 4) if has_true else None
        abs_err = round(abs(pred_val - raw_true), 4) if has_true else None
        last_spd = float(speed_mat[t_idx, sensor_index])
        records.append({
            "origin_timestamp": pd.Timestamp(panel.timestamps[t_idx]),
            "forecast_timestamp": pd.Timestamp(panel.timestamps[t_idx]) + pd.Timedelta(minutes=int(horizon_minutes)),
            "sensor_id": sid,
            "last_observed_speed_mph": round(last_spd, 4) if np.isfinite(last_spd) else None,
            "predicted_speed_mph": round(pred_val, 4),
            "actual_target_speed_mph": actual_val,
            "signed_error_mph": signed_err,
            "abs_error_mph": abs_err,
        })

    slice_metrics: Optional[Dict[str, Any]] = None
    valid_pairs = [r for r in records if r["actual_target_speed_mph"] is not None]
    if valid_pairs:
        y_t = np.asarray([r["actual_target_speed_mph"] for r in valid_pairs], dtype=np.float64)
        y_p = np.asarray([r["predicted_speed_mph"] for r in valid_pairs], dtype=np.float64)
        slice_metrics = evaluate_regression(
            y_t,
            y_p,
            model_name=model_id,
            model_version=model_ver,
            dataset_reference=dataset_id,
            evaluation_split="dashboard_held_out_slice",
            horizon_minutes=int(horizon_minutes),
            zero_is_missing=spec.zero_is_missing,
        ).metrics

    return {
        "data_source": "HELD_OUT_TEST_SAMPLE",
        "model_name": model_id,
        "model_version": model_ver,
        "dataset_id": dataset_id,
        "sensor_id": sid,
        "road_id": None,
        "horizon_minutes": int(horizon_minutes),
        "records": records,
        "history_df": pd.DataFrame(),
        "slice_metrics": slice_metrics,
    }


def get_risk_schema_metadata() -> Dict[str, Any]:
    """Return allowed categories, numeric ranges, and default demo payload."""
    return {
        "required_fields": list(REQUIRED_RAW_INPUT_FIELDS),
        "categorical_options": {
            col: sorted(ACCIDENT_PREDICTION_SCHEMA.allowed_categories[col])
            for col in ("Weather", "Road_Type", "Time_of_Day", "Road_Condition", "Vehicle_Type", "Road_Light_Condition")
        },
        "numerical_ranges": {
            col: tuple(ACCIDENT_PREDICTION_SCHEMA.numerical_ranges[col])
            for col in ("Traffic_Density", "Speed_Limit", "Number_of_Vehicles", "Driver_Alcohol", "Driver_Age", "Driver_Experience")
        },
        "demo_sample": _sample_risk_payload(),
    }


def get_risk_test_split_count() -> int:
    _, _, te_df, _, _ = load_validated_risk_splits(AccidentRiskConfig())
    return int(len(te_df))


def run_accident_risk_demo(
    *,
    model_id: str,
    threshold: Optional[float] = None,
    mode: str = "scenario_input",
    scenario_payload: Optional[Mapping[str, Any]] = None,
    test_index: int = 0,
) -> Dict[str, Any]:
    """Execute genuine accident-risk prediction using saved A25/A26/A28 artifacts."""
    try:
        engine = _build_risk_engine(model_id, threshold)
    except (RunnerError, RiskInferenceError, FileNotFoundError) as exc:
        raise DashboardDataError(str(exc)) from exc
    except Exception as exc:
        raise DashboardDataError(f"Failed to load accident risk model '{model_id}': {exc}") from exc

    if mode == "held_out_test":
        try:
            _, _, te_df, feature_cols, _ = load_validated_risk_splits(AccidentRiskConfig())
        except Exception as exc:
            raise DashboardDataError(f"Failed to load accident risk test split: {exc}") from exc
        if test_index < 0 or test_index >= len(te_df):
            raise DashboardDataError(f"test_index={test_index} out of bounds [0, {len(te_df) - 1}].")
        row_df = te_df.iloc[[int(test_index)]]
        x_row = extract_feature_matrix(row_df, feature_cols)
        y_true = int(row_df[TARGET_COLUMN].iloc[0])
        art = engine.load()
        score = round(float(art.estimator.predict_proba(x_row)[0, 1]), 6)
        th = art.decision_threshold
        cutoffs = art.tertile_cutoffs
        tier = (
            "LOW_RELATIVE_RISK" if score < float(cutoffs["low_max_exclusive"])
            else "MODERATE_RELATIVE_RISK" if score < float(cutoffs["moderate_max_exclusive"])
            else "ELEVATED_RELATIVE_RISK"
        )
        return {
            "data_source": "HELD_OUT_TEST_SAMPLE",
            "model_name": art.model_name,
            "model_version": art.model_version,
            "predicted_class": int(score >= th),
            "actual_label": y_true,
            "relative_risk_score": score,
            "risk_category": tier,
            "decision_threshold": th,
            "calibration_status": art.calibration_status,
            "target_definition": "accident_risk_label (statistical relative scenario estimate, NOT calibrated probability)",
            "warnings": [
                "Statistical estimate only: relative propensity score inside Kaggle scenario distribution (NOT_CALIBRATED).",
                "Not a definitive real-world safety assessment; lacks road/GPS coordinates.",
            ],
            "row_index": int(test_index),
        }

    payload = dict(_sample_risk_payload() if scenario_payload is None else scenario_payload)
    source_tag = "DEMONSTRATION_INPUT (REAL MODEL)" if mode == "demo_sample" else "NEW_USER_PREDICTION (REAL MODEL)"
    try:
        req = AccidentRiskRequest.from_mapping(payload)
        pred = engine.predict(req)
    except RiskInferenceError as exc:
        raise DashboardDataError(str(exc)) from exc
    out = pred.to_dict()
    out["data_source"] = source_tag
    out["actual_label"] = None
    return out


def run_anomaly_detection_demo(
    *,
    dataset_id: str,
    model_id: str,
    mode: str = "held_out_test",
    test_index: int = 0,
    sensor_index: int = 0,
    window_steps: int = 36,
    user_payload: Optional[Mapping[str, Any]] = None,
    models_dir: Path = DEFAULT_ANOMALY_MODELS_DIR,
) -> Dict[str, Any]:
    """Run anomaly detection on held-out telemetry or user observation window."""
    if model_id not in ("isolation_forest", "conditional_z_baseline", "autoencoder", "local_outlier_factor"):
        raise DashboardDataError(f"Unsupported anomaly model '{model_id}'.")

    cfg = ForecastingConfig()
    if dataset_id not in cfg.dataset_specs:
        raise DashboardDataError(f"Unsupported anomaly dataset '{dataset_id}'.")
    spec = cfg.dataset_specs[dataset_id]
    eval_report = load_evaluation_report_safe()

    if mode in ("user_input", "demo_sample"):
        source_tag = "DEMONSTRATION_INPUT (REAL MODEL)" if mode == "demo_sample" else "NEW_USER_PREDICTION (REAL MODEL)"
        raw = dict(_sample_anomaly_payload(dataset_id) if user_payload is None else user_payload)
        sid = str(raw.get("sensor_id", "")).strip()
        if not sid:
            raise DashboardDataError("Input payload requires non-empty 'sensor_id'.")
        stats_path = Path(models_dir) / dataset_id / "baseline_stats.npz"
        if not stats_path.exists():
            raise DashboardDataError(f"Missing baseline_stats.npz at '{stats_path}'.")
        stats = AnomalyBaselineStats.from_npz(str(stats_path))

        events_dicts: List[Dict[str, Any]] = []
        if "observations" in raw and isinstance(raw["observations"], Sequence):
            obs = raw["observations"]
            if len(obs) < 3:
                raise DashboardDataError("Time-series mode requires at least 3 sequential observations.")
            # Score sliding cumulative prefixes starting from index 2 so user sees the full window timeline
            for end_k in range(3, len(obs) + 1):
                try:
                    feat_mat, obs_spd, exp_spd, clean_chg, last_ts = _compute_features_from_observation_window(
                        dataset=dataset_id,
                        sensor_id=sid,
                        observations=obs[:end_k],
                        stats=stats,
                        zero_is_outage=spec.zero_is_missing,
                    )
                except RunnerError as exc:
                    raise DashboardDataError(str(exc)) from exc
                events_dicts.extend(_score_sequence_events(
                    dataset_id=dataset_id,
                    model_id=model_id,
                    feature_matrix=None if obs_spd <= 0.0 else feat_mat,
                    sensor_ids=[sid],
                    timestamps=[last_ts],
                    observed_speeds_mph=[obs_spd],
                    expected_speeds=[exp_spd],
                    clean_changes=[clean_chg],
                    eval_report=eval_report,
                    models_dir=models_dir,
                ))
        else:
            raise DashboardDataError("Custom anomaly payload must provide an 'observations' list of {timestamp, traffic_speed}.")

        return _summarize_anomaly_timeline(events_dicts, source_tag, dataset_id, model_id, sid)

    # Held-out telemetry window
    try:
        panel, splits, _ = load_prepared_splits(dataset_id, cfg)
    except Exception as exc:
        raise DashboardDataError(f"Failed to load telemetry splits for '{dataset_id}': {exc}") from exc

    test_len = splits.total_timestamps - splits.val_end
    if test_index < 0 or test_index >= test_len:
        raise DashboardDataError(f"test_index={test_index} out of bounds [0, {test_len - 1}].")
    if sensor_index < 0 or sensor_index >= len(panel.sensor_ids):
        raise DashboardDataError(f"sensor_index={sensor_index} out of bounds [0, {len(panel.sensor_ids) - 1}].")
    eff_w = max(1, min(int(window_steps), test_len - int(test_index)))

    stats_path = Path(models_dir) / dataset_id / "baseline_stats.npz"
    if not stats_path.exists():
        raise DashboardDataError(f"Missing baseline_stats.npz at '{stats_path}'.")
    stats = AnomalyBaselineStats.from_npz(str(stats_path))

    abs_start = splits.val_end + int(test_index)
    abs_end = abs_start + eff_w
    feat_slice, mask_slice, clean_trans = build_anomaly_feature_slice(
        panel, abs_start, abs_end, stats, spec.sampling_interval_minutes, spec.zero_is_missing
    )
    sid = str(panel.sensor_ids[sensor_index])
    feat_seq = feat_slice[:, sensor_index, :]
    ts_seq = [pd.Timestamp(t) for t in panel.timestamps[abs_start:abs_end]]
    spd_seq = [float(x) for x in panel.data[abs_start:abs_end, sensor_index, panel.speed_index]]
    chg_seq = [
        float((feat_slice[k, sensor_index, 1] * stats.raw_stds[1]) + stats.raw_means[1]) if clean_trans[k, sensor_index] else None
        for k in range(eff_w)
    ]

    events_dicts = _score_sequence_events(
        dataset_id=dataset_id,
        model_id=model_id,
        feature_matrix=feat_seq,
        sensor_ids=[sid] * eff_w,
        timestamps=ts_seq,
        observed_speeds_mph=spd_seq,
        expected_speeds=None,
        clean_changes=chg_seq,
        eval_report=eval_report,
        models_dir=models_dir,
    )
    return _summarize_anomaly_timeline(events_dicts, "HELD_OUT_TEST_SAMPLE", dataset_id, model_id, sid)


def _score_sequence_events(
    *,
    dataset_id: str,
    model_id: str,
    feature_matrix: Optional[np.ndarray],
    sensor_ids: Sequence[str],
    timestamps: Sequence[pd.Timestamp],
    observed_speeds_mph: Sequence[float],
    expected_speeds: Optional[Sequence[Optional[float]]],
    clean_changes: Sequence[Optional[float]],
    eval_report: Mapping[str, Any],
    models_dir: Path,
) -> List[Dict[str, Any]]:
    if model_id == "conditional_z_baseline":
        th_cond = 4.8613 if dataset_id == "metr_la" else 4.1128
        for r in eval_report.get("anomaly_detection_unsupervised", []):
            if r.get("dataset_reference") == dataset_id and r.get("model_name") == "conditional_z_baseline":
                th_cond = float(r["metrics"]["selected_threshold"])
                break
        out: List[Dict[str, Any]] = []
        for idx in range(len(sensor_ids)):
            spd = observed_speeds_mph[idx]
            is_out = spd is None or float(spd) <= 0.0
            sc = None if (is_out or feature_matrix is None) else float(score_observations_with_model("conditional_z_baseline", None, feature_matrix[idx : idx + 1])[0])
            ev = build_anomaly_event(
                dataset_id=dataset_id,
                sensor_id=sensor_ids[idx],
                timestamp=timestamps[idx],
                anomaly_score=sc,
                detection_threshold=th_cond,
                model_name="conditional_z_baseline",
                model_version="A30.1.0-conditional_z_baseline",
                observed_speed_mph=spd,
                expected_baseline_speed_mph=expected_speeds[idx] if expected_speeds else None,
                clean_speed_change_mph=clean_changes[idx],
                threshold_method="train_p99",
                score_definition="Max normalized downward conditional & rolling Z-score",
            )
            out.append(ev.to_dict())
        return out

    try:
        svc = AnomalyEventService(dataset_id=dataset_id, model_id=model_id, models_dir=models_dir)
        evs = svc.score_and_format_events(
            feature_matrix=feature_matrix,
            sensor_ids=sensor_ids,
            timestamps=timestamps,
            observed_speeds_mph=observed_speeds_mph,
            expected_baseline_speeds_mph=expected_speeds,
            clean_speed_changes_mph=clean_changes,
        )
        return [e.to_dict() for e in evs]
    except (FileNotFoundError, AnomalyEventValidationError) as exc:
        raise DashboardDataError(str(exc)) from exc
    except Exception as exc:
        raise DashboardDataError(f"Anomaly scoring failed for '{model_id}' on '{dataset_id}': {exc}") from exc


def _summarize_anomaly_timeline(
    events_dicts: Sequence[Mapping[str, Any]],
    source_tag: str,
    dataset_id: str,
    model_id: str,
    sensor_id: str,
) -> Dict[str, Any]:
    rows = []
    for e in events_dicts:
        obs = e["traffic_observation"]
        st = e["detection_status"]
        rows.append({
            "timestamp": pd.Timestamp(e["timestamp"]),
            "sensor_id": e["sensor_id"],
            "speed_mph": obs["traffic_speed_mph"],
            "anomaly_score": e["anomaly_score"],
            "threshold": e["detection_threshold"],
            "status": st,
            "is_flagged": st in ("STATISTICAL_ANOMALY", "POSSIBLE_TRAFFIC_DISRUPTION"),
            "is_outage": st == "SENSOR_OUTAGE_EXCLUDED",
        })
    df = pd.DataFrame(rows)
    valid_df = df[~df["is_outage"]]
    anom_count = int(valid_df["is_flagged"].sum()) if len(valid_df) else 0
    valid_count = int(len(valid_df))
    anom_pct = round((anom_count / valid_count * 100.0), 2) if valid_count > 0 else 0.0
    return {
        "data_source": source_tag,
        "dataset_id": dataset_id,
        "model_id": model_id,
        "model_version": events_dicts[-1]["model_version"] if events_dicts else f"A30.1.0-{model_id}",
        "sensor_id": sensor_id,
        "total_steps": len(df),
        "valid_steps": valid_count,
        "outage_steps": int(df["is_outage"].sum()),
        "anomaly_count": anom_count,
        "anomaly_proportion_pct": anom_pct,
        "threshold": float(events_dicts[-1]["detection_threshold"]) if events_dicts else None,
        "latest_event": dict(events_dicts[-1]) if events_dicts else {},
        "timeline_df": df,
    }
