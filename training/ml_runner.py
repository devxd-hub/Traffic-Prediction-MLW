"""Unified Local ML CLI Runner for ROADGUARD.

Runs independent local model inspection, inference, anomaly detection,
evaluation, and readiness checks without starting FastAPI, Postgres/Redis,
RAG services, or the Next.js frontend.

Entry point:
    python -B -m training.ml_runner <command> [options]
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure TensorFlow/Keras has a writable cache directory in sandboxed or read-only setups.
if "KERAS_HOME" not in os.environ:
    _keras_tmp = Path(tempfile.gettempdir()) / "roadguard_keras"
    _keras_tmp.mkdir(parents=True, exist_ok=True)
    os.environ["KERAS_HOME"] = str(_keras_tmp)

from backend.app.ml.accident_risk.baseline_models import (  # noqa: E402
    extract_feature_matrix,
    load_trained_risk_model,
    load_validated_risk_splits,
)
from backend.app.ml.accident_risk.config import AccidentRiskConfig, TARGET_COLUMN  # noqa: E402
from backend.app.ml.accident_risk.inference import (  # noqa: E402
    AccidentRiskEngine,
    AccidentRiskRequest,
    LoadedRiskArtifacts,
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
    load_anomaly_model_bundle,
    score_observations_with_model,
)
from backend.app.ml.evaluation import (  # noqa: E402
    DEFAULT_EVALUATION_REPORTS_DIR,
    EvaluationRecord,
    evaluate_anomaly_unsupervised,
    evaluate_classification,
    evaluate_multi_horizon_regression,
    evaluate_regression,
    serialize_evaluation_reports,
)
from backend.app.ml.registry import ArtifactManager  # noqa: E402
from backend.app.ml.registry.model_cards import (  # noqa: E402
    BLOCKED_OR_EXCLUDED_CATALOGUE_MODELS,
    MODEL_CARD_ENTRIES,
)
from backend.app.ml.traffic.baselines import (  # noqa: E402
    fit_historical_mean,
    predict_historical_mean,
    predict_persistence,
)
from backend.app.ml.traffic.forecasting_config import ForecastingConfig  # noqa: E402
from backend.app.ml.traffic.forecasting_data import (  # noqa: E402
    DatasetPanel,
    build_horizon_targets,
    load_prepared_splits,
)
from backend.app.ml.traffic.inference import (  # noqa: E402
    ForecastInferenceError,
    ForecastRequest,
    TrafficForecastEngine,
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

DEFAULT_RUNNER_REPORTS_DIR = PROJECT_ROOT / "reports" / "ml" / "runner"
CANONICAL_EVALUATION_JSON = DEFAULT_EVALUATION_REPORTS_DIR / "final_evaluation_results.json"


class RunnerError(RuntimeError):
    """Controlled CLI error mapped cleanly to non-zero process exit codes."""


# ==============================================================================
# FORMATTING & SERIALIZATION HELPERS
# ==============================================================================


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    str_headers = [str(h) for h in headers]
    str_rows = [["" if v is None else str(v) for v in row] for row in rows]
    widths = [len(h) for h in str_headers]
    for row in str_rows:
        for i, cell in enumerate(row):
            if i < len(widths):
                widths[i] = max(widths[i], len(cell))
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    hdr_line = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(str_headers)) + " |"
    lines = [sep, hdr_line, sep]
    for row in str_rows:
        padded = [
            (row[i] if i < len(row) else "").ljust(widths[i])
            for i in range(len(str_headers))
        ]
        lines.append("| " + " | ".join(padded) + " |")
    lines.append(sep)
    return "\n".join(lines)


def _flatten_dict(d: Mapping[str, Any], prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, Mapping):
            out.update(_flatten_dict(v, key))
        elif isinstance(v, (list, tuple)):
            out[key] = json.dumps(v)
        else:
            out[key] = v
    return out


def _save_outputs(
    payload: Mapping[str, Any],
    *,
    command_name: str,
    output_json: Optional[str] = None,
    output_csv: Optional[str] = None,
    save_default: bool = False,
    csv_rows: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, str]:
    saved: Dict[str, str] = {}
    ts_slug = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    json_path: Optional[Path] = Path(output_json) if output_json else None
    if save_default and json_path is None:
        json_path = DEFAULT_RUNNER_REPORTS_DIR / f"{command_name}_{ts_slug}.json"
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        saved["json"] = str(json_path)

    csv_path: Optional[Path] = Path(output_csv) if output_csv else None
    if save_default and csv_path is None and csv_rows is not None:
        csv_path = DEFAULT_RUNNER_REPORTS_DIR / f"{command_name}_{ts_slug}.csv"
    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        rows_to_write = list(csv_rows) if csv_rows is not None else [_flatten_dict(payload)]
        flat_rows = [_flatten_dict(r) for r in rows_to_write]
        pd.DataFrame(flat_rows).to_csv(csv_path, index=False)
        saved["csv"] = str(csv_path)

    return saved


def _read_json_file(path_str: str) -> Any:
    path = Path(path_str)
    if not path.exists():
        raise RunnerError(f"Input JSON file does not exist: '{path}'.")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RunnerError(f"Failed to parse input JSON '{path}': {exc}") from exc


def _load_saved_evaluation_map() -> Dict[str, Any]:
    if not CANONICAL_EVALUATION_JSON.exists():
        return {}
    try:
        return json.loads(CANONICAL_EVALUATION_JSON.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _check_package_status(dist_name: str, import_name: Optional[str] = None) -> Tuple[bool, Optional[str]]:
    mod = import_name or dist_name
    spec = importlib.util.find_spec(mod)
    if spec is None:
        return False, None
    try:
        return True, importlib.metadata.version(dist_name)
    except Exception:
        return True, "installed"


# ==============================================================================
# SAMPLE INPUT PAYLOADS (DOCUMENTED USER SCHEMAS)
# ==============================================================================


def _sample_traffic_payload(dataset: str = "metr_la") -> Dict[str, Any]:
    base_ts = pd.Timestamp("2012-06-10 08:00:00") if dataset == "metr_la" else pd.Timestamp("2017-06-10 08:00:00")
    sensor_id = "773869" if dataset == "metr_la" else "400001"
    speeds = [64.5, 64.2, 63.8, 63.5, 63.1, 62.9, 62.5, 62.3, 62.0, 61.8, 61.6, 61.4]
    obs = [
        {
            "timestamp": (base_ts + pd.Timedelta(minutes=5 * i)).isoformat(),
            "traffic_speed": spd,
        }
        for i, spd in enumerate(speeds)
    ]
    return {
        "dataset_id": dataset,
        "sensor_id": sensor_id,
        "historical_observations": obs,
    }


def _sample_risk_payload() -> Dict[str, Any]:
    return {
        "Weather": "Rainy",
        "Road_Type": "Highway",
        "Time_of_Day": "Evening",
        "Traffic_Density": 2.0,
        "Speed_Limit": 80.0,
        "Number_of_Vehicles": 4.0,
        "Driver_Alcohol": 0.0,
        "Road_Condition": "Wet",
        "Vehicle_Type": "Car",
        "Driver_Age": 28.0,
        "Driver_Experience": 5.0,
        "Road_Light_Condition": "Artificial Light",
    }


def _sample_anomaly_payload(dataset: str = "metr_la") -> Dict[str, Any]:
    base_ts = pd.Timestamp("2012-06-10 08:00:00") if dataset == "metr_la" else pd.Timestamp("2017-06-10 08:00:00")
    sensor_id = "773869" if dataset == "metr_la" else "400001"
    # Synthetic window ending in an abrupt -25 mph slowdown after steady free-flow
    speeds = [65.0, 64.8, 65.1, 64.9, 65.2, 64.7, 65.0, 64.6, 64.8, 64.5, 64.4, 39.2]
    return {
        "dataset_id": dataset,
        "sensor_id": sensor_id,
        "observations": [
            {
                "timestamp": (base_ts + pd.Timedelta(minutes=5 * i)).isoformat(),
                "traffic_speed": spd,
            }
            for i, spd in enumerate(speeds)
        ],
    }


# ==============================================================================
# COMMAND 1: LIST
# ==============================================================================


def _cmd_list(args: argparse.Namespace) -> int:
    mgr = ArtifactManager()
    bundles_by_key: Dict[Tuple[str, str, str], Tuple[Any, bool]] = {}
    for b in mgr.list_bundles():
        rep = mgr.validate_bundle_record(b)
        bundles_by_key[(b.model_family, b.model_name, b.scope)] = (b, rep.valid)

    saved_eval = _load_saved_evaluation_map()
    eval_present = bool(saved_eval)

    rows: List[List[str]] = []
    structured: List[Dict[str, Any]] = []
    family_filter = args.family

    for entry in MODEL_CARD_ENTRIES:
        fam = entry.model_family
        if family_filter != "all" and fam != family_filter:
            continue
        m_key = entry.model_key

        matched_bundles = [
            (k, v)
            for k, v in bundles_by_key.items()
            if k[0] == fam and k[1] == entry.model_name.split(" ")[0].lower()
        ]
        # Direct match by model_name for exact keys (e.g. logistic_regression, random_forest, isolation_forest)
        if not matched_bundles:
            matched_bundles = [
                (k, v)
                for k, v in bundles_by_key.items()
                if k[0] == fam and (k[1] == entry.model_name or k[1] in m_key)
            ]

        if m_key == "traffic_baselines":
            train_st = "Non-parametric (analytical)"
            art_st = "reports/traffic_forecasting/baseline_results.json"
            eval_st = "Evaluated (A18 & Final Eval)" if eval_present else "Evaluated (A18)"
            inf_st = "Available (Persistence CLI)"
        elif m_key == "conditional_z_baseline":
            train_st = "Train-calibrated baseline"
            art_st = "Valid (uses baseline_stats.npz)"
            eval_st = "Evaluated (Held-Out Test)" if eval_present else "Evaluated (A30)"
            inf_st = "Available (CLI)"
        elif matched_bundles:
            all_valid = all(rep_ok for _, (_, rep_ok) in matched_bundles)
            scopes = ", ".join(k[2] for k, _ in matched_bundles)
            train_st = "Trained"
            art_st = f"Valid ({len(matched_bundles)} bundle(s): {scopes})" if all_valid else "Corrupt/Incomplete"
            eval_st = f"Evaluated ({entry.task_id} & Final Eval)" if eval_present else f"Evaluated ({entry.task_id})"
            if entry.inference_ready:
                inf_st = "Primary CLI / API"
            elif fam == "traffic_forecasting":
                inf_st = "Research Checkpoint (CLI)"
            else:
                inf_st = "Comparator (CLI)"
        else:
            train_st = "Trained" if entry.has_trained_binary else "Non-parametric"
            art_st = f"Configured ({len(entry.artifact_paths)} path(s))"
            eval_st = "Evaluated" if entry.evaluated else "Not evaluated"
            inf_st = "Ready" if entry.inference_ready else "Comparator only"

        note = f"Status={entry.status} (Task {entry.task_id})"
        if fam == "accident_risk":
            note += "; NOT_CALIBRATED"
        elif fam == "anomaly_detection":
            note += "; Unsupervised (0 crash labels)"

        rows.append([m_key, fam, entry.model_name, train_st, art_st, eval_st, inf_st, note])
        structured.append({
            "model_key": m_key,
            "family": fam,
            "model_name": entry.model_name,
            "task_id": entry.task_id,
            "version": entry.version,
            "status": entry.status,
            "training_status": train_st,
            "artifact_status": art_st,
            "evaluation_status": eval_st,
            "inference_status": inf_st,
            "notes": note,
        })

    # Explicitly list blocked / excluded models (including Graph WaveNet)
    blocked_family_map = {
        "Graph WaveNet": "traffic_forecasting",
        "DCRNN": "traffic_forecasting",
        "STGCN": "traffic_forecasting",
        "LightGBM": "accident_risk",
        "CatBoost": "accident_risk",
        "LSTM Autoencoder": "anomaly_detection",
    }
    for b_name, b_reason in BLOCKED_OR_EXCLUDED_CATALOGUE_MODELS.items():
        fam = blocked_family_map.get(b_name, "other")
        if family_filter != "all" and fam != family_filter:
            continue
        rows.append([
            b_name.lower().replace(" ", "_"),
            fam,
            b_name,
            "NOT TRAINED / BLOCKED",
            "ZERO ARTIFACTS",
            "SKIPPED",
            "UNAVAILABLE",
            b_reason,
        ])
        structured.append({
            "model_key": b_name.lower().replace(" ", "_"),
            "family": fam,
            "model_name": b_name,
            "task_id": "N/A",
            "version": "N/A",
            "status": "blocked_or_excluded",
            "training_status": "NOT TRAINED / BLOCKED",
            "artifact_status": "ZERO ARTIFACTS",
            "evaluation_status": "SKIPPED",
            "inference_status": "UNAVAILABLE",
            "notes": b_reason,
        })

    print("=== ROADGUARD ML MODEL INVENTORY ===")
    print(_format_table(
        ["Key", "Family", "Model", "Training Status", "Artifact Status", "Evaluation Status", "Inference", "Notes"],
        rows,
    ))
    valid_cnt = sum(1 for _, (_, ok) in bundles_by_key.items() if ok)
    print(f"\nTotal catalogue entries listed: {len(rows)} | ArtifactManager binary bundles valid: {valid_cnt}/{len(bundles_by_key)}")

    saved = _save_outputs(
        {"generated_at_utc": _utc_now_iso(), "family_filter": family_filter, "models": structured},
        command_name="list",
        output_json=args.output_json,
        output_csv=args.output_csv,
        save_default=args.save,
        csv_rows=structured,
    )
    if saved:
        print(f"Saved list output: {saved}")
    return 0


# ==============================================================================
# COMMAND 2: PREDICT-TRAFFIC
# ==============================================================================


def _cmd_predict_traffic(args: argparse.Namespace) -> int:
    if args.print_sample_input:
        print(json.dumps(_sample_traffic_payload(args.dataset), indent=2))
        return 0

    if args.model == "graph_wavenet":
        raise RunnerError(
            "Model 'graph_wavenet' is BLOCKED / NOT IMPLEMENTED (A21): "
            "0/532 METR-LA and PEMS-BAY sensors are geocoded, OSMnx road_network extraction is missing, "
            "and zero Graph WaveNet checkpoints exist. Use '--model xgboost' (primary), '--model lstm', or '--model persistence'."
        )

    dataset = args.dataset
    horizon = int(args.horizon)
    cfg = ForecastingConfig()
    if dataset not in cfg.dataset_specs:
        raise RunnerError(f"Unsupported traffic dataset '{dataset}'. Choose from: {sorted(cfg.dataset_specs)}.")
    if horizon not in cfg.horizons_minutes:
        raise RunnerError(f"Unsupported horizon '{horizon}'. Choose from: {list(cfg.horizons_minutes)}.")

    spec = cfg.dataset_specs[dataset]
    slice_len = int(args.test_slice_len)
    if slice_len < 1:
        raise RunnerError("--test-slice-len must be >= 1.")

    records: List[Dict[str, Any]] = []
    source_label: str

    if args.input_json:
        source_label = "REAL_MODEL_USER_INPUT"
        raw_payload = _read_json_file(args.input_json)
        if not isinstance(raw_payload, Mapping):
            raise RunnerError("Traffic input JSON must be a JSON object matching the ForecastRequest schema.")
        if "dataset_id" in raw_payload and raw_payload["dataset_id"] != dataset:
            raise RunnerError(
                f"Input JSON dataset_id='{raw_payload['dataset_id']}' does not match --dataset '{dataset}'."
            )
        if slice_len > 1:
            raise RunnerError("--test-slice-len cannot be used with --input-json.")

        records.append(_run_single_traffic_user_or_smoke(
            dataset=dataset,
            model_name=args.model,
            horizon=horizon,
            payload=raw_payload,
            source_label=source_label,
        ))
    elif args.smoke:
        source_label = "SYNTHETIC_SMOKE_TEST"
        smoke_payload = _sample_traffic_payload(dataset)
        records.append(_run_single_traffic_user_or_smoke(
            dataset=dataset,
            model_name=args.model,
            horizon=horizon,
            payload=smoke_payload,
            source_label=source_label,
        ))
    else:
        # Held-out test split real observations
        source_label = "HELD_OUT_TEST_SAMPLE"
        test_idx = int(args.test_index)
        sensor_idx = int(args.sensor_index)
        panel, splits, _ = load_prepared_splits(dataset, cfg)
        warm_start = splits.val_end + (cfg.history_window_steps - 1)
        max_origins = splits.total_timestamps - warm_start
        if test_idx < 0 or test_idx >= max_origins:
            raise RunnerError(
                f"--test-index {test_idx} out of bounds for {dataset} aligned test split [0, {max_origins - 1}]."
            )
        if test_idx + slice_len > max_origins:
            raise RunnerError(
                f"Requested slice [{test_idx}, {test_idx + slice_len}) exceeds {dataset} aligned test origins ({max_origins})."
            )
        if sensor_idx < 0 or sensor_idx >= len(panel.sensor_ids):
            raise RunnerError(
                f"--sensor-index {sensor_idx} out of bounds for {dataset} sensors [0, {len(panel.sensor_ids) - 1}]."
            )

        origin_start = warm_start + test_idx
        origin_end = origin_start + slice_len
        speed_mat = panel.data[:, :, panel.speed_index]
        y_all, _ = build_horizon_targets(
            panel.timestamps,
            speed_mat,
            horizon_minutes=horizon,
            zero_is_missing=spec.zero_is_missing,
        )

        # Preload chosen model once for slice efficiency
        if args.model == "xgboost":
            xgb_dir = DEFAULT_XGBOOST_MODELS_DIR / dataset
            if not xgb_dir.exists():
                raise RunnerError(f"XGBoost artifacts missing at '{xgb_dir}'.")
            pre_meta = json.loads((xgb_dir / "preprocessing_metadata.json").read_text(encoding="utf-8"))
            x_slice = build_feature_matrix_for_slice(
                panel, origin_start, origin_end, pre_meta["scaler_params"], spec.zero_is_missing
            )
            xgb_model_path = xgb_dir / f"xgb_horizon_{horizon}min.ubj"
            if not xgb_model_path.exists():
                raise RunnerError(f"XGBoost checkpoint missing at '{xgb_model_path}'.")
            xgb_model = load_xgboost_model(xgb_model_path)
            preds_mat = predict_on_feature_tensor(xgb_model, x_slice)
            model_ver = f"xgboost-3.4.1-{dataset}"
        elif args.model == "lstm":
            lstm_dir = DEFAULT_LSTM_MODELS_DIR / dataset
            ckpt_path = lstm_dir / "lstm_multihorizon.keras"
            if not ckpt_path.exists():
                raise RunnerError(f"LSTM checkpoint missing at '{ckpt_path}'.")
            l_meta = json.loads((lstm_dir / "scaling_parameters.json").read_text(encoding="utf-8"))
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
            h_idx = cfg.horizons_minutes.index(horizon)
            preds_mat = full_preds[win - 1 :, :, h_idx]
            model_ver = f"keras-lstm-{dataset}-a20"
        elif args.model == "persistence":
            train_means = fit_historical_mean(speed_mat, train_end=splits.train_end, zero_is_missing=spec.zero_is_missing)
            preds_mat = predict_persistence(
                speed_mat,
                start_idx=origin_start,
                end_idx=origin_end,
                history_window_steps=cfg.history_window_steps,
                zero_is_missing=spec.zero_is_missing,
                fallback_means=train_means,
            )
            model_ver = "persistence-last-valid-v1"
        else:
            raise RunnerError(f"Unsupported traffic model '{args.model}'.")

        sid = panel.sensor_ids[sensor_idx]
        for off in range(slice_len):
            t_idx = origin_start + off
            hist_vals = speed_mat[t_idx - cfg.history_window_steps + 1 : t_idx + 1, sensor_idx]
            valid_hist = hist_vals[np.isfinite(hist_vals) & ((hist_vals > 0) if spec.zero_is_missing else (hist_vals >= 0))]
            pred_val = float(preds_mat[off, sensor_idx])
            raw_true = float(y_all[t_idx, sensor_idx])
            has_true = bool(np.isfinite(raw_true) and (raw_true > 0.0 if spec.zero_is_missing else raw_true >= 0.0))
            actual_val = round(raw_true, 4) if has_true else None
            abs_err = round(abs(pred_val - raw_true), 4) if has_true else None
            last_spd = float(hist_vals[-1]) if np.isfinite(hist_vals[-1]) else None

            records.append({
                "data_source": source_label,
                "dataset_id": dataset,
                "sensor_id": str(sid),
                "sensor_index": sensor_idx,
                "road_id": None,
                "origin_timestamp": pd.Timestamp(panel.timestamps[t_idx]).isoformat(),
                "forecast_timestamp": (pd.Timestamp(panel.timestamps[t_idx]) + pd.Timedelta(minutes=horizon)).isoformat(),
                "horizon_minutes": horizon,
                "model_name": args.model,
                "model_version": model_ver,
                "history_steps": cfg.history_window_steps,
                "last_observed_speed_mph": round(last_spd, 4) if last_spd is not None else None,
                "history_valid_mean_mph": round(float(np.mean(valid_hist)), 4) if valid_hist.size else None,
                "predicted_speed_mph": round(pred_val, 4),
                "actual_target_speed_mph": actual_val,
                "abs_error_mph": abs_err,
            })

    # Optional slice metrics when held-out targets exist
    slice_metrics: Optional[Dict[str, Any]] = None
    valid_pairs = [r for r in records if r.get("actual_target_speed_mph") is not None]
    if valid_pairs:
        y_t = np.asarray([r["actual_target_speed_mph"] for r in valid_pairs], dtype=np.float64)
        y_p = np.asarray([r["predicted_speed_mph"] for r in valid_pairs], dtype=np.float64)
        slice_metrics = evaluate_regression(
            y_t,
            y_p,
            model_name=args.model,
            model_version=records[0]["model_version"],
            dataset_reference=dataset,
            evaluation_split="held_out_test_cli_slice",
            horizon_minutes=horizon,
            zero_is_missing=spec.zero_is_missing,
        ).metrics

    print(f"=== TRAFFIC FORECAST PREDICTION [{source_label}] ===")
    tbl_rows = [
        [
            r["dataset_id"],
            r["sensor_id"],
            r["origin_timestamp"],
            f"{r['horizon_minutes']}m",
            r["model_name"],
            r["last_observed_speed_mph"],
            r["predicted_speed_mph"],
            r.get("actual_target_speed_mph") if r.get("actual_target_speed_mph") is not None else "N/A",
            r.get("abs_error_mph") if r.get("abs_error_mph") is not None else "N/A",
        ]
        for r in records[:20]
    ]
    print(_format_table(
        ["Dataset", "Sensor", "Origin Timestamp", "Horizon", "Model", "Last Spd", "Pred Spd", "Actual Spd", "Abs Err"],
        tbl_rows,
    ))
    if len(records) > 20:
        print(f"... ({len(records) - 20} additional rows omitted from terminal table; use --output-json / --output-csv to export all)")
    print(f"Model version: {records[0]['model_version']} | Road mapping: None (0/532 geocoded)")
    if slice_metrics is not None and len(valid_pairs) >= 1:
        print(
            f"Held-out Slice Metrics (n_valid={len(valid_pairs)}): "
            f"MAE={slice_metrics['mae']:.4f} mph | RMSE={slice_metrics['rmse']:.4f} mph | "
            f"MAPE={slice_metrics.get('mape_pct', 'N/A')}%"
        )

    payload = {
        "generated_at_utc": _utc_now_iso(),
        "data_source": source_label,
        "count": len(records),
        "predictions": records,
        "slice_metrics": slice_metrics,
    }
    saved = _save_outputs(
        payload,
        command_name="predict_traffic",
        output_json=args.output_json,
        output_csv=args.output_csv,
        save_default=args.save,
        csv_rows=records,
    )
    if saved:
        print(f"Saved traffic predictions: {saved}")
    return 0


def _run_single_traffic_user_or_smoke(
    *,
    dataset: str,
    model_name: str,
    horizon: int,
    payload: Mapping[str, Any],
    source_label: str,
) -> Dict[str, Any]:
    if model_name == "xgboost":
        engine = TrafficForecastEngine(supported_horizons=(15, 30, 60))
        req = ForecastRequest(
            dataset_id=dataset,
            sensor_id=str(payload.get("sensor_id", "")),
            forecast_horizon_minutes=horizon,
            timestamp=payload.get("timestamp"),
            historical_observations=payload.get("historical_observations"),
            engineered_features=payload.get("engineered_features"),
            engineered_feature_order=payload.get("engineered_feature_order"),
            features_are_scaled=bool(payload.get("features_are_scaled", False)),
            sensor_index=payload.get("sensor_index"),
            road_id=payload.get("road_id"),
        )
        try:
            pred = engine.predict(req)
        except ForecastInferenceError as exc:
            raise RunnerError(str(exc)) from exc
        obs_list = payload.get("historical_observations") or []
        speeds = [float(o["traffic_speed"]) for o in obs_list if isinstance(o, Mapping) and o.get("traffic_speed") is not None]
        return {
            "data_source": source_label,
            "dataset_id": pred.dataset_id,
            "sensor_id": pred.sensor_id,
            "road_id": pred.road_id,
            "origin_timestamp": pred.input_timestamp,
            "forecast_timestamp": pred.forecast_timestamp,
            "horizon_minutes": pred.forecast_horizon_minutes,
            "model_name": pred.model_name,
            "model_version": pred.model_version,
            "history_steps": len(obs_list),
            "last_observed_speed_mph": round(speeds[-1], 4) if speeds else None,
            "history_valid_mean_mph": round(float(np.mean(speeds)), 4) if speeds else None,
            "predicted_speed_mph": round(pred.predicted_value, 4),
            "actual_target_speed_mph": None,
            "abs_error_mph": None,
        }

    if model_name == "persistence":
        obs_list = payload.get("historical_observations")
        if not isinstance(obs_list, Sequence) or len(obs_list) < 1:
            raise RunnerError("Persistence prediction requires non-empty 'historical_observations'.")
        valid_speeds = [
            float(o["traffic_speed"])
            for o in obs_list
            if isinstance(o, Mapping) and o.get("traffic_speed") is not None and float(o["traffic_speed"]) > 0.0
        ]
        if not valid_speeds:
            raise RunnerError("Persistence prediction found zero valid positive speeds in 'historical_observations'.")
        last_ts = pd.Timestamp(obs_list[-1]["timestamp"])
        pred_val = valid_speeds[-1]
        return {
            "data_source": source_label,
            "dataset_id": dataset,
            "sensor_id": str(payload.get("sensor_id", "")),
            "road_id": None,
            "origin_timestamp": last_ts.isoformat(),
            "forecast_timestamp": (last_ts + pd.Timedelta(minutes=horizon)).isoformat(),
            "horizon_minutes": horizon,
            "model_name": "persistence",
            "model_version": "persistence-last-valid-v1",
            "history_steps": len(obs_list),
            "last_observed_speed_mph": round(pred_val, 4),
            "history_valid_mean_mph": round(float(np.mean(valid_speeds)), 4),
            "predicted_speed_mph": round(pred_val, 4),
            "actual_target_speed_mph": None,
            "abs_error_mph": None,
        }

    if model_name == "lstm":
        raise RunnerError(
            "Single-sensor user JSON inference is supported for '--model xgboost' (primary) and '--model persistence'. "
            "LSTM requires panel-wide tensor grid alignment; use '--model lstm' without --input-json (i.e. held-out test index) to evaluate LSTM."
        )

    raise RunnerError(f"Unsupported traffic model '{model_name}'.")


# ==============================================================================
# COMMAND 3: PREDICT-RISK
# ==============================================================================


def _build_risk_engine(model_id: str, threshold: Optional[float]) -> AccidentRiskEngine:
    if model_id not in ("logistic_regression", "random_forest", "xgboost"):
        raise RunnerError(
            f"Unsupported accident risk model '{model_id}'. Choose from: logistic_regression, random_forest, xgboost."
        )
    # Reuse AccidentRiskEngine preprocessing/validation identically across all A26 comparators.
    engine = AccidentRiskEngine(
        model_id="logistic_regression" if model_id == "xgboost" else model_id,
        decision_threshold_override=threshold,
        allow_missing_feature_values=False,
    )
    art = engine.load()
    if model_id == "xgboost":
        xgb_bundle = load_trained_risk_model("xgboost")
        engine._artifacts = LoadedRiskArtifacts(
            model_name="xgboost",
            model_version=xgb_bundle.model_version,
            estimator=xgb_bundle.estimator,
            feature_schema=art.feature_schema,
            transformer=art.transformer,
            train_imputation_medians=art.train_imputation_medians,
            decision_threshold=float(threshold) if threshold is not None else 0.50,
            tertile_cutoffs=art.tertile_cutoffs,
            calibration_status=art.calibration_status,
            artifact_paths={**art.artifact_paths, "model": str(xgb_bundle.artifact_path)},
        )
    return engine


def _collect_risk_cli_payload(args: argparse.Namespace) -> Optional[Dict[str, Any]]:
    cli_map = {
        "Weather": args.weather,
        "Road_Type": args.road_type,
        "Time_of_Day": args.time_of_day,
        "Traffic_Density": args.traffic_density,
        "Speed_Limit": args.speed_limit,
        "Number_of_Vehicles": args.number_of_vehicles,
        "Driver_Alcohol": args.driver_alcohol,
        "Road_Condition": args.road_condition,
        "Vehicle_Type": args.vehicle_type,
        "Driver_Age": args.driver_age,
        "Driver_Experience": args.driver_experience,
        "Road_Light_Condition": args.road_light_condition,
    }
    provided = {k: v for k, v in cli_map.items() if v is not None}
    if not provided:
        return None
    missing = [f for f in REQUIRED_RAW_INPUT_FIELDS if f not in provided]
    if missing:
        raise RunnerError(
            f"Partial CLI risk flags provided; never inventing missing values. Missing required fields: {missing}."
        )
    return provided


def _cmd_predict_risk(args: argparse.Namespace) -> int:
    if args.print_sample_input:
        print(json.dumps({
            "required_fields": list(REQUIRED_RAW_INPUT_FIELDS),
            "sample_input": _sample_risk_payload(),
        }, indent=2))
        return 0

    if args.threshold is not None and (args.threshold <= 0.0 or args.threshold >= 1.0):
        raise RunnerError("--threshold must be strictly between 0.0 and 1.0.")

    cli_payload = _collect_risk_cli_payload(args)
    if args.input_json and cli_payload is not None:
        raise RunnerError("Provide either --input-json OR CLI feature flags, not both.")

    engine = _build_risk_engine(args.model, args.threshold)
    source_label: str
    results: List[Dict[str, Any]] = []

    if args.input_json or cli_payload is not None or args.smoke:
        if args.input_json:
            source_label = "REAL_MODEL_USER_INPUT"
            raw_obj = _read_json_file(args.input_json)
            items = raw_obj if isinstance(raw_obj, list) else [raw_obj]
        elif cli_payload is not None:
            source_label = "REAL_MODEL_USER_INPUT"
            items = [cli_payload]
        else:
            source_label = "SYNTHETIC_SMOKE_TEST"
            items = [_sample_risk_payload()]

        try:
            preds = engine.predict_batch([AccidentRiskRequest.from_mapping(x) for x in items])
        except RiskInferenceError as exc:
            raise RunnerError(str(exc)) from exc

        for idx, p in enumerate(preds):
            d = p.to_dict()
            d["data_source"] = source_label
            d["row_index"] = idx
            d["actual_label"] = None
            results.append(d)
    else:
        # Held-out test row prediction on processed test.parquet
        source_label = "HELD_OUT_TEST_SAMPLE"
        r_cfg = AccidentRiskConfig()
        _, _, te_df, feature_cols, _ = load_validated_risk_splits(r_cfg)
        idx = int(args.test_index)
        if idx < 0 or idx >= len(te_df):
            raise RunnerError(f"--test-index {idx} out of bounds for accident-risk test split [0, {len(te_df) - 1}].")
        row_df = te_df.iloc[[idx]]
        x_row = extract_feature_matrix(row_df, feature_cols)
        y_true = int(row_df[TARGET_COLUMN].iloc[0])

        art = engine.load()
        score = float(art.estimator.predict_proba(x_row)[0, 1])
        s_rounded = round(score, 6)
        pred_cls = int(s_rounded >= art.decision_threshold)
        cutoffs = art.tertile_cutoffs
        tier = (
            "LOW_RELATIVE_RISK" if s_rounded < float(cutoffs["low_max_exclusive"])
            else "MODERATE_RELATIVE_RISK" if s_rounded < float(cutoffs["moderate_max_exclusive"])
            else "ELEVATED_RELATIVE_RISK"
        )
        results.append({
            "data_source": source_label,
            "row_index": idx,
            "predicted_class": pred_cls,
            "actual_label": y_true,
            "relative_risk_score": s_rounded,
            "risk_category": tier,
            "decision_threshold": art.decision_threshold,
            "model_name": art.model_name,
            "model_version": art.model_version,
            "calibration_status": art.calibration_status,
            "warnings": [
                "relative_risk_score is NOT calibrated probability (A27 decision: NOT_CALIBRATED).",
                "Trained on synthetic Kaggle road-scenario data; geographical/road binding unavailable.",
            ],
        })

    print(f"=== ACCIDENT RISK PREDICTION [{source_label}] ===")
    tbl_rows = [
        [
            r.get("row_index", 0),
            r["model_name"],
            r["model_version"],
            r["predicted_class"],
            r.get("actual_label", "N/A") if r.get("actual_label") is not None else "N/A",
            f"{r['relative_risk_score']:.4f}",
            r["risk_category"],
            f"{r['decision_threshold']:.2f}",
            r["calibration_status"],
        ]
        for r in results
    ]
    print(_format_table(
        ["Row", "Model", "Version", "Pred Class", "Actual", "Rel Score", "Risk Category", "Threshold", "Calibration"],
        tbl_rows,
    ))
    if results and results[0].get("warnings"):
        print("\nWarnings:")
        for w in results[0]["warnings"]:
            print(f"  - {w}")

    payload = {
        "generated_at_utc": _utc_now_iso(),
        "data_source": source_label,
        "predictions": results,
    }
    saved = _save_outputs(
        payload,
        command_name="predict_risk",
        output_json=args.output_json,
        output_csv=args.output_csv,
        save_default=args.save,
        csv_rows=results,
    )
    if saved:
        print(f"Saved accident risk predictions: {saved}")
    return 0


# ==============================================================================
# COMMAND 4: DETECT-ANOMALY
# ==============================================================================


def _compute_features_from_observation_window(
    *,
    dataset: str,
    sensor_id: str,
    observations: Sequence[Mapping[str, Any]],
    stats: AnomalyBaselineStats,
    zero_is_outage: bool = True,
) -> Tuple[np.ndarray, float, Optional[float], Optional[float], pd.Timestamp]:
    """Compute exact 10 standardized anomaly features for the final step of a contiguous speed sequence."""
    if sensor_id not in stats.sensor_ids:
        raise RunnerError(
            f"Unknown sensor_id '{sensor_id}' for {dataset}; cannot look up trained AnomalyBaselineStats."
        )
    if len(observations) < 3:
        raise RunnerError("Observation sequence requires at least 3 sequential readings to compute speed changes & rolling stats.")

    s_idx = stats.sensor_ids.index(sensor_id)
    timestamps = pd.to_datetime([o["timestamp"] for o in observations])
    if not timestamps.is_monotonic_increasing:
        raise RunnerError("Observations timestamps must be strictly increasing.")
    speeds = np.asarray([float(o["traffic_speed"]) for o in observations], dtype=np.float32)

    last_speed = float(speeds[-1])
    last_ts = pd.Timestamp(timestamps[-1])
    last_hour = int(last_ts.hour)
    last_wknd = int(last_ts.dayofweek >= 5)

    exp_med = float(stats.sensor_hour_median[s_idx, last_hour, last_wknd])
    exp_mad = float(stats.sensor_hour_mad[s_idx, last_hour, last_wknd])
    if not np.isfinite(exp_med) or exp_med <= 0.0:
        exp_med = float(stats.sensor_median[s_idx])
    if not np.isfinite(exp_mad) or exp_mad <= 1.5:
        exp_mad = 1.5

    if zero_is_outage and last_speed <= 0.0:
        return np.zeros((1, len(ANOMALY_FEATURE_NAMES)), dtype=np.float32), last_speed, exp_med, None, last_ts

    # Previous clean speeds for transition and rolling local window (up to 12 prior valid steps)
    prev_speed = float(speeds[-2])
    prev2_speed = float(speeds[-3])
    clean_chg = (last_speed - prev_speed) if (last_speed > 0 and prev_speed > 0) else 0.0
    prev_chg = (prev_speed - prev2_speed) if (prev_speed > 0 and prev2_speed > 0) else 0.0

    # Prior rolling statistics exclude the shock/current step cleanly when >= 4 steps exist, matching panel window
    hist_window = speeds[-13:-1] if len(speeds) > 3 else speeds[:-1]
    hist_valid = hist_window[np.isfinite(hist_window) & (hist_window > 0.0)]
    rmean = float(np.mean(hist_valid)) if hist_valid.size else exp_med
    rstd = float(np.std(hist_valid)) if hist_valid.size >= 2 else exp_mad
    rstd_safe = max(rstd, 1.5)

    local_z = (last_speed - rmean) / rstd_safe
    cond_z = (last_speed - exp_med) / exp_mad
    h_angle = 2.0 * np.pi * (last_ts.hour + last_ts.minute / 60.0) / 24.0
    is_rush = 1.0 if ((not last_wknd) and (7 <= last_hour <= 9 or 16 <= last_hour <= 19)) else 0.0

    raw_vec = np.asarray([
        last_speed,
        clean_chg,
        local_z,
        cond_z,
        rstd if np.isfinite(rstd) else 0.0,
        prev_chg,
        float(np.sin(h_angle)),
        float(np.cos(h_angle)),
        float(last_wknd),
        is_rush,
    ], dtype=np.float64)
    scaled = ((raw_vec - stats.raw_means) / np.where(stats.raw_stds > 1e-8, stats.raw_stds, 1.0)).astype(np.float32)
    return scaled.reshape(1, -1), last_speed, exp_med, clean_chg, last_ts


def _cmd_detect_anomaly(args: argparse.Namespace) -> int:
    if args.print_sample_input:
        print(json.dumps({
            "mode_1_time_series_window": _sample_anomaly_payload(args.dataset),
            "mode_2_precomputed_10d_vector": {
                "dataset_id": args.dataset,
                "sensor_id": "773869" if args.dataset == "metr_la" else "400001",
                "timestamp": "2012-06-10T08:55:00",
                "observed_speed_mph": 39.2,
                "feature_names": list(ANOMALY_FEATURE_NAMES),
                "feature_vector": [0.0] * len(ANOMALY_FEATURE_NAMES),
            },
        }, indent=2))
        return 0

    dataset = args.dataset
    model_id = args.model
    cfg = ForecastingConfig()
    if dataset not in cfg.dataset_specs:
        raise RunnerError(f"Unsupported anomaly dataset '{dataset}'. Choose from: {sorted(cfg.dataset_specs)}.")
    if model_id not in ("isolation_forest", "conditional_z_baseline", "autoencoder", "local_outlier_factor"):
        raise RunnerError(
            f"Unsupported anomaly model '{model_id}'. Choose from: isolation_forest, conditional_z_baseline, autoencoder, local_outlier_factor."
        )

    events_dicts: List[Dict[str, Any]] = []
    source_label: str

    if args.input_json or args.smoke:
        source_label = "REAL_MODEL_USER_INPUT" if args.input_json else "SYNTHETIC_SMOKE_TEST"
        raw = _read_json_file(args.input_json) if args.input_json else _sample_anomaly_payload(dataset)
        if not isinstance(raw, Mapping):
            raise RunnerError("Anomaly input JSON must be a JSON object.")
        if "dataset_id" in raw and raw["dataset_id"] != dataset:
            raise RunnerError(f"Input JSON dataset_id='{raw['dataset_id']}' does not match --dataset '{dataset}'.")

        sid = str(raw.get("sensor_id", "")).strip()
        if not sid:
            raise RunnerError("Anomaly input JSON requires non-empty 'sensor_id'.")

        # Load trained AnomalyBaselineStats
        stats_path = PROJECT_ROOT / "models" / "anomaly" / dataset / "baseline_stats.npz"
        if not stats_path.exists():
            raise RunnerError(f"Missing baseline_stats.npz at '{stats_path}'.")
        stats = AnomalyBaselineStats.from_npz(str(stats_path))

        if "observations" in raw:
            obs = raw["observations"]
            if not isinstance(obs, Sequence):
                raise RunnerError("'observations' must be a list of {timestamp, traffic_speed} objects.")
            feat_mat, obs_spd, exp_spd, clean_chg, last_ts = _compute_features_from_observation_window(
                dataset=dataset,
                sensor_id=sid,
                observations=obs,
                stats=stats,
                zero_is_outage=cfg.dataset_specs[dataset].zero_is_missing,
            )
            ts_val = last_ts
        elif "observed_speed_mph" in raw and "timestamp" in raw:
            obs_spd = float(raw["observed_speed_mph"])
            ts_val = pd.Timestamp(raw["timestamp"])
            exp_spd = None
            clean_chg = None
            if obs_spd <= 0.0:
                feat_mat = None
            else:
                fvec = raw.get("feature_vector")
                if not isinstance(fvec, Sequence) or len(fvec) != len(ANOMALY_FEATURE_NAMES):
                    raise RunnerError(
                        f"Non-outage JSON requires 'observations' sequence OR 'feature_vector' of length {len(ANOMALY_FEATURE_NAMES)}."
                    )
                feat_mat = np.asarray([float(v) for v in fvec], dtype=np.float32).reshape(1, -1)
        else:
            raise RunnerError("Anomaly input JSON must provide either 'observations' or ('timestamp', 'observed_speed_mph', 'feature_vector').")

        if model_id == "conditional_z_baseline":
            eval_json = _load_saved_evaluation_map()
            th_cond = 2.65  # conservative fallback only if report missing
            for r in eval_json.get("anomaly_detection_unsupervised", []):
                if r.get("dataset_reference") == dataset and r.get("model_name") == "conditional_z_baseline":
                    th_cond = float(r["metrics"]["selected_threshold"])
                    break
            score_val = None if (obs_spd <= 0.0 or feat_mat is None) else float(score_observations_with_model("conditional_z_baseline", None, feat_mat)[0])
            ev = build_anomaly_event(
                dataset_id=dataset,
                sensor_id=sid,
                timestamp=ts_val,
                anomaly_score=score_val,
                detection_threshold=th_cond,
                model_name="conditional_z_baseline",
                model_version="A30.1.0-conditional_z_baseline",
                observed_speed_mph=obs_spd,
                expected_baseline_speed_mph=exp_spd,
                clean_speed_change_mph=clean_chg,
                threshold_method="train_p99",
                score_definition="Max normalized downward conditional & rolling Z-score",
            )
            d = ev.to_dict()
            d["data_source"] = source_label
            events_dicts.append(d)
        else:
            svc = AnomalyEventService(dataset_id=dataset, model_id=model_id)
            try:
                evs = svc.score_and_format_events(
                    feature_matrix=feat_mat,
                    sensor_ids=[sid],
                    timestamps=[ts_val],
                    observed_speeds_mph=[obs_spd],
                    expected_baseline_speeds_mph=[exp_spd],
                    clean_speed_changes_mph=[clean_chg],
                )
            except AnomalyEventValidationError as exc:
                raise RunnerError(str(exc)) from exc
            for ev in evs:
                d = ev.to_dict()
                d["data_source"] = source_label
                events_dicts.append(d)
    else:
        # Held-out test observation(s) from real test split
        source_label = "HELD_OUT_TEST_SAMPLE"
        spec = cfg.dataset_specs[dataset]
        panel, splits, _ = load_prepared_splits(dataset, cfg)
        test_len = splits.total_timestamps - splits.val_end
        t_idx = int(args.test_index)
        s_idx = int(args.sensor_index)
        w_steps = int(args.window_steps)
        if w_steps < 1:
            raise RunnerError("--window-steps must be >= 1.")
        if t_idx < 0 or t_idx + w_steps > test_len:
            raise RunnerError(f"--test-index {t_idx} (+window {w_steps}) out of bounds for {dataset} test split [0, {test_len - 1}].")
        if s_idx < 0 or s_idx >= len(panel.sensor_ids):
            raise RunnerError(f"--sensor-index {s_idx} out of bounds for {dataset} sensors [0, {len(panel.sensor_ids) - 1}].")

        stats_path = PROJECT_ROOT / "models" / "anomaly" / dataset / "baseline_stats.npz"
        stats = AnomalyBaselineStats.from_npz(str(stats_path))
        abs_start = splits.val_end + t_idx
        abs_end = abs_start + w_steps
        feat_slice, mask_slice, clean_trans = build_anomaly_feature_slice(
            panel, abs_start, abs_end, stats, spec.sampling_interval_minutes, spec.zero_is_missing
        )
        sid = str(panel.sensor_ids[s_idx])
        feat_seq = feat_slice[:, s_idx, :]  # (w_steps, 10)
        ts_seq = [pd.Timestamp(t) for t in panel.timestamps[abs_start:abs_end]]
        spd_seq = [float(x) for x in panel.data[abs_start:abs_end, s_idx, panel.speed_index]]
        chg_seq = [
            float((feat_slice[k, s_idx, 1] * stats.raw_stds[1]) + stats.raw_means[1]) if clean_trans[k, s_idx] else None
            for k in range(w_steps)
        ]

        if model_id == "conditional_z_baseline":
            feat_tr, mask_tr, _ = build_anomaly_feature_slice(
                panel, 0, splits.train_end, stats, spec.sampling_interval_minutes, spec.zero_is_missing
            )
            th_cond = float(np.quantile(score_observations_with_model("conditional_z_baseline", None, feat_tr[mask_tr]), 0.99))
            for k in range(w_steps):
                sc_val = float(score_observations_with_model("conditional_z_baseline", None, feat_seq[k : k + 1])[0]) if mask_slice[k, s_idx] else None
                ev = build_anomaly_event(
                    dataset_id=dataset,
                    sensor_id=sid,
                    timestamp=ts_seq[k],
                    anomaly_score=sc_val,
                    detection_threshold=th_cond,
                    model_name="conditional_z_baseline",
                    model_version="A30.1.0-conditional_z_baseline",
                    observed_speed_mph=spd_seq[k],
                    clean_speed_change_mph=chg_seq[k],
                )
                d = ev.to_dict()
                d["data_source"] = source_label
                events_dicts.append(d)
        else:
            svc = AnomalyEventService(dataset_id=dataset, model_id=model_id)
            evs = svc.score_and_format_events(
                feature_matrix=feat_seq,
                sensor_ids=[sid] * w_steps,
                timestamps=ts_seq,
                observed_speeds_mph=spd_seq,
                clean_speed_changes_mph=chg_seq,
            )
            for ev in evs:
                d = ev.to_dict()
                d["data_source"] = source_label
                events_dicts.append(d)

    print(f"=== TRAFFIC ANOMALY DETECTION [{source_label}] ===")
    tbl_rows = [
        [
            e["dataset_id"],
            e["sensor_id"],
            e["timestamp"],
            e["traffic_observation"]["traffic_speed_mph"],
            e["model_name"],
            f"{e['anomaly_score']:.4f}" if e["anomaly_score"] is not None else "None (outage)",
            f"{e['detection_threshold']:.4f}",
            e["detection_status"],
        ]
        for e in events_dicts
    ]
    print(_format_table(
        ["Dataset", "Sensor", "Timestamp", "Speed (mph)", "Model", "Score", "Threshold", "Status"],
        tbl_rows,
    ))
    print(f"Model version: {events_dicts[0]['model_version']} | Road mapping: None (0/532 geocoded)")

    payload = {
        "generated_at_utc": _utc_now_iso(),
        "data_source": source_label,
        "count": len(events_dicts),
        "events": events_dicts,
    }
    saved = _save_outputs(
        payload,
        command_name="detect_anomaly",
        output_json=args.output_json,
        output_csv=args.output_csv,
        save_default=args.save,
        csv_rows=events_dicts,
    )
    if saved:
        print(f"Saved anomaly detection outputs: {saved}")
    return 0


# ==============================================================================
# COMMAND 5: EVALUATE
# ==============================================================================


def _cmd_evaluate(args: argparse.Namespace) -> int:
    scope = args.scope
    out_dir = Path(args.out_dir) if args.out_dir else (DEFAULT_RUNNER_REPORTS_DIR / "evaluation")

    if args.show_saved:
        saved_eval = _load_saved_evaluation_map()
        if not saved_eval:
            raise RunnerError(
                f"Historical evaluation report not found at '{CANONICAL_EVALUATION_JSON}'. "
                "Run 'python -B -m training.ml_runner evaluate --scope all' first."
            )
        print("=== HISTORICAL SAVED EVALUATION METRICS (READ-ONLY CACHE) ===")
        print(f"Source JSON: {CANONICAL_EVALUATION_JSON} (generated_at={saved_eval.get('generated_at_utc')})")
        if scope in ("all", "traffic"):
            t_rows = [
                [
                    r["dataset_reference"],
                    f"{r['horizon_minutes']}m",
                    r["model_name"],
                    f"{r['metrics']['mae']:.4f}",
                    f"{r['metrics']['rmse']:.4f}",
                    f"{r['metrics']['r2']:.4f}",
                ]
                for r in saved_eval.get("traffic_forecasting", [])
            ]
            print("\n[Traffic Forecasting]")
            print(_format_table(["Dataset", "Horizon", "Model", "MAE", "RMSE", "R2"], t_rows))
        if scope in ("all", "accident_risk"):
            r_rows = [
                [
                    r["model_name"],
                    r["metrics"]["threshold"],
                    f"{r['metrics']['accuracy']:.4f}",
                    f"{r['metrics']['roc_auc']:.4f}",
                    f"{r['metrics']['pr_auc']:.4f}",
                    f"{r['metrics']['brier_score']:.4f}",
                ]
                for r in saved_eval.get("accident_risk", [])
            ]
            print("\n[Accident Risk]")
            print(_format_table(["Model", "Thresh", "Acc", "ROC-AUC", "PR-AUC", "Brier"], r_rows))
        if scope in ("all", "anomaly"):
            a_rows = [
                [
                    r["dataset_reference"],
                    r["model_name"],
                    r["metrics"]["evaluated_count"],
                    f"{r['metrics']['selected_threshold']:.4f}",
                    f"{r['metrics']['detection_flag_rate_pct']:.3f}%",
                    f"{r['metrics']['benign_false_positive_rate_pct']}%",
                ]
                for r in saved_eval.get("anomaly_detection_unsupervised", [])
            ]
            print("\n[Anomaly Detection]")
            print(_format_table(["Dataset", "Model", "Valid Obs", "Threshold", "Flag Rate", "Benign >=55 FP"], a_rows))
        return 0

    # Live evaluation execution against real held-out test splits
    if scope == "all":
        from training.run_unified_evaluation import run_final_ml_evaluation

        print(f"=== RUNNING FULL LIVE EVALUATION (all domains) -> {out_dir} ===")
        res = run_final_ml_evaluation(out_dir=out_dir)
        print(f"Completed: {len(res['traffic_records'])} traffic + {len(res['risk_records'])} risk + {len(res['anomaly_records'])} anomaly records.")
        print(f"Skipped/Blocked: Graph WaveNet ({res['eligibility_audit']['skipped_or_blocked_models'][0]['reason']})")
        print(f"Reports written under: {out_dir}")
        return 0

    records: List[EvaluationRecord] = []
    if scope == "traffic":
        f_cfg = ForecastingConfig()
        for ds_id, spec in f_cfg.dataset_specs.items():
            panel, splits, _ = load_prepared_splits(ds_id, f_cfg)
            warm_offset = f_cfg.history_window_steps - 1
            eval_start = splits.val_end + warm_offset
            eval_end = splits.total_timestamps
            speed_mat = panel.data[:, :, panel.speed_index]
            train_means = fit_historical_mean(speed_mat, train_end=splits.train_end, zero_is_missing=spec.zero_is_missing)
            pers_preds = predict_persistence(
                speed_mat, start_idx=eval_start, end_idx=eval_end,
                history_window_steps=f_cfg.history_window_steps,
                zero_is_missing=spec.zero_is_missing, fallback_means=train_means,
            )
            xgb_dir = DEFAULT_XGBOOST_MODELS_DIR / ds_id
            xgb_scaler = json.loads((xgb_dir / "preprocessing_metadata.json").read_text(encoding="utf-8"))["scaler_params"]
            x_test_xgb = build_feature_matrix_for_slice(panel, eval_start, eval_end, xgb_scaler, spec.zero_is_missing)

            pers_map: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
            xgb_map: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
            for h in f_cfg.horizons_minutes:
                y_all, _ = build_horizon_targets(panel.timestamps, speed_mat, h, zero_is_missing=spec.zero_is_missing)
                y_te = y_all[eval_start:eval_end]
                pers_map[h] = (y_te, pers_preds)
                xb = load_xgboost_model(xgb_dir / f"xgb_horizon_{h}min.ubj")
                xgb_map[h] = (y_te, predict_on_feature_tensor(xb, x_test_xgb))

            records.extend(evaluate_multi_horizon_regression(pers_map, model_name="Persistence", model_version="baseline-v1", dataset_reference=ds_id, evaluation_split="aligned_test", zero_is_missing=spec.zero_is_missing))
            records.extend(evaluate_multi_horizon_regression(xgb_map, model_name="XGBoost", model_version=f"xgboost-3.4.1-{ds_id}", dataset_reference=ds_id, evaluation_split="aligned_test", zero_is_missing=spec.zero_is_missing, baseline_by_horizon={h: v for h, (_, v) in pers_map.items()}, baseline_name="Persistence"))

    elif scope == "accident_risk":
        r_cfg = AccidentRiskConfig()
        _, _, te_df, feature_cols, _ = load_validated_risk_splits(r_cfg)
        x_test = extract_feature_matrix(te_df, feature_cols)
        y_test = te_df[TARGET_COLUMN].to_numpy(dtype=np.int64)
        for m_id in ("logistic_regression", "random_forest", "xgboost"):
            bundle = load_trained_risk_model(m_id)
            probs = bundle.estimator.predict_proba(x_test)[:, 1].astype(np.float64)
            for th in ((0.50, 0.40) if m_id == "logistic_regression" else (0.50,)):
                rec = evaluate_classification(
                    y_test,
                    y_prob=probs,
                    threshold=th,
                    model_name=m_id if th == 0.50 else f"{m_id}@th=0.40",
                    model_version=bundle.model_version,
                    dataset_reference="accident_prediction_india_kaggle",
                    evaluation_split="test",
                    target=TARGET_COLUMN,
                )
                records.append(EvaluationRecord(
                    model_name=rec.model_name,
                    model_version=rec.model_version,
                    task=rec.task,
                    dataset_reference=rec.dataset_reference,
                    evaluation_split=rec.evaluation_split,
                    target=rec.target,
                    metrics=rec.metrics,
                    warnings=rec.warnings + ("NOT_CALIBRATED_relative_risk_score_only",),
                ))

    elif scope == "anomaly":
        f_cfg = ForecastingConfig()
        for ds_id, spec in f_cfg.dataset_specs.items():
            panel, splits, _ = load_prepared_splits(ds_id, f_cfg)
            b_iso = load_anomaly_model_bundle(ds_id, "isolation_forest")
            stats = b_iso["baseline_stats"]
            feat_te, mask_te, clean_trans_te = build_anomaly_feature_slice(
                panel, splits.val_end, splits.total_timestamps, stats, spec.sampling_interval_minutes, spec.zero_is_missing
            )
            speed_te = panel.data[splits.val_end :, :, panel.speed_index]
            clean_chg = (feat_te[:, :, 1] * stats.raw_stds[1]) + stats.raw_means[1]
            cond_z = (feat_te[:, :, 3] * stats.raw_stds[3]) + stats.raw_means[3]
            abrupt_mask = (clean_trans_te & (clean_chg <= -8.0)) | (cond_z <= -3.0)
            benign_mask = (speed_te >= 55.0) & (np.abs(clean_chg) < 3.0) & (cond_z > -1.5)
            x_valid = feat_te[mask_te]

            records.append(evaluate_anomaly_unsupervised(
                score_observations_with_model("isolation_forest", b_iso["estimator"], feat_te.reshape(-1, feat_te.shape[-1])),
                selected_threshold=float(b_iso["threshold_config"]["threshold_value"]),
                model_name="isolation_forest",
                model_version="A30.1.0-isolation_forest",
                dataset_reference=ds_id,
                evaluation_split="test",
                valid_mask=mask_te.reshape(-1),
                benign_mask=benign_mask.reshape(-1),
                abrupt_drop_mask=abrupt_mask.reshape(-1),
            ))

    artifacts = serialize_evaluation_reports(records, out_dir=out_dir, prefix=f"{scope}_evaluation")
    print(f"=== LIVE HELD-OUT EVALUATION [{scope.upper()}] ===")
    tbl = []
    for r in records:
        if "regression" in r.task:
            summary = f"MAE={r.metrics['mae']:.4f}, RMSE={r.metrics['rmse']:.4f}, R2={r.metrics['r2']:.4f}"
        elif "classification" in r.task:
            summary = f"Acc={r.metrics['accuracy']:.4f}, ROC-AUC={r.metrics['roc_auc']:.4f}, PR-AUC={r.metrics['pr_auc']:.4f}"
        else:
            summary = f"Th={r.metrics['selected_threshold']:.4f}, Flag={r.metrics['detection_flag_rate_pct']:.3f}%, BenignFP={r.metrics['benign_false_positive_rate_pct']}%"
        tbl.append([r.dataset_reference, r.model_name, r.horizon_minutes or "-", summary])
    print(_format_table(["Dataset", "Model", "Horizon", "Metrics Summary"], tbl))
    if scope in ("all", "traffic"):
        print("Note: Graph WaveNet skipped (BLOCKED in A21: 0/532 sensor coordinates, no road_network, no trained weights).")
    print(f"Saved evaluation artifacts: {artifacts}")
    if args.output_json:
        _save_outputs({"generated_at_utc": _utc_now_iso(), "scope": scope, "records": [r.to_dict() for r in records]}, command_name=f"eval_{scope}", output_json=args.output_json)
    return 0


# ==============================================================================
# COMMAND 6: STATUS
# ==============================================================================


def _cmd_status(args: argparse.Namespace) -> int:
    core_deps = [
        ("numpy", "numpy"),
        ("pandas", "pandas"),
        ("scipy", "scipy"),
        ("scikit-learn", "sklearn"),
        ("xgboost", "xgboost"),
        ("shap", "shap"),
        ("joblib", "joblib"),
        ("networkx", "networkx"),
        ("matplotlib", "matplotlib"),
        ("tensorflow", "tensorflow"),
    ]
    optional_or_blocked_deps = [
        ("osmnx", "osmnx"),
        ("geopandas", "geopandas"),
        ("shapely", "shapely"),
        ("mlflow", "mlflow"),
        ("lightgbm", "lightgbm"),
    ]

    dep_status = {d: _check_package_status(d, imp) for d, imp in core_deps}
    opt_status = {d: _check_package_status(d, imp) for d, imp in optional_or_blocked_deps}

    f_cfg = ForecastingConfig()
    r_cfg = AccidentRiskConfig()
    key_paths = {
        "metr_la_test_npz": f_cfg.splits_dir / "metr_la_test.npz",
        "pems_bay_test_npz": f_cfg.splits_dir / "pems_bay_test.npz",
        "accident_risk_test_parquet": r_cfg.processed_dir / "splits" / "test.parquet",
        "final_eval_report_md": DEFAULT_EVALUATION_REPORTS_DIR / "FINAL_ML_PERFORMANCE_REPORT.md",
        "final_eval_json": CANONICAL_EVALUATION_JSON,
    }
    optional_blocked_paths = {
        "road_network_artifacts": r_cfg.road_network_dir,
    }
    path_checks = {k: p.exists() for k, p in key_paths.items()}
    opt_path_checks = {k: p.exists() for k, p in optional_blocked_paths.items()}

    mgr = ArtifactManager()
    bundles = mgr.list_bundles()
    bundle_checks = [
        {"bundle_id": b.bundle_id, "valid": mgr.validate_bundle_record(b).valid}
        for b in bundles
    ]
    valid_bundles = sum(1 for x in bundle_checks if x["valid"])

    # Quick inference smoke readiness (structural load check)
    inf_checks: Dict[str, str] = {}
    try:
        t_eng = TrafficForecastEngine()
        t_eng.load_dataset("metr_la")
        inf_checks["TrafficForecastEngine(metr_la)"] = "READY"
    except Exception as exc:
        inf_checks["TrafficForecastEngine(metr_la)"] = f"ERROR: {exc}"
    try:
        r_eng = AccidentRiskEngine()
        r_eng.load()
        inf_checks["AccidentRiskEngine(logistic_regression)"] = "READY"
    except Exception as exc:
        inf_checks["AccidentRiskEngine(logistic_regression)"] = f"ERROR: {exc}"
    try:
        a_svc = AnomalyEventService("metr_la", "isolation_forest")
        a_svc.load()
        inf_checks["AnomalyEventService(metr_la, isolation_forest)"] = "READY"
    except Exception as exc:
        inf_checks["AnomalyEventService(metr_la, isolation_forest)"] = f"ERROR: {exc}"

    missing_core = [d for d, (ok, _) in dep_status.items() if not ok]
    missing_paths = [k for k, ok in path_checks.items() if not ok]
    overall_ok = (len(missing_core) == 0 and valid_bundles == len(bundle_checks) and len(missing_paths) == 0 and all(v == "READY" for v in inf_checks.values()))

    print("=== ROADGUARD LOCAL ML ENVIRONMENT & READINESS STATUS ===")
    print(f"Python Executable : {sys.executable}")
    print(f"Python Version    : {platform.python_version()} (note: pyproject.toml declares >=3.14; core ML validated on current 3.13)")
    print(f"KERAS_HOME        : {os.environ.get('KERAS_HOME')}")

    dep_rows = [[d, "INSTALLED" if ok else "MISSING", ver or "-"] for d, (ok, ver) in dep_status.items()]
    print("\n[Core ML Dependencies]")
    print(_format_table(["Package", "Status", "Version"], dep_rows))

    opt_rows = [[d, "INSTALLED" if ok else "NOT INSTALLED (optional / blocked)", ver or "-"] for d, (ok, ver) in opt_status.items()]
    print("\n[Optional / GIS / Tracking Dependencies]")
    print(_format_table(["Package", "Status", "Version"], opt_rows))

    p_rows = [[k, "PRESENT" if ok else "MISSING", str(key_paths[k])] for k, ok in path_checks.items()]
    for k, ok in opt_path_checks.items():
        st = "PRESENT" if ok else "ABSENT (expected: A14-A16/A21 blocked)"
        p_rows.append([k, st, str(optional_blocked_paths[k])])
    print("\n[Datasets, Splits & Evaluation Reports]")
    print(_format_table(["Artifact", "Status", "Path"], p_rows))

    print(f"\n[Model Artifact Bundles]: {valid_bundles}/{len(bundle_checks)} valid via ArtifactManager")
    for k, v in inf_checks.items():
        print(f"  - {k}: {v}")
    print("  - Graph WaveNet (A21): BLOCKED (0/532 sensor coordinates, no road_network, no trained weights)")
    print(f"\nOverall Core ML Local Readiness: {'READY_WITH_KNOWN_GAPS' if overall_ok else 'DEGRADED'}")

    payload = {
        "generated_at_utc": _utc_now_iso(),
        "python_executable": sys.executable,
        "python_version": platform.python_version(),
        "keras_home": os.environ.get("KERAS_HOME"),
        "core_dependencies": {k: {"installed": ok, "version": ver} for k, (ok, ver) in dep_status.items()},
        "optional_dependencies": {k: {"installed": ok, "version": ver} for k, (ok, ver) in opt_status.items()},
        "dataset_and_report_paths": {k: {"exists": ok, "path": str(key_paths[k])} for k, ok in path_checks.items()},
        "bundles": {"valid": valid_bundles, "total": len(bundle_checks), "items": bundle_checks},
        "inference_readiness": inf_checks,
        "overall_status": "READY_WITH_KNOWN_GAPS" if overall_ok else "DEGRADED",
    }
    saved = _save_outputs(payload, command_name="status", output_json=args.output_json, output_csv=args.output_csv, save_default=args.save)
    if saved:
        print(f"Saved status JSON/CSV: {saved}")

    if args.strict and not overall_ok:
        raise RunnerError("Strict status check failed: missing core dependencies, bundles, or datasets.")
    return 0


# ==============================================================================
# CLI ARGUMENT PARSER & ENTRYPOINT
# ==============================================================================


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -B -m training.ml_runner",
        description="Unified Local ML CLI Runner for ROADGUARD (no backend/DB/frontend required).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # list
    p_list = sub.add_parser("list", help="Inspect available and blocked ROADGUARD ML models.")
    p_list.add_argument("--family", choices=["all", "traffic_forecasting", "accident_risk", "anomaly_detection"], default="all")
    p_list.add_argument("--output-json", help="Save structured inventory JSON to path.")
    p_list.add_argument("--output-csv", help="Save inventory table CSV to path.")
    p_list.add_argument("--save", action="store_true", help="Save outputs under reports/ml/runner/.")

    # predict-traffic
    p_tr = sub.add_parser("predict-traffic", help="Run traffic speed prediction on user JSON, held-out test sample, or smoke input.")
    p_tr.add_argument("--dataset", choices=["metr_la", "pems_bay"], default="metr_la")
    p_tr.add_argument("--model", choices=["xgboost", "persistence", "lstm", "graph_wavenet"], default="xgboost")
    p_tr.add_argument("--horizon", type=int, choices=[15, 30, 60], default=15)
    p_tr.add_argument("--input-json", help="Path to user JSON input matching ForecastRequest schema.")
    p_tr.add_argument("--test-index", type=int, default=0, help="Aligned test origin index (used when neither --input-json nor --smoke is given).")
    p_tr.add_argument("--sensor-index", type=int, default=0, help="Sensor index in panel for held-out test sample.")
    p_tr.add_argument("--test-slice-len", type=int, default=1, help="Number of consecutive held-out test steps starting at --test-index.")
    p_tr.add_argument("--smoke", action="store_true", help="Run on a synthetic smoke-test sequence (explicitly tagged SYNTHETIC_SMOKE_TEST).")
    p_tr.add_argument("--print-sample-input", action="store_true", help="Print sample JSON input schema and exit.")
    p_tr.add_argument("--output-json", help="Save prediction JSON to path.")
    p_tr.add_argument("--output-csv", help="Save prediction CSV to path.")
    p_tr.add_argument("--save", action="store_true", help="Save outputs under reports/ml/runner/.")

    # predict-risk
    p_rk = sub.add_parser("predict-risk", help="Run scenario-based accident risk inference (uncalibrated relative risk).")
    p_rk.add_argument("--model", choices=["logistic_regression", "random_forest", "xgboost"], default="logistic_regression")
    p_rk.add_argument("--threshold", type=float, default=None, help="Optional decision threshold override in (0, 1).")
    p_rk.add_argument("--input-json", help="Path to user JSON scenario object (12 raw fields) or list of objects.")
    p_rk.add_argument("--test-index", type=int, default=0, help="Row index in held-out test.parquet when no JSON/CLI flags given.")
    p_rk.add_argument("--smoke", action="store_true", help="Run on a synthetic smoke-test scenario (explicitly tagged SYNTHETIC_SMOKE_TEST).")
    p_rk.add_argument("--print-sample-input", action="store_true", help="Print sample 12-field JSON input schema and exit.")
    # Inline CLI scenario args
    p_rk.add_argument("--weather", dest="weather", default=None)
    p_rk.add_argument("--road-type", dest="road_type", default=None)
    p_rk.add_argument("--time-of-day", dest="time_of_day", default=None)
    p_rk.add_argument("--traffic-density", dest="traffic_density", type=float, default=None)
    p_rk.add_argument("--speed-limit", dest="speed_limit", type=float, default=None)
    p_rk.add_argument("--number-of-vehicles", dest="number_of_vehicles", type=float, default=None)
    p_rk.add_argument("--driver-alcohol", dest="driver_alcohol", type=float, default=None)
    p_rk.add_argument("--road-condition", dest="road_condition", default=None)
    p_rk.add_argument("--vehicle-type", dest="vehicle_type", default=None)
    p_rk.add_argument("--driver-age", dest="driver_age", type=float, default=None)
    p_rk.add_argument("--driver-experience", dest="driver_experience", type=float, default=None)
    p_rk.add_argument("--road-light-condition", dest="road_light_condition", default=None)
    p_rk.add_argument("--output-json", help="Save prediction JSON to path.")
    p_rk.add_argument("--output-csv", help="Save prediction CSV to path.")
    p_rk.add_argument("--save", action="store_true", help="Save outputs under reports/ml/runner/.")

    # detect-anomaly
    p_an = sub.add_parser("detect-anomaly", help="Run traffic anomaly detection on held-out telemetry, user JSON, or smoke input.")
    p_an.add_argument("--dataset", choices=["metr_la", "pems_bay"], default="metr_la")
    p_an.add_argument("--model", choices=["isolation_forest", "conditional_z_baseline", "autoencoder", "local_outlier_factor"], default="isolation_forest")
    p_an.add_argument("--input-json", help="Path to anomaly JSON payload (time-series observations or 10-d feature_vector).")
    p_an.add_argument("--test-index", type=int, default=0, help="Start offset inside held-out test split.")
    p_an.add_argument("--sensor-index", type=int, default=0, help="Sensor index in panel for held-out test sample.")
    p_an.add_argument("--window-steps", type=int, default=1, help="Number of consecutive held-out test steps starting at --test-index.")
    p_an.add_argument("--smoke", action="store_true", help="Run on a synthetic smoke-test sudden-drop window (SYNTHETIC_SMOKE_TEST).")
    p_an.add_argument("--print-sample-input", action="store_true", help="Print sample anomaly JSON schemas and exit.")
    p_an.add_argument("--output-json", help="Save anomaly event JSON to path.")
    p_an.add_argument("--output-csv", help="Save anomaly event CSV to path.")
    p_an.add_argument("--save", action="store_true", help="Save outputs under reports/ml/runner/.")

    # evaluate
    p_ev = sub.add_parser("evaluate", help="Run evaluation on held-out test data or show historical saved metrics.")
    p_ev.add_argument("--scope", choices=["all", "traffic", "accident_risk", "anomaly"], default="all")
    p_ev.add_argument("--out-dir", help="Destination directory for generated evaluation artifacts (default reports/ml/runner/evaluation).")
    p_ev.add_argument("--show-saved", action="store_true", help="Display cached historical metrics from reports/ml/evaluation/final_evaluation_results.json without re-running.")
    p_ev.add_argument("--output-json", help="Optional extra JSON summary output path for scoped evaluation.")

    # status
    p_st = sub.add_parser("status", help="Inspect Python environment, dependencies, datasets, artifacts, and inference readiness.")
    p_st.add_argument("--strict", action="store_true", help="Return non-zero exit code if any core runtime check fails.")
    p_st.add_argument("--output-json", help="Save structured status report JSON to path.")
    p_st.add_argument("--output-csv", help="Save structured status report CSV to path.")
    p_st.add_argument("--save", action="store_true", help="Save outputs under reports/ml/runner/.")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    dispatch = {
        "list": _cmd_list,
        "predict-traffic": _cmd_predict_traffic,
        "predict-risk": _cmd_predict_risk,
        "detect-anomaly": _cmd_detect_anomaly,
        "evaluate": _cmd_evaluate,
        "status": _cmd_status,
    }
    try:
        return dispatch[args.command](args)
    except RunnerError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"ERROR (unexpected {type(exc).__name__}): {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
