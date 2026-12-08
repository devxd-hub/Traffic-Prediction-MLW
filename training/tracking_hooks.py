"""Shared experiment-tracking integration hooks for ROADGUARD training pipelines (A37).

Used identically by live training runners (`training/traffic/`, `training/accident_risk/`,
`training/anomaly/`) and historical artifact backfill (`training/backfill_experiment_tracking.py`)
to avoid duplicating metadata mapping logic.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from backend.app.ml.registry import (
    DEFAULT_EXPERIMENTS_DIR,
    DatasetMetadataRecord,
    ExperimentTracker,
    compute_file_sha256,
    format_experiment_name,
)


def resolve_tracker(
    tracker: Optional[ExperimentTracker],
    is_default_output: bool,
) -> Optional[ExperimentTracker]:
    """Return explicit tracker, default production tracker on default runs, or None for isolated test runs."""
    if tracker is not None:
        return tracker
    if is_default_output:
        return ExperimentTracker(DEFAULT_EXPERIMENTS_DIR)
    return None


def _read_json_safe(path: Path) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def _build_traffic_dataset_record(
    dataset_id: str,
    metadata_dir: Path,
    splits_dir: Path,
    feature_schema: Sequence[str],
    target_variable: str = "traffic_speed",
) -> DatasetMetadataRecord:
    split_info = _read_json_safe(Path(metadata_dir) / f"{dataset_id}_split_info.json")
    scaler_path = Path(metadata_dir) / f"{dataset_id}_scaler.json"
    train_npz = Path(splits_dir) / f"{dataset_id}_train.npz"
    fingerprint = compute_file_sha256(scaler_path)

    missing: List[str] = []
    if fingerprint is None:
        missing.append("scaler_fingerprint_unavailable")
    if not split_info:
        missing.append("split_info_metadata_unavailable")

    return DatasetMetadataRecord(
        dataset_name=dataset_id,
        dataset_source=str(split_info.get("source_dataset", dataset_id.upper())),
        target_variable=target_variable,
        dataset_version="A17_harmonized_splits",
        dataset_fingerprint=f"scaler_sha256:{fingerprint}" if fingerprint else None,
        dimensions={
            "num_sensors": split_info.get("num_sensors"),
            "total_timestamps": split_info.get("total_timestamps"),
            "sampling_interval_minutes": split_info.get("sampling_interval_minutes"),
            "train_archive_exists": train_npz.exists(),
        },
        feature_schema=tuple(feature_schema),
        split_info=split_info.get("splits", {}),
        missing_fields=tuple(missing),
    )


def log_traffic_baselines_runs(
    tracker: ExperimentTracker,
    results: Mapping[str, Any],
    *,
    metadata_dir: Path,
    splits_dir: Path,
    report_files: Sequence[Path] = (),
) -> List[str]:
    """Record A18 baseline traffic runs cleanly per dataset & baseline heuristic."""
    exp_name = format_experiment_name("traffic_forecasting", "baselines")
    tracker.create_experiment(
        exp_name,
        task_domain="traffic_forecasting",
        description="A18 heuristic baselines (Persistence, Historical Mean, Seasonal Naive 24h) on METR-LA and PEMS-BAY.",
    )
    run_ids: List[str] = []
    ts = results.get("generated_at_utc")

    for ds_id, ds_res in results.get("datasets", {}).items():
        ds_rec = _build_traffic_dataset_record(
            ds_id, metadata_dir, splits_dir, ("traffic_speed",), target_variable="traffic_speed"
        )
        test_horizons = ds_res.get("test", {}).get("horizons", {})
        val_horizons = ds_res.get("val", {}).get("horizons", {})

        for model_key, label in (
            ("persistence", "Persistence"),
            ("historical_mean", "Historical Mean"),
            ("seasonal_naive_24h", "Seasonal Naive (24h)"),
        ):
            canonical = f"a18:{ds_id}:{model_key}"
            run = tracker.start_run(
                exp_name,
                run_name=f"a18-{ds_id}-{model_key}",
                task_id="A18",
                model_name=label,
                model_version="baseline-a18",
                status="FINISHED",
                source_run_timestamp=ts,
                canonical_key=canonical,
                reproducibility_status="REPRODUCIBLE_IF_SPLITS_PRESENT",
                missing_metadata=("no_serialized_model_binary_heuristic_only",),
                tags={"dataset_id": ds_id, "pipeline": "A18"},
            )
            tracker.log_dataset(run.run_id, ds_rec)
            tracker.log_params(
                run.run_id,
                {
                    "algorithm": model_key,
                    "random_seed": None,
                    "horizons_minutes": results.get("horizons_minutes", [15, 30, 60]),
                    "preprocessing": "zero_dropouts_masked",
                },
            )
            flat_metrics: Dict[str, float] = {}
            for h_key, h_vals in test_horizons.items():
                m = h_vals.get(model_key, {})
                for mk in ("mae", "rmse", "mape_pct", "smape_pct"):
                    if mk in m:
                        flat_metrics[f"test_{h_key}_{mk}"] = float(m[mk])
            for h_key, h_vals in val_horizons.items():
                m = h_vals.get(model_key, {})
                if "mae" in m:
                    flat_metrics[f"val_{h_key}_mae"] = float(m["mae"])
            tracker.log_metrics(run.run_id, flat_metrics)
            tracker.log_evaluation_metadata(
                run.run_id,
                {
                    "evaluation_dataset": ds_id,
                    "evaluation_period": ds_rec.split_info.get("test"),
                },
            )
            for rf in report_files:
                if Path(rf).exists():
                    tracker.log_artifact(run.run_id, Path(rf), artifact_type="report")
            run_ids.append(run.run_id)
    return run_ids


def log_traffic_xgboost_runs(
    tracker: ExperimentTracker,
    results: Mapping[str, Any],
    *,
    metadata_dir: Path,
    splits_dir: Path,
    models_dir: Path,
    report_files: Sequence[Path] = (),
) -> List[str]:
    """Record A19 XGBoost training runs per (dataset_id, horizon)."""
    exp_name = format_experiment_name("traffic_forecasting", "xgboost")
    tracker.create_experiment(
        exp_name,
        task_domain="traffic_forecasting",
        description="A19 per-sensor XGBoost traffic speed forecasters across 15/30/60 min horizons.",
    )
    run_ids: List[str] = []
    ts = results.get("generated_at_utc")
    cfg = dict(results.get("model_config", {}))

    for ds_id, ds_res in results.get("datasets", {}).items():
        feat_names = ds_res.get("feature_names", [])
        ds_rec = _build_traffic_dataset_record(
            ds_id, metadata_dir, splits_dir, feat_names, target_variable="traffic_speed"
        )
        ds_model_dir = Path(models_dir) / ds_id
        tr_meta = _read_json_safe(ds_model_dir / "training_metadata.json")
        xgb_ver = str(ds_res.get("xgboost_version", tr_meta.get("xgboost_version", "unknown")))

        for h_key, h_vals in ds_res.get("horizons", {}).items():
            run_meta = ds_res.get("training_runs", {}).get(h_key, {})
            run = tracker.start_run(
                exp_name,
                run_name=f"a19-{ds_id}-{h_key}",
                task_id="A19",
                model_name="XGBRegressor",
                model_version=f"xgboost-{xgb_ver}-{ds_id}-{h_key}",
                status="FINISHED",
                source_run_timestamp=ts,
                canonical_key=f"a19:{ds_id}:{h_key}",
                reproducibility_status="REPRODUCIBLE",
                tags={"dataset_id": ds_id, "horizon": h_key, "selected_primary_a22": "true"},
            )
            tracker.log_dataset(run.run_id, ds_rec)
            tracker.log_params(
                run.run_id,
                {
                    "algorithm": "xgboost.XGBRegressor",
                    "horizon": h_key,
                    "random_seed": cfg.get("random_state", 42),
                    "hyperparameters": {
                        k: v for k, v in cfg.items() if k not in ("models_dir", "random_state")
                    },
                    "train_samples_used": run_meta.get("train_samples_used"),
                    "val_samples_used": run_meta.get("val_samples_used"),
                    "best_iteration": run_meta.get("best_iteration"),
                },
            )
            metrics_out: Dict[str, float] = {}
            for split_name in ("val", "test"):
                for mk in ("mae", "rmse", "mape_pct", "smape_pct"):
                    val_m = h_vals.get(split_name, {}).get(mk)
                    if val_m is not None:
                        metrics_out[f"{split_name}_{mk}"] = float(val_m)
            tracker.log_metrics(run.run_id, metrics_out)
            tracker.log_evaluation_metadata(
                run.run_id,
                {
                    "evaluation_dataset": ds_id,
                    "evaluation_period": ds_rec.split_info.get("test"),
                    "sensor_wise_test": h_vals.get("sensor_wise_test"),
                },
            )
            model_file = ds_model_dir / f"xgb_horizon_{h_key}.ubj"
            if model_file.exists():
                tracker.log_artifact(run.run_id, model_file, artifact_type="model")
            for cfg_file in ("model_config.json", "feature_list.json", "preprocessing_metadata.json"):
                fp = ds_model_dir / cfg_file
                if fp.exists():
                    a_type = "preprocessing" if "preprocessing" in cfg_file else "config"
                    tracker.log_artifact(run.run_id, fp, artifact_type=a_type)
            for rf in report_files:
                if Path(rf).exists():
                    tracker.log_artifact(run.run_id, Path(rf), artifact_type="report")
            run_ids.append(run.run_id)
    return run_ids


def log_traffic_lstm_runs(
    tracker: ExperimentTracker,
    results: Mapping[str, Any],
    *,
    metadata_dir: Path,
    splits_dir: Path,
    models_dir: Path,
    report_files: Sequence[Path] = (),
) -> List[str]:
    """Record A20 multi-horizon Keras LSTM runs cleanly per dataset."""
    exp_name = format_experiment_name("traffic_forecasting", "lstm")
    tracker.create_experiment(
        exp_name,
        task_domain="traffic_forecasting",
        description="A20 sequential TensorFlow/Keras multi-horizon LSTM forecasters.",
    )
    run_ids: List[str] = []
    ts = results.get("generated_at_utc")
    cfg = dict(results.get("model_config", {}))

    for ds_id, ds_res in results.get("datasets", {}).items():
        feat_names = ds_res.get("feature_names", [])
        ds_rec = _build_traffic_dataset_record(
            ds_id, metadata_dir, splits_dir, feat_names, target_variable="traffic_speed"
        )
        ds_model_dir = Path(models_dir) / ds_id
        tr_meta = _read_json_safe(ds_model_dir / "training_metadata.json")
        run = tracker.start_run(
            exp_name,
            run_name=f"a20-{ds_id}-lstm-multihorizon",
            task_id="A20",
            model_name="LSTM (Multi-Horizon)",
            model_version=f"keras-lstm-{ds_id}-a20",
            status="FINISHED",
            source_run_timestamp=ts,
            canonical_key=f"a20:{ds_id}:lstm",
            reproducibility_status="REPRODUCIBLE_WITH_KERAS_HOME_ENV",
            tags={"dataset_id": ds_id, "framework": str(ds_res.get("framework", "tensorflow.keras"))},
        )
        tracker.log_dataset(run.run_id, ds_rec)
        tracker.log_params(
            run.run_id,
            {
                "algorithm": "tensorflow.keras.layers.LSTM",
                "random_seed": cfg.get("random_state", 42),
                "input_tensor_shape": ds_res.get("input_tensor_shape"),
                "output_tensor_shape": ds_res.get("output_tensor_shape"),
                "hyperparameters": {k: v for k, v in cfg.items() if k not in ("models_dir", "random_state")},
                "training_summary": ds_res.get("training_summary", tr_meta),
            },
        )
        metrics_out: Dict[str, float] = {}
        for h_key, h_vals in ds_res.get("horizons", {}).items():
            for split_name in ("val", "test"):
                for mk in ("mae", "rmse", "mape_pct", "smape_pct"):
                    val_m = h_vals.get(split_name, {}).get(mk)
                    if val_m is not None:
                        metrics_out[f"{split_name}_{h_key}_{mk}"] = float(val_m)
        tracker.log_metrics(run.run_id, metrics_out)
        tracker.log_evaluation_metadata(
            run.run_id,
            {"evaluation_dataset": ds_id, "evaluation_period": ds_rec.split_info.get("test")},
        )
        ckpt = ds_model_dir / "lstm_multihorizon.keras"
        if ckpt.exists():
            tracker.log_artifact(run.run_id, ckpt, artifact_type="model")
        for cfg_file in ("model_config.json", "feature_order.json", "scaling_parameters.json"):
            fp = ds_model_dir / cfg_file
            if fp.exists():
                tracker.log_artifact(
                    run.run_id,
                    fp,
                    artifact_type="preprocessing" if "scaling" in cfg_file else "config",
                )
        for rf in report_files:
            if Path(rf).exists():
                tracker.log_artifact(run.run_id, Path(rf), artifact_type="report")
        run_ids.append(run.run_id)
    return run_ids


def log_risk_baseline_runs(
    tracker: ExperimentTracker,
    comp_payload: Mapping[str, Any],
    *,
    processed_dir: Path,
    models_dir: Path,
    report_files: Sequence[Path] = (),
) -> List[str]:
    """Record A26 accident risk baseline training runs honestly preserving uncalibrated caveats."""
    exp_name = format_experiment_name("accident_risk", "baselines")
    tracker.create_experiment(
        exp_name,
        task_domain="accident_risk",
        description="A26 baseline accident-risk classifiers on prepared Kaggle dataset (uncalibrated relative risk).",
    )
    run_ids: List[str] = []
    ts = comp_payload.get("generated_at_utc")
    prep_meta_path = Path(processed_dir) / "preprocessing_metadata.json"
    schema_path = Path(processed_dir) / "schemas" / "feature_schema.json"
    train_pq = Path(processed_dir) / "splits" / "train.parquet"
    schema_json = _read_json_safe(schema_path)
    feat_cols = schema_json.get("model_ready_feature_columns", [])
    ds_hash = compute_file_sha256(train_pq)

    ds_rec = DatasetMetadataRecord(
        dataset_name="accident_prediction_india_kaggle",
        dataset_source="Kaggle India Road Accident dataset (A24/A25 cleaned synthetic-origin scenario subset)",
        target_variable="accident_risk_label",
        dataset_version="A25_784_rows",
        dataset_fingerprint=f"train_parquet_sha256:{ds_hash}" if ds_hash else None,
        dimensions={"train_rows": 549, "val_rows": 117, "test_rows": 118, "feature_count": len(feat_cols)},
        feature_schema=tuple(feat_cols),
        split_info={"strategy": "stratified_70_15_15", "evaluation_period": "UNAVAILABLE_SYNTHETIC_SNAPSHOT_NO_TIMESTAMPS"},
        missing_fields=("no_real_world_timestamps", "no_gps_or_road_id", "uncalibrated_target"),
    )

    comp_rows = comp_payload.get("comparison_rows", [])

    for model_id in ("logistic_regression", "random_forest", "xgboost"):
        m_dir = Path(models_dir) / model_id
        meta = _read_json_safe(m_dir / "model_metadata.json")
        t_cfg = meta.get("training_configuration", {})
        run = tracker.start_run(
            exp_name,
            run_name=f"a26-{model_id}",
            task_id="A26",
            model_name=model_id,
            model_version=str(meta.get("model_version", f"A26.1.0-{model_id}")),
            status="FINISHED",
            source_run_timestamp=meta.get("trained_at_utc") or ts,
            canonical_key=f"a26:{model_id}",
            reproducibility_status="REPRODUCIBLE",
            missing_metadata=("dataset_calendar_period_unavailable", "calibration_not_applied"),
            tags={"selected_primary_a27": str(model_id == "logistic_regression").lower()},
        )
        tracker.log_dataset(run.run_id, ds_rec)
        tracker.log_params(
            run.run_id,
            {
                "algorithm": t_cfg.get("algorithm", model_id),
                "random_seed": t_cfg.get("random_state", 42),
                "hyperparameters": {k: v for k, v in t_cfg.items() if k not in ("algorithm", "random_state")},
                "preprocessing_version": _read_json_safe(prep_meta_path).get("version"),
            },
        )
        metrics_out: Dict[str, float] = {}
        for r in comp_rows:
            if r.get("Model") == model_id:
                sp = str(r.get("Split", "")).lower()
                for mk in ("roc_auc", "pr_auc", "brier_score", "log_loss", "balanced_accuracy", "f1_pos"):
                    if mk in r and r[mk] is not None:
                        metrics_out[f"{sp}_{mk}"] = float(r[mk])
        tracker.log_metrics(run.run_id, metrics_out)
        tracker.log_evaluation_metadata(
            run.run_id,
            {
                "evaluation_dataset": "accident_prediction_india_kaggle_test_split",
                "evaluation_period": "UNAVAILABLE_NO_TIMESTAMPS",
                "calibration_status": "NOT_CALIBRATED",
            },
        )
        for art_name in ("model.joblib", "model.ubj"):
            ap = m_dir / art_name
            if ap.exists():
                tracker.log_artifact(run.run_id, ap, artifact_type="model")
        for pp in (prep_meta_path, schema_path, m_dir / "model_metadata.json"):
            if pp.exists():
                tracker.log_artifact(
                    run.run_id,
                    pp,
                    artifact_type="preprocessing" if "preprocessing" in pp.name else "config",
                )
        for rf in report_files:
            if Path(rf).exists():
                tracker.log_artifact(run.run_id, Path(rf), artifact_type="report")
        run_ids.append(run.run_id)
    return run_ids


def log_anomaly_model_runs(
    tracker: ExperimentTracker,
    summary_payload: Mapping[str, Any],
    *,
    metadata_dir: Path,
    splits_dir: Path,
    models_dir: Path,
    report_files: Sequence[Path] = (),
) -> List[str]:
    """Record A30 anomaly detector runs honestly noting zero incident labels on sensor data."""
    exp_name = format_experiment_name("anomaly_detection", "models")
    tracker.create_experiment(
        exp_name,
        task_domain="anomaly_detection",
        description="A30 unsupervised anomaly detectors (IsolationForest, LOF, Dense Autoencoder, Conditional Z-Baseline).",
    )
    run_ids: List[str] = []
    ts = summary_payload.get("generated_at_utc")
    rows = summary_payload.get("comparison_rows", [])

    for row in rows:
        ds_id = str(row["Dataset_ID"])
        m_id = str(row["Model"])
        ds_model_dir = Path(models_dir) / ds_id
        m_dir = ds_model_dir / m_id
        schema_json = _read_json_safe(ds_model_dir / "feature_schema.json")
        feat_names = schema_json if isinstance(schema_json, list) else []
        ds_rec = _build_traffic_dataset_record(
            ds_id, metadata_dir, splits_dir, feat_names, target_variable="unsupervised_anomaly_score"
        )
        m_cfg = _read_json_safe(m_dir / "model_config.json")
        th_cfg = _read_json_safe(m_dir / "threshold_config.json")

        run = tracker.start_run(
            exp_name,
            run_name=f"a30-{ds_id}-{m_id}",
            task_id="A30",
            model_name=m_id,
            model_version=f"A30.1.0-{m_id}",
            status="FINISHED",
            source_run_timestamp=ts,
            canonical_key=f"a30:{ds_id}:{m_id}",
            reproducibility_status="REPRODUCIBLE_HEURISTIC_UNLABELED",
            missing_metadata=("no_labeled_incident_ground_truth_on_metr_la_pems_bay",),
            tags={"dataset_id": ds_id, "selected_primary_a31": str(m_id == "isolation_forest").lower()},
        )
        tracker.log_dataset(run.run_id, ds_rec)
        tracker.log_params(
            run.run_id,
            {
                "algorithm": m_id,
                "random_seed": m_cfg.get("random_state", 42),
                "hyperparameters": {k: v for k, v in m_cfg.items() if k not in ("model_id", "random_state")},
                "threshold_config": th_cfg,
            },
        )
        tracker.log_metrics(
            run.run_id,
            {
                "train_time_sec": float(row["Train_Sec"]),
                "infer_time_sec": float(row["Infer_Sec"]),
                "threshold_p99": float(row["Threshold"]),
                "val_flag_rate_pct": float(row["Val_Flag_Pct"]),
                "test_flag_rate_pct": float(row["Test_Flag_Pct"]),
                "abrupt_drop_flag_rate_pct": float(row["AbruptDrop_Flag_Pct"]),
                "expected_rush_flag_rate_pct": float(row["ExpectedRush_Flag_Pct"]),
            },
        )
        tracker.log_evaluation_metadata(
            run.run_id,
            {
                "evaluation_dataset": ds_id,
                "evaluation_period": ds_rec.split_info.get("test"),
                "test_valid_samples": row.get("Test_Samples"),
                "ground_truth_labels_available": False,
            },
        )
        for art_name in ("model.joblib", "model.keras"):
            ap = m_dir / art_name
            if ap.exists():
                tracker.log_artifact(run.run_id, ap, artifact_type="model")
        for prep in (ds_model_dir / "baseline_stats.npz", ds_model_dir / "feature_schema.json"):
            if prep.exists():
                tracker.log_artifact(run.run_id, prep, artifact_type="preprocessing")
        for rf in report_files:
            if Path(rf).exists():
                tracker.log_artifact(run.run_id, Path(rf), artifact_type="report")
        run_ids.append(run.run_id)
    return run_ids
