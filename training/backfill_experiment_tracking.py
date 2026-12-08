"""Backfill verified historical A18-A31 ROADGUARD experiments into A37 ExperimentTracker.

Reads strictly from existing reports, model metadata, and split metadata on disk;
explicitly marks unavailable historical fields without fabricating values.
"""

import json
from pathlib import Path
import sys
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.ml.accident_risk.config import (  # noqa: E402
    DEFAULT_ACCIDENT_REPORTS_DIR,
    DEFAULT_ACCIDENT_RISK_DIR,
)
from backend.app.ml.accident_risk.baseline_models import DEFAULT_RISK_MODELS_DIR  # noqa: E402
from backend.app.ml.anomaly.models import DEFAULT_ANOMALY_MODELS_DIR  # noqa: E402
from backend.app.ml.anomaly.schemas import DEFAULT_ANOMALY_REPORTS_DIR  # noqa: E402
from backend.app.ml.registry import (  # noqa: E402
    DEFAULT_EXPERIMENTS_DIR,
    DatasetMetadataRecord,
    ExperimentTracker,
    format_experiment_name,
)
from backend.app.ml.traffic.forecasting_config import ForecastingConfig  # noqa: E402
from backend.app.ml.traffic.lstm_model import DEFAULT_LSTM_MODELS_DIR  # noqa: E402
from backend.app.ml.traffic.xgboost_model import DEFAULT_XGBOOST_MODELS_DIR  # noqa: E402
from training.tracking_hooks import (  # noqa: E402
    log_anomaly_model_runs,
    log_risk_baseline_runs,
    log_traffic_baselines_runs,
    log_traffic_lstm_runs,
    log_traffic_xgboost_runs,
)


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def backfill_all_historical_experiments(
    tracking_dir: Path = DEFAULT_EXPERIMENTS_DIR,
) -> Dict[str, Any]:
    """Idempotently record all existing ROADGUARD experiments from real saved outputs."""
    tracker = ExperimentTracker(tracking_dir=tracking_dir)
    f_cfg = ForecastingConfig()
    rep_t = f_cfg.reports_dir
    recorded: Dict[str, Any] = {}

    # 1. A18 Traffic Baselines
    base_json = rep_t / "baseline_results.json"
    if base_json.exists():
        recorded["A18_traffic_baselines"] = log_traffic_baselines_runs(
            tracker,
            _read_json(base_json),
            metadata_dir=f_cfg.metadata_dir,
            splits_dir=f_cfg.splits_dir,
            report_files=[base_json, rep_t / "baseline_report.md"],
        )

    # 2. A19 Traffic XGBoost
    xgb_json = rep_t / "xgboost_results.json"
    if xgb_json.exists():
        recorded["A19_traffic_xgboost"] = log_traffic_xgboost_runs(
            tracker,
            _read_json(xgb_json),
            metadata_dir=f_cfg.metadata_dir,
            splits_dir=f_cfg.splits_dir,
            models_dir=DEFAULT_XGBOOST_MODELS_DIR,
            report_files=[xgb_json, rep_t / "xgboost_report.md"],
        )

    # 3. A20 Traffic LSTM
    lstm_json = rep_t / "lstm_results.json"
    if lstm_json.exists():
        recorded["A20_traffic_lstm"] = log_traffic_lstm_runs(
            tracker,
            _read_json(lstm_json),
            metadata_dir=f_cfg.metadata_dir,
            splits_dir=f_cfg.splits_dir,
            models_dir=DEFAULT_LSTM_MODELS_DIR,
            report_files=[lstm_json, rep_t / "lstm_report.md"],
        )

    # 4. A21 Graph WaveNet (BLOCKED — recorded faithfully with status='BLOCKED')
    graph_audit_json = rep_t / "graph_readiness_audit.json"
    if graph_audit_json.exists():
        g_data = _read_json(graph_audit_json)
        exp_g = format_experiment_name("traffic_forecasting", "graph_wavenet")
        tracker.create_experiment(
            exp_g,
            task_domain="traffic_forecasting",
            description="A21 spatio-temporal graph forecasting readiness audit and architecture selection (BLOCKED).",
        )
        run_g = tracker.start_run(
            exp_g,
            run_name="a21-graph-wavenet-audit",
            task_id="A21",
            model_name="Graph WaveNet",
            model_version=None,
            status="BLOCKED",
            source_run_timestamp=g_data.get("generated_at_utc"),
            canonical_key="a21:graph_wavenet:audit",
            reproducibility_status="BLOCKED_MISSING_SENSOR_COORDS_AND_ROAD_GRAPH",
            missing_metadata=(
                "0_of_532_sensors_have_gps_coordinates",
                "datasets/processed/road_network_missing",
                "no_trained_model_weights",
            ),
            tags={"blocked_reason": "missing_sensor_coords_and_osmnx_graph"},
        )
        tracker.log_params(
            run_g.run_id,
            {
                "selected_architecture": g_data.get("selected_architecture", {}).get("name"),
                "readiness_checks": g_data.get("audit", {}).get("checks"),
                "blocking_reasons": g_data.get("audit", {}).get("blocking_reasons"),
            },
        )
        for rf in (graph_audit_json, rep_t / "graph_forecasting_report.md"):
            if rf.exists():
                tracker.log_artifact(run_g.run_id, rf, artifact_type="report")
        recorded["A21_graph_wavenet"] = [run_g.run_id]

    # 5. A22 Unified Forecast Model Comparison
    comp_t_json = rep_t / "model_comparison.json"
    if comp_t_json.exists():
        c_data = _read_json(comp_t_json)
        exp_c = format_experiment_name("traffic_forecasting", "evaluation")
        tracker.create_experiment(
            exp_c,
            task_domain="traffic_forecasting",
            description="A22 unified multi-model aligned forecast comparison & primary selection.",
        )
        run_c = tracker.start_run(
            exp_c,
            run_name="a22-forecast-model-selection",
            task_id="A22",
            model_name="XGBoost (Selected Primary)",
            model_version="A22-selection-xgboost-primary",
            status="FINISHED",
            source_run_timestamp=c_data.get("generated_at_utc"),
            canonical_key="a22:forecast:evaluation",
            reproducibility_status="REPRODUCIBLE",
        )
        tracker.log_evaluation_metadata(
            run_c.run_id,
            {
                "evaluation_dataset": "metr_la_and_pems_bay_aligned_test",
                "comparison_summary": c_data.get("comparison_rows", [])[:10],
            },
        )
        for rf in (comp_t_json, rep_t / "model_comparison.csv", rep_t / "evaluation_report.md"):
            if rf.exists():
                tracker.log_artifact(run_c.run_id, rf, artifact_type="report")
        recorded["A22_forecast_evaluation"] = [run_c.run_id]

    # 6. A26 Accident Risk Baselines & A27 Evaluation
    risk_comp_json = DEFAULT_ACCIDENT_REPORTS_DIR / "baseline_model_comparison.json"
    if risk_comp_json.exists():
        recorded["A26_risk_baselines"] = log_risk_baseline_runs(
            tracker,
            _read_json(risk_comp_json),
            processed_dir=DEFAULT_ACCIDENT_RISK_DIR,
            models_dir=DEFAULT_RISK_MODELS_DIR,
            report_files=[
                risk_comp_json,
                DEFAULT_ACCIDENT_REPORTS_DIR / "baseline_model_comparison.csv",
                DEFAULT_ACCIDENT_REPORTS_DIR / "baseline_model_comparison.md",
                DEFAULT_ACCIDENT_REPORTS_DIR / "baseline_feature_importance.json",
            ],
        )

    risk_eval_json = DEFAULT_ACCIDENT_REPORTS_DIR / "evaluation" / "evaluation_report.json"
    if risk_eval_json.exists():
        re_data = _read_json(risk_eval_json)
        exp_re = format_experiment_name("accident_risk", "evaluation")
        tracker.create_experiment(
            exp_re,
            task_domain="accident_risk",
            description="A27 held-out risk model evaluation & calibration audit (calibration rejected).",
        )
        run_re = tracker.start_run(
            exp_re,
            run_name="a27-risk-evaluation-calibration-audit",
            task_id="A27",
            model_name="logistic_regression (Selected)",
            model_version="A26.1.0-logreg",
            status="FINISHED",
            source_run_timestamp=re_data.get("generated_at_utc"),
            canonical_key="a27:risk:evaluation",
            reproducibility_status="REPRODUCIBLE_UNLABEL_NOISE_CAVEAT",
            missing_metadata=("calibration_rejected_insufficient_val_data", "no_calendar_period"),
        )
        lr_test = re_data.get("models", {}).get("logistic_regression", {}).get("test_metrics", {})
        numeric_m = {f"logreg_test_{k}": float(v) for k, v in lr_test.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
        if numeric_m:
            tracker.log_metrics(run_re.run_id, numeric_m)
        tracker.log_evaluation_metadata(run_re.run_id, {"evaluation_dataset": "accident_risk_test_n118", "calibration_status": "NOT_CALIBRATED"})
        for rf in (
            risk_eval_json,
            DEFAULT_ACCIDENT_REPORTS_DIR / "evaluation" / "evaluation_summary.md",
            DEFAULT_ACCIDENT_REPORTS_DIR / "evaluation" / "model_comparison_a27.csv",
        ):
            if rf.exists():
                tracker.log_artifact(run_re.run_id, rf, artifact_type="report")
        recorded["A27_risk_evaluation"] = [run_re.run_id]

    # 7. A30 Anomaly Models & A31 Evaluation
    anom_comp_json = DEFAULT_ANOMALY_REPORTS_DIR / "anomaly_models_comparison.json"
    if anom_comp_json.exists():
        anom_data = _read_json(anom_comp_json)
        plot_paths = [Path(p) for p in anom_data.get("plots", {}).values() if p]
        recorded["A30_anomaly_models"] = log_anomaly_model_runs(
            tracker,
            anom_data,
            metadata_dir=f_cfg.metadata_dir,
            splits_dir=f_cfg.splits_dir,
            models_dir=DEFAULT_ANOMALY_MODELS_DIR,
            report_files=[
                anom_comp_json,
                DEFAULT_ANOMALY_REPORTS_DIR / "anomaly_models_comparison.csv",
                DEFAULT_ANOMALY_REPORTS_DIR / "anomaly_models_comparison.md",
                *plot_paths,
            ],
        )

    a31_dir = DEFAULT_ANOMALY_REPORTS_DIR / "evaluation"
    a31_json = a31_dir / "a31_evaluation_report.json"
    if a31_json.exists():
        a31_data = _read_json(a31_json)
        exp_ae = format_experiment_name("anomaly_detection", "evaluation")
        tracker.create_experiment(
            exp_ae,
            task_domain="anomaly_detection",
            description="A31 unlabeled stability & synthetic-perturbation anomaly evaluation.",
        )
        run_ae = tracker.start_run(
            exp_ae,
            run_name="a31-anomaly-evaluation",
            task_id="A31",
            model_name="isolation_forest (Selected)",
            model_version="A30.1.0-isolation_forest",
            status="FINISHED",
            source_run_timestamp=a31_data.get("generated_at_utc"),
            canonical_key="a31:anomaly:evaluation",
            reproducibility_status="REPRODUCIBLE_UNLABELED_AUDIT",
            missing_metadata=("no_real_incident_labels_on_metr_la_pems_bay",),
        )
        tracker.log_evaluation_metadata(run_ae.run_id, {"evaluation_dataset": "metr_la_and_pems_bay_val_test", "selected_model": "isolation_forest"})
        for rf in (
            a31_json,
            a31_dir / "evaluation_summary.md",
            a31_dir / "model_comparison_a31.csv",
        ):
            if rf.exists():
                tracker.log_artifact(run_ae.run_id, rf, artifact_type="report")
        recorded["A31_anomaly_evaluation"] = [run_ae.run_id]

    exps = tracker.list_experiments()
    runs = tracker.list_runs()
    return {
        "tracking_dir": str(tracker.tracking_dir),
        "db_path": str(tracker.db_path),
        "experiment_count": len(exps),
        "total_runs": len(runs),
        "recorded_by_task": {k: len(v) for k, v in recorded.items()},
    }


if __name__ == "__main__":
    summary = backfill_all_historical_experiments()
    print(json.dumps(summary, indent=2))
