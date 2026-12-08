"""Tests for ROADGUARD A37 Model Experiment Tracking (local SQLite + JSON registry).

All write tests operate inside pytest `tmp_path` so production tracking records
under `experiments/` are never overwritten or polluted during test runs.
"""

from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.ml.accident_risk import AccidentRiskBaselineConfig, AccidentRiskConfig  # noqa: E402
from backend.app.ml.registry import (  # noqa: E402
    DatasetMetadataRecord,
    ExperimentTracker,
    RegistryNotFoundError,
    RegistryValidationError,
    format_experiment_name,
)
from training.accident_risk.train_baselines import run_train_risk_baselines  # noqa: E402
from training.backfill_experiment_tracking import backfill_all_historical_experiments  # noqa: E402


# ==============================================================================
# PART 1: ISOLATED UNIT TESTS IN TEMPORARY STORAGE
# ==============================================================================


def test_experiment_and_run_creation_and_lookup(tmp_path: Path) -> None:
    """Create experiment with standard naming, enforce duplicates policy, and start/end runs."""
    tracker = ExperimentTracker(tracking_dir=tmp_path / "exp")
    exp_name = format_experiment_name("traffic_forecasting", "xgboost")
    assert exp_name == "roadguard/traffic_forecasting/xgboost"

    exp = tracker.create_experiment(exp_name, task_domain="traffic_forecasting", description="XGB test")
    with pytest.raises(RegistryValidationError):
        tracker.create_experiment(exp_name, task_domain="traffic_forecasting", exist_ok=False)

    assert tracker.get_experiment(exp_name) == exp
    assert len(tracker.list_experiments()) == 1

    with tracker.track_run(
        exp_name,
        run_name="unit-run-1",
        task_id="A19",
        model_name="XGBRegressor",
        model_version="xgb-v1",
        tags={"dataset_id": "metr_la"},
    ) as run:
        tracker.log_params(run.run_id, {"max_depth": 6, "random_seed": 42})
        tracker.log_metrics(run.run_id, {"test_mae": 3.14, "test_rmse": 5.69})

    fetched = tracker.get_run(run.run_id)
    assert fetched.run.status == "FINISHED"
    assert fetched.run.model_version == "xgb-v1"
    assert fetched.parameters["max_depth"] == 6
    assert fetched.metrics["test_mae"] == 3.14


def test_track_run_marks_failed_on_exception_and_rejects_bad_metrics(tmp_path: Path) -> None:
    """Failing context updates status='FAILED'; NaN/Inf/bool metrics are rejected."""
    tracker = ExperimentTracker(tracking_dir=tmp_path / "exp")
    with pytest.raises(RuntimeError):
        with tracker.track_run(
            "roadguard/anomaly_detection/models",
            run_name="failing-run",
            task_id="A30",
            model_name="IsolationForest",
        ) as r:
            bad_id = r.run_id
            raise RuntimeError("Simulated crash")

    failed = tracker.get_run(bad_id)
    assert failed.run.status == "FAILED"
    assert any("Simulated crash" in n for n in failed.notes)

    run2 = tracker.start_run(
        "roadguard/anomaly_detection/models",
        run_name="metric-guard",
        task_id="A30",
        model_name="IsolationForest",
    )
    with pytest.raises(RegistryValidationError):
        tracker.log_metrics(run2.run_id, {"bad": float("nan")})
    with pytest.raises(RegistryValidationError):
        tracker.log_metrics(run2.run_id, {"flag": True})  # type: ignore[dict-item]
    with pytest.raises(RegistryNotFoundError):
        tracker.get_run("nonexistent-run-id")


def test_dataset_artifact_checksums_and_missing_metadata_handling(tmp_path: Path) -> None:
    """Log dataset fingerprints, existing SHA-256 artifacts, and missing optional artifacts cleanly."""
    tracker = ExperimentTracker(tracking_dir=tmp_path / "exp")
    model_file = tmp_path / "dummy_model.json"
    model_file.write_text('{"weights": [1, 2, 3]}', encoding="utf-8")

    run = tracker.start_run(
        "roadguard/accident_risk/baselines",
        run_name="risk-missing-meta",
        task_id="A26",
        model_name="logistic_regression",
        model_version="A26.1.0-logreg",
        status="FINISHED",
        reproducibility_status="PARTIAL",
        missing_metadata=("calendar_period_unavailable",),
    )
    ds = DatasetMetadataRecord(
        dataset_name="accident_prediction_india_kaggle",
        dataset_source="Kaggle",
        target_variable="accident_risk_label",
        dataset_fingerprint="sha256:abc",
        dimensions={"train_rows": 549, "feature_count": 59},
        feature_schema=("Traffic_Density", "Speed_Limit"),
        missing_fields=("no_timestamps",),
    )
    tracker.log_dataset(run.run_id, ds)
    art_ok = tracker.log_artifact(run.run_id, model_file, artifact_type="model")
    art_missing = tracker.log_artifact(run.run_id, tmp_path / "does_not_exist.ubj", artifact_type="model")

    assert art_ok.exists_on_disk is True
    assert art_ok.sha256_checksum is not None and len(art_ok.sha256_checksum) == 64
    assert art_missing.exists_on_disk is False
    assert art_missing.sha256_checksum is None

    loaded = tracker.get_run(run.run_id)
    assert loaded.missing_metadata == ("calendar_period_unavailable",)
    assert loaded.datasets[0].missing_fields == ("no_timestamps",)
    assert len(loaded.artifacts) == 2


def test_idempotent_canonical_key_upsert_replaces_stale_manifest(tmp_path: Path) -> None:
    """Re-running with identical canonical_key cleanly replaces the prior run without orphan files."""
    tracker = ExperimentTracker(tracking_dir=tmp_path / "exp")
    r1 = tracker.start_run(
        "roadguard/traffic_forecasting/xgboost",
        run_name="dup-test",
        task_id="A19",
        model_name="XGBRegressor",
        canonical_key="a19:metr_la:15min",
        status="FINISHED",
    )
    r2 = tracker.start_run(
        "roadguard/traffic_forecasting/xgboost",
        run_name="dup-test",
        task_id="A19",
        model_name="XGBRegressor",
        canonical_key="a19:metr_la:15min",
        status="FINISHED",
    )
    assert r1.run_id != r2.run_id
    runs = tracker.list_runs(experiment_name="roadguard/traffic_forecasting/xgboost")
    assert len(runs) == 1
    assert runs[0].run.run_id == r2.run_id


# ==============================================================================
# PART 2: REAL INTEGRATION TESTS IN ISOLATED TEMP TRACKING DIR
# ==============================================================================


def test_live_training_integration_logs_real_risk_baselines_to_tmp_tracker(tmp_path: Path) -> None:
    """Verify run_train_risk_baselines() automatically populates ExperimentTracker cleanly."""
    models_out = tmp_path / "models"
    reports_out = tmp_path / "reports"
    tracker = ExperimentTracker(tracking_dir=tmp_path / "live_exp")

    r_cfg = AccidentRiskConfig(reports_dir=reports_out)
    m_cfg = AccidentRiskBaselineConfig(models_dir=models_out)
    res = run_train_risk_baselines(risk_cfg=r_cfg, model_cfg=m_cfg, tracker=tracker)

    assert len(res["tracked_run_ids"]) == 3
    runs = tracker.list_runs(task_id="A26")
    assert len(runs) == 3
    assert {r.run.model_name for r in runs} == {"logistic_regression", "random_forest", "xgboost"}
    assert all("test_roc_auc" in r.metrics for r in runs)
    assert all(any(a.artifact_type == "model" and a.exists_on_disk for a in r.artifacts) for r in runs)


def test_historical_backfill_populates_real_roadguard_runs_in_tmp_dir(tmp_path: Path) -> None:
    """Verify backfill script inventories existing A18-A31 experiments into temp storage cleanly."""
    summary = backfill_all_historical_experiments(tracking_dir=tmp_path / "backfill_exp")
    assert summary["experiment_count"] == 9
    assert summary["total_runs"] == 29

    tracker = ExperimentTracker(tracking_dir=tmp_path / "backfill_exp")
    a21_runs = tracker.list_runs(task_id="A21")
    assert len(a21_runs) == 1
    assert a21_runs[0].run.status == "BLOCKED"
    assert a21_runs[0].metrics == {}
