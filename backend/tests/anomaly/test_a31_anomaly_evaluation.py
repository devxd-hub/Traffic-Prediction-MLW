"""Tests for A31 anomaly evaluation, false-positive breakdown, and synthetic benchmarks."""

import json
from pathlib import Path

import numpy as np
import pytest

from backend.app.ml.anomaly import (
    AnomalyModelConfig,
    audit_anomaly_labels,
    build_anomaly_feature_slice,
    compute_train_quantile_thresholds,
    evaluate_unlabeled_stability_and_sensors,
    load_anomaly_model_bundle,
    run_a31_anomaly_evaluation,
    run_synthetic_perturbation_benchmark,
    score_observations_with_model,
    train_and_evaluate_anomaly_for_dataset,
)
from backend.app.ml.traffic import (
    DatasetForecastSpec,
    ForecastingConfig,
    prepare_forecasting_dataset,
)
from backend.tests.anomaly.test_a30_anomaly_models import _make_anomaly_panel


def test_label_audit_and_train_quantile_thresholds():
    audit = audit_anomaly_labels()
    assert audit["labelled_evaluation_possible"] is False
    assert audit["ground_truth_incident_labels_present"] is False
    assert "real_world_precision" in audit["unsupported_supervised_metrics"]

    scores = np.linspace(0.0, 1.0, num=1001)
    q = compute_train_quantile_thresholds(scores)
    assert q["p98.5"] < q["p99"] < q["p99.5"] < q["p99.9"]


def test_unlabeled_evaluation_stability_and_synthetic_benchmark(tmp_path: Path):
    panel, splits = _make_anomaly_panel(n_t=360, n_s=4)
    spec = DatasetForecastSpec(dataset_id="metr_la", source_dataset="METR-LA", zero_is_missing=True)
    cfg = AnomalyModelConfig(
        models_dir=tmp_path / "models",
        max_train_samples=500,
        lof_train_samples=150,
        lof_eval_max_samples=500,
        ae_epochs=2,
        ae_batch_size=64,
    )
    train_res = train_and_evaluate_anomaly_for_dataset(panel, splits, spec, cfg, save_artifacts=True)
    bundle = load_anomaly_model_bundle("metr_la", "isolation_forest", models_dir=cfg.models_dir)
    stats = bundle["baseline_stats"]

    x_te, mask_te, clean_te = build_anomaly_feature_slice(
        panel, splits.val_end, splits.total_timestamps, stats
    )
    sc_2d = np.zeros(mask_te.shape, dtype=np.float64)
    sc_2d[mask_te] = score_observations_with_model(
        "isolation_forest", bundle["estimator"], x_te[mask_te]
    )

    ev = evaluate_unlabeled_stability_and_sensors(
        model_id="isolation_forest",
        scores_2d=sc_2d,
        valid_mask_2d=mask_te,
        clean_transition_2d=clean_te,
        speed_mat_2d=panel.data[splits.val_end :, :, panel.speed_index],
        x_3d=x_te,
        stats=stats,
        timestamps=panel.timestamps[splits.val_end :],
        sensor_ids=panel.sensor_ids,
        threshold=train_res["thresholds"]["isolation_forest"],
        train_thresholds_grid={"p99": train_res["thresholds"]["isolation_forest"]},
    )
    assert ev["temporal_stability"]["overall"]["valid_obs"] == int(mask_te.sum())
    assert ev["sensor_distribution"]["evaluated_sensors"] == 4
    assert "false_positive_breakdown" in ev

    # Controlled synthetic perturbation benchmark keeps outage false alarms == 0
    syn = run_synthetic_perturbation_benchmark(
        panel=panel,
        splits=splits,
        stats=stats,
        estimators={"conditional_z_baseline": None, "isolation_forest": bundle["estimator"]},
        thresholds={
            "conditional_z_baseline": train_res["thresholds"]["conditional_z_baseline"],
            "isolation_forest": train_res["thresholds"]["isolation_forest"],
        },
    )
    assert "CONTROLLED SYNTHETIC EXPERIMENT" in syn["note"]
    assert syn["models"]["isolation_forest"]["outage_0mph_false_alarms"] == 0
    assert syn["models"]["conditional_z_baseline"]["outage_0mph_false_alarms"] == 0
    assert syn["models"]["conditional_z_baseline"]["abrupt_drop_detected"] is True


def test_real_saved_a31_evaluation_artifacts_verified():
    rep_dir = Path("E:/PROJECTS/ROADGUARD-1/reports/anomaly/evaluation")
    json_path = rep_dir / "a31_evaluation_report.json"
    assert json_path.exists()
    data = json.loads(json_path.read_text(encoding="utf-8"))

    assert data["label_audit"]["labelled_evaluation_possible"] is False
    assert data["selection_decision"]["selected_model"] == "isolation_forest"
    assert set(data["datasets"].keys()) == {"metr_la", "pems_bay"}
    for p_str in data["plots"].values():
        p = Path(p_str)
        assert p.exists() and p.stat().st_size > 0
