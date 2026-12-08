"""Tests for ROADGUARD Local ML Demonstration Dashboard (`dashboard/`)."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.dashboard_service import (  # noqa: E402
    DashboardDataError,
    get_risk_schema_metadata,
    get_traffic_eval_metrics,
    load_evaluation_report_safe,
    load_overview_summary,
    run_accident_risk_demo,
    run_anomaly_detection_demo,
    run_traffic_forecast_demo,
)
from training.ml_runner import _sample_anomaly_payload, _sample_risk_payload, _sample_traffic_payload  # noqa: E402


def test_overview_inventory_and_missing_report_graceful(tmp_path: Path) -> None:
    overview = load_overview_summary()
    c = overview["counts"]
    assert c["total_implemented"] >= 10
    assert c["total_trained"] >= 7
    assert c["valid_artifact_bundles"] == 13
    assert c["total_artifact_bundles"] == 13
    assert c["total_blocked_or_excluded"] >= 1
    assert overview["evaluation_report_available"] is True
    assert overview["last_evaluation_utc"] is not None
    assert len(overview["inventory_rows"]) == c["total_implemented"]

    # Missing evaluation report degrades gracefully instead of crashing
    missing_rep = load_evaluation_report_safe(tmp_path / "nonexistent_eval.json")
    assert missing_rep["available"] is False
    assert "not found" in missing_rep["error"].lower()

    degraded_overview = load_overview_summary(eval_json_path=tmp_path / "nonexistent_eval.json")
    assert degraded_overview["evaluation_report_available"] is False
    assert degraded_overview["last_evaluation_utc"] is None


def test_traffic_inference_and_missing_or_blocked_errors(tmp_path: Path) -> None:
    ev = load_evaluation_report_safe()
    m_xgb = get_traffic_eval_metrics(ev, "metr_la", "xgboost", 15)
    assert m_xgb is not None
    assert m_xgb["mae"] > 0.0 and m_xgb["rmse"] > 0.0

    # Real held-out XGBoost slice
    res_xgb = run_traffic_forecast_demo(
        dataset_id="metr_la",
        model_id="xgboost",
        horizon_minutes=15,
        mode="held_out_test",
        test_index=0,
        sensor_index=0,
        window_len=3,
    )
    assert res_xgb["data_source"] == "HELD_OUT_TEST_SAMPLE"
    assert len(res_xgb["records"]) == 3
    assert res_xgb["slice_metrics"] is not None

    # Real Persistence held-out slice
    res_pers = run_traffic_forecast_demo(
        dataset_id="pems_bay",
        model_id="persistence",
        horizon_minutes=30,
        mode="held_out_test",
        test_index=0,
        sensor_index=0,
        window_len=2,
    )
    assert len(res_pers["records"]) == 2

    # Custom user sequence
    res_user = run_traffic_forecast_demo(
        dataset_id="metr_la",
        model_id="xgboost",
        horizon_minutes=15,
        mode="user_input",
        user_payload=_sample_traffic_payload("metr_la"),
    )
    assert res_user["data_source"].startswith("NEW_USER_PREDICTION")
    assert res_user["records"][0]["actual_target_speed_mph"] is None

    # Blocked Graph WaveNet fails cleanly
    with pytest.raises(DashboardDataError, match="BLOCKED"):
        run_traffic_forecast_demo(
            dataset_id="metr_la",
            model_id="graph_wavenet",
            horizon_minutes=15,
        )

    # Missing model artifacts fail cleanly
    with pytest.raises(DashboardDataError, match="Missing XGBoost"):
        run_traffic_forecast_demo(
            dataset_id="metr_la",
            model_id="xgboost",
            horizon_minutes=15,
            mode="held_out_test",
            models_root=tmp_path,
        )

    # Invalid custom input (short history < 12 steps) fails cleanly
    bad_payload = _sample_traffic_payload("metr_la")
    bad_payload["historical_observations"] = bad_payload["historical_observations"][:3]
    with pytest.raises(DashboardDataError):
        run_traffic_forecast_demo(
            dataset_id="metr_la",
            model_id="xgboost",
            horizon_minutes=15,
            mode="user_input",
            user_payload=bad_payload,
        )


def test_accident_risk_inference_and_validation_errors() -> None:
    meta = get_risk_schema_metadata()
    assert len(meta["required_fields"]) == 12

    # Real held-out test row
    res_test = run_accident_risk_demo(model_id="logistic_regression", mode="held_out_test", test_index=0)
    assert res_test["data_source"] == "HELD_OUT_TEST_SAMPLE"
    assert res_test["actual_label"] in (0, 1)
    assert "NOT_CALIBRATED" in res_test["calibration_status"]

    # Interactive scenario across comparators
    sample = _sample_risk_payload()
    for m_id in ("logistic_regression", "random_forest", "xgboost"):
        res_u = run_accident_risk_demo(model_id=m_id, mode="scenario_input", scenario_payload=sample)
        assert res_u["model_name"] == m_id
        assert 0.0 <= res_u["relative_risk_score"] <= 1.0

    # Invalid input: Driver_Experience > Driver_Age
    bad_scenario = dict(sample)
    bad_scenario["Driver_Experience"] = 70.0
    with pytest.raises(DashboardDataError, match="Driver_Experience"):
        run_accident_risk_demo(model_id="logistic_regression", mode="scenario_input", scenario_payload=bad_scenario)

    # Invalid input: unsupported category
    bad_cat = dict(sample)
    bad_cat["Weather"] = "Hurricane"
    with pytest.raises(DashboardDataError, match="Invalid category"):
        run_accident_risk_demo(model_id="logistic_regression", mode="scenario_input", scenario_payload=bad_cat)


def test_anomaly_detection_held_out_user_outage_and_missing_artifacts(tmp_path: Path) -> None:
    res_test = run_anomaly_detection_demo(
        dataset_id="metr_la",
        model_id="isolation_forest",
        mode="held_out_test",
        test_index=0,
        sensor_index=0,
        window_steps=6,
    )
    assert res_test["data_source"] == "HELD_OUT_TEST_SAMPLE"
    assert res_test["total_steps"] == 6
    assert isinstance(res_test["timeline_df"], pd.DataFrame)

    # Custom shock sequence flags statistical anomaly
    res_shock = run_anomaly_detection_demo(
        dataset_id="metr_la",
        model_id="isolation_forest",
        mode="user_input",
        user_payload=_sample_anomaly_payload("metr_la"),
    )
    assert res_shock["latest_event"]["detection_status"] == "STATISTICAL_ANOMALY"

    # Zero-speed outage step classified as SENSOR_OUTAGE_EXCLUDED
    outage_payload = _sample_anomaly_payload("metr_la")
    outage_payload["observations"][-1]["traffic_speed"] = 0.0
    res_out = run_anomaly_detection_demo(
        dataset_id="metr_la",
        model_id="conditional_z_baseline",
        mode="user_input",
        user_payload=outage_payload,
    )
    assert res_out["latest_event"]["detection_status"] == "SENSOR_OUTAGE_EXCLUDED"
    assert res_out["latest_event"]["anomaly_score"] is None

    # Missing anomaly baseline stats fails cleanly
    with pytest.raises(DashboardDataError, match="Missing baseline_stats"):
        run_anomaly_detection_demo(
            dataset_id="metr_la",
            model_id="isolation_forest",
            mode="held_out_test",
            models_dir=tmp_path,
        )

    # Too-short sequence fails cleanly
    short_payload = _sample_anomaly_payload("metr_la")
    short_payload["observations"] = short_payload["observations"][:2]
    with pytest.raises(DashboardDataError, match="at least 3"):
        run_anomaly_detection_demo(
            dataset_id="metr_la",
            model_id="isolation_forest",
            mode="user_input",
            user_payload=short_payload,
        )


def test_streamlit_apptest_navigation_all_five_pages() -> None:
    app_path = str(PROJECT_ROOT / "dashboard" / "ml_dashboard.py")
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception
    assert any("ROADGUARD ML System Overview" in h.value for h in at.title)

    nav = at.sidebar.radio[0]
    for page_label, expected_title in (
        ("2. Traffic Forecasting", "Traffic Speed Forecasting"),
        ("3. Accident Risk", "Scenario-Based Accident Risk Prediction"),
        ("4. Anomaly Detection", "Traffic Anomaly Detection"),
        ("5. Model Performance", "Consolidated Model Performance"),
    ):
        nav.set_value(page_label).run()
        assert not at.exception, f"Unhandled Streamlit exception on {page_label}: {at.exception}"
        assert any(expected_title in h.value for h in at.title)

    # Verify selecting blocked Graph WaveNet on Page 2 displays explicit blocker error cleanly
    nav.set_value("2. Traffic Forecasting").run()
    at.selectbox[0].set_value("graph_wavenet").run()
    assert not at.exception
    assert any("BLOCKED" in e.value for e in at.error)
