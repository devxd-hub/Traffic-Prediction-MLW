"""Tests for ROADGUARD unified local ML CLI runner (`training/ml_runner.py`)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest

from training import ml_runner

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_cli_subprocess_help_and_list_and_status() -> None:
    res_help = subprocess.run(
        [sys.executable, "-B", "-m", "training.ml_runner", "--help"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_help.returncode == 0
    assert "predict-traffic" in res_help.stdout
    assert "detect-anomaly" in res_help.stdout

    code_st = ml_runner.main(["status", "--strict"])
    assert code_st == 0

    code_ls = ml_runner.main(["list"])
    assert code_ls == 0


def test_print_sample_inputs(capsys: pytest.CaptureFixture[str]) -> None:
    for subcmd in ("predict-traffic", "predict-risk", "detect-anomaly"):
        code = ml_runner.main([subcmd, "--print-sample-input"])
        assert code == 0
        out = capsys.readouterr().out
        parsed = json.loads(out)
        assert isinstance(parsed, dict)


def test_predict_traffic_held_out_and_user_json_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_json = tmp_path / "traffic_pred.json"
    out_csv = tmp_path / "traffic_pred.csv"
    code = ml_runner.main([
        "predict-traffic",
        "--dataset", "metr_la",
        "--model", "xgboost",
        "--horizon", "15",
        "--test-index", "0",
        "--test-slice-len", "2",
        "--output-json", str(out_json),
        "--output-csv", str(out_csv),
    ])
    assert code == 0
    assert out_json.exists() and out_csv.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["data_source"] == "HELD_OUT_TEST_SAMPLE"
    assert payload["count"] == 2
    assert payload["slice_metrics"] is not None
    df_csv = pd.read_csv(out_csv)
    assert len(df_csv) == 2

    # User JSON real inference
    user_json = tmp_path / "traffic_user.json"
    user_json.write_text(json.dumps(ml_runner._sample_traffic_payload("metr_la")), encoding="utf-8")
    user_out = tmp_path / "traffic_user_out.json"
    assert ml_runner.main([
        "predict-traffic",
        "--dataset", "metr_la",
        "--model", "xgboost",
        "--horizon", "30",
        "--input-json", str(user_json),
        "--output-json", str(user_out),
    ]) == 0
    assert json.loads(user_out.read_text(encoding="utf-8"))["data_source"] == "REAL_MODEL_USER_INPUT"

    # Persistence smoke test
    assert ml_runner.main([
        "predict-traffic", "--dataset", "pems_bay", "--model", "persistence", "--smoke"
    ]) == 0
    out_p = capsys.readouterr().out
    assert "SYNTHETIC_SMOKE_TEST" in out_p

    # Blocked Graph WaveNet must fail cleanly with exit != 0
    code_gw = ml_runner.main(["predict-traffic", "--dataset", "metr_la", "--model", "graph_wavenet"])
    assert code_gw == 1
    err_gw = capsys.readouterr().err
    assert "BLOCKED" in err_gw

    # Missing file & invalid slice must fail cleanly
    assert ml_runner.main(["predict-traffic", "--input-json", str(tmp_path / "missing.json")]) == 1
    assert ml_runner.main(["predict-traffic", "--test-index", "9999999"]) == 1


def test_predict_risk_test_row_cli_json_and_validation_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_json = tmp_path / "risk_test.json"
    assert ml_runner.main([
        "predict-risk",
        "--model", "logistic_regression",
        "--test-index", "0",
        "--output-json", str(out_json),
    ]) == 0
    res = json.loads(out_json.read_text(encoding="utf-8"))
    assert res["data_source"] == "HELD_OUT_TEST_SAMPLE"
    assert res["predictions"][0]["actual_label"] in (0, 1)
    assert "NOT_CALIBRATED" in res["predictions"][0]["calibration_status"]

    # User JSON across logistic_regression, random_forest, and xgboost comparators
    user_in = tmp_path / "risk_user.json"
    sample = ml_runner._sample_risk_payload()
    user_in.write_text(json.dumps(sample), encoding="utf-8")
    for m_id in ("logistic_regression", "random_forest", "xgboost"):
        out_m = tmp_path / f"risk_{m_id}.json"
        assert ml_runner.main([
            "predict-risk",
            "--model", m_id,
            "--input-json", str(user_in),
            "--output-json", str(out_m),
        ]) == 0
        pred = json.loads(out_m.read_text(encoding="utf-8"))["predictions"][0]
        assert pred["model_name"] == m_id
        assert 0.0 <= pred["relative_risk_score"] <= 1.0

    # Complete CLI flags succeed
    assert ml_runner.main([
        "predict-risk",
        "--weather", "Rainy",
        "--road-type", "Highway",
        "--time-of-day", "Evening",
        "--traffic-density", "2.0",
        "--speed-limit", "80.0",
        "--number-of-vehicles", "4.0",
        "--driver-alcohol", "0.0",
        "--road-condition", "Wet",
        "--vehicle-type", "Car",
        "--driver-age", "28.0",
        "--driver-experience", "5.0",
        "--road-light-condition", "Artificial Light",
    ]) == 0

    # Partial CLI flags must reject instead of fabricating missing values
    assert ml_runner.main(["predict-risk", "--weather", "Rainy"]) == 1
    assert "Missing required fields" in capsys.readouterr().err

    # Invalid domain relationship (experience > age) must reject
    bad_in = tmp_path / "bad_risk.json"
    bad_sample = dict(sample)
    bad_sample["Driver_Experience"] = 50.0
    bad_in.write_text(json.dumps(bad_sample), encoding="utf-8")
    assert ml_runner.main(["predict-risk", "--input-json", str(bad_in)]) == 1


def test_detect_anomaly_held_out_user_json_outage_and_comparator(tmp_path: Path) -> None:
    out_test = tmp_path / "anom_test.json"
    assert ml_runner.main([
        "detect-anomaly",
        "--dataset", "metr_la",
        "--model", "isolation_forest",
        "--test-index", "0",
        "--window-steps", "3",
        "--output-json", str(out_test),
    ]) == 0
    data_t = json.loads(out_test.read_text(encoding="utf-8"))
    assert data_t["data_source"] == "HELD_OUT_TEST_SAMPLE"
    assert len(data_t["events"]) == 3

    # User JSON time series shock
    shock_in = tmp_path / "anom_shock.json"
    shock_in.write_text(json.dumps(ml_runner._sample_anomaly_payload("metr_la")), encoding="utf-8")
    shock_out = tmp_path / "anom_shock_out.json"
    assert ml_runner.main([
        "detect-anomaly",
        "--dataset", "metr_la",
        "--model", "isolation_forest",
        "--input-json", str(shock_in),
        "--output-json", str(shock_out),
    ]) == 0
    ev_shock = json.loads(shock_out.read_text(encoding="utf-8"))["events"][0]
    assert ev_shock["data_source"] == "REAL_MODEL_USER_INPUT"
    assert ev_shock["detection_status"] == "STATISTICAL_ANOMALY"

    # Zero-speed telemetry outage handling must exclude outage cleanly (no false alarm)
    outage_in = tmp_path / "anom_outage.json"
    outage_in.write_text(json.dumps({
        "dataset_id": "metr_la",
        "sensor_id": "773869",
        "timestamp": "2012-06-10T08:55:00",
        "observed_speed_mph": 0.0,
    }), encoding="utf-8")
    outage_out = tmp_path / "anom_outage_out.json"
    assert ml_runner.main([
        "detect-anomaly",
        "--dataset", "metr_la",
        "--model", "conditional_z_baseline",
        "--input-json", str(outage_in),
        "--output-json", str(outage_out),
    ]) == 0
    ev_outage = json.loads(outage_out.read_text(encoding="utf-8"))["events"][0]
    assert ev_outage["detection_status"] == "SENSOR_OUTAGE_EXCLUDED"
    assert ev_outage["anomaly_score"] is None


def test_evaluate_show_saved_and_live_risk_scope(tmp_path: Path) -> None:
    assert ml_runner.main(["evaluate", "--scope", "all", "--show-saved"]) == 0

    eval_out = tmp_path / "eval_risk"
    assert ml_runner.main([
        "evaluate",
        "--scope", "accident_risk",
        "--out-dir", str(eval_out),
    ]) == 0
    assert (eval_out / "accident_risk_evaluation.json").exists()
    assert (eval_out / "accident_risk_evaluation.csv").exists()
    assert (eval_out / "accident_risk_evaluation.md").exists()
