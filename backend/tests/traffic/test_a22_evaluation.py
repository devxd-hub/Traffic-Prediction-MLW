"""Tests for A22 unified traffic forecast model evaluation."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest

from backend.app.ml.traffic import (
    DatasetForecastSpec,
    ForecastingConfig,
    LSTMForecastConfig,
    SUPPORTED_INPUT_FEATURES,
    XGBoostForecastConfig,
    compute_chronological_splits,
    compute_error_breakdown,
    compute_sensor_wise_metrics,
    evaluate_dataset_aligned,
    fit_train_scaler,
    prepare_panel_from_dataframe,
    train_and_evaluate_lstm_for_dataset,
    train_and_evaluate_xgboost_for_dataset,
)
from training.traffic.evaluate_models import run_evaluate_models


def _make_synthetic_panel_and_splits(dataset_id: str = "metr_la", n_t: int = 360, n_s: int = 4, seed: int = 42):
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2024-01-01 00:00:00", periods=n_t, freq="5min", tz="UTC")
    rows = []
    base = 55.0 if dataset_id == "metr_la" else 62.0
    prev_speeds = [base] * n_s
    prev_prev_speeds = [base] * n_s
    for t_idx, t_val in enumerate(ts):
        wave = 12.0 * np.sin(2.0 * np.pi * t_idx / 48.0)
        hour_angle = 2.0 * np.pi * t_val.hour / 24.0
        day_angle = 2.0 * np.pi * t_val.dayofweek / 7.0
        for s_idx in range(n_s):
            spd = max(5.0, base + wave + s_idx * 1.5 + rng.normal(0.0, 0.8))
            if t_idx % 29 == 0 and s_idx == 0:
                spd = 0.0
            lag1 = prev_speeds[s_idx]
            lag2 = prev_prev_speeds[s_idx]
            rows.append(
                {
                    "dataset_id": dataset_id,
                    "source_dataset": dataset_id.upper(),
                    "timestamp": t_val,
                    "sensor_id": f"{dataset_id}_s{s_idx}",
                    "traffic_speed": float(spd),
                    "hour_sin": float(np.sin(hour_angle)),
                    "hour_cos": float(np.cos(hour_angle)),
                    "day_sin": float(np.sin(day_angle)),
                    "day_cos": float(np.cos(day_angle)),
                    "is_weekend": float(1.0 if t_val.dayofweek >= 5 else 0.0),
                    "is_rush_hour": float(1.0 if (7 <= t_val.hour <= 10 or 16 <= t_val.hour <= 19) else 0.0),
                    "speed_lag_1": float(lag1),
                    "speed_lag_2": float(lag2),
                    "speed_rolling_mean": float((spd + lag1 + lag2) / 3.0),
                    "speed_rolling_std": float(np.std([spd, lag1, lag2])),
                    "speed_change": float(spd - lag1),
                }
            )
            prev_prev_speeds[s_idx] = lag1
            prev_speeds[s_idx] = spd
    df = pd.DataFrame(rows)
    panel = prepare_panel_from_dataframe(
        df, dataset_id=dataset_id, feature_names=SUPPORTED_INPUT_FEATURES
    )
    splits = compute_chronological_splits(len(panel.timestamps), train_ratio=0.6, val_ratio=0.2, test_ratio=0.2)
    scaler = fit_train_scaler(panel.data, panel.feature_names, train_end=splits.train_end, zero_is_missing=True)
    return panel, splits, scaler


def test_compute_sensor_wise_metrics_and_low_coverage():
    y_true = np.array(
        [
            [50.0, 40.0, 0.0, 60.0],
            [52.0, 42.0, 0.0, 62.0],
            [54.0, 44.0, 0.0, 64.0],
            [56.0, 46.0, 30.0, 66.0],
        ],
        dtype=np.float64,
    )
    y_pred = np.array(
        [
            [51.0, 42.0, 10.0, 60.0],
            [51.0, 40.0, 10.0, 62.0],
            [55.0, 46.0, 10.0, 64.0],
            [55.0, 44.0, 28.0, 66.0],
        ],
        dtype=np.float64,
    )
    sids = ["s0", "s1", "s2_lowcov", "s3_perfect"]
    res = compute_sensor_wise_metrics(y_true, y_pred, sids, zero_is_missing=True)

    assert res["evaluated_sensors"] == 4
    assert res["low_coverage_sensors_count"] == 1
    assert res["low_coverage_sensors"] == ["s2_lowcov"]
    assert res["best_5_sensors"][0]["sensor_id"] == "s3_perfect"
    assert res["best_5_sensors"][0]["mae"] == pytest.approx(0.0)
    assert res["worst_5_sensors"][-1]["sensor_id"] in {"s1", "s2_lowcov"}
    assert res["mae_distribution"]["min"] == pytest.approx(0.0)
    assert res["mae_distribution"]["max"] == pytest.approx(2.0)

    # All invalid matrix returns evaluated_sensors == 0
    zero_res = compute_sensor_wise_metrics(np.zeros((3, 2)), np.ones((3, 2)), ["a", "b"], zero_is_missing=True)
    assert zero_res["evaluated_sensors"] == 0

    # Invalid shape / types
    with pytest.raises(ValueError):
        compute_sensor_wise_metrics(y_true, y_pred[:, :2], sids)
    with pytest.raises(TypeError):
        compute_sensor_wise_metrics([[1.0]], [[1.0]], ["a"])  # type: ignore[arg-type]


def test_compute_error_breakdown_regimes_time_and_origin_dropout():
    ts = pd.date_range("2024-01-05 08:00:00", periods=4, freq="24h", tz="UTC")
    # Jan 5 = Friday (weekday, hour=8 rush hour), Jan 6 = Sat (weekend), Jan 7 = Sun (weekend), Jan 8 = Mon (weekday)
    y_true = np.array(
        [
            [25.0, 60.0],
            [45.0, 65.0],
            [30.0, 58.0],
            [0.0, 40.0],
        ],
        dtype=np.float64,
    )
    y_pred = y_true + 2.0
    origin_speed = np.array(
        [
            [0.0, 58.0],
            [44.0, 64.0],
            [32.0, 57.0],
            [10.0, 39.0],
        ],
        dtype=np.float64,
    )

    bd = compute_error_breakdown(y_true, y_pred, origin_speed, ts, zero_is_missing=True)
    assert bd["by_traffic_regime"]["congested_lt_35mph"]["samples"] == 2
    assert bd["by_traffic_regime"]["moderate_35_to_55mph"]["samples"] == 2
    assert bd["by_traffic_regime"]["free_flow_ge_55mph"]["samples"] == 3
    assert bd["by_traffic_regime"]["congested_lt_35mph"]["mae"] == pytest.approx(2.0)

    assert bd["by_time_period"]["rush_hour"]["samples"] == 7
    assert bd["by_time_period"]["off_peak"]["samples"] == 0
    assert bd["by_time_period"]["weekend"]["samples"] == 4
    assert bd["by_time_period"]["weekday"]["samples"] == 3

    assert bd["by_origin_data_quality"]["origin_zero_dropout"]["samples"] == 1
    assert bd["by_origin_data_quality"]["origin_valid_nonzero"]["samples"] == 6

    with pytest.raises(ValueError):
        compute_error_breakdown(y_true, y_pred, origin_speed[:2], ts)
    with pytest.raises(ValueError):
        compute_error_breakdown(y_true, y_pred, origin_speed, ts[:2])


def test_aligned_evaluation_and_report_generation(tmp_path: Path):
    fcfg = ForecastingConfig(
        history_window_steps=12,
        horizons_minutes=(15, 30),
        splits_dir=tmp_path / "splits",
        metadata_dir=tmp_path / "metadata",
        reports_dir=tmp_path / "reports",
        dataset_specs={
            "metr_la": DatasetForecastSpec(
                dataset_id="metr_la",
                source_dataset="METR-LA",
                sampling_interval_minutes=5,
                zero_is_missing=True,
                seasonal_period_minutes=60,
            ),
            "pems_bay": DatasetForecastSpec(
                dataset_id="pems_bay",
                source_dataset="PEMS-BAY",
                sampling_interval_minutes=5,
                zero_is_missing=True,
                seasonal_period_minutes=60,
            ),
        },
    )

    xgb_dir = tmp_path / "models" / "xgboost"
    lstm_dir = tmp_path / "models" / "lstm"
    xgb_cfg = XGBoostForecastConfig(n_estimators=8, max_depth=3, early_stopping_rounds=3, models_dir=xgb_dir)
    lstm_cfg = LSTMForecastConfig(
        epochs=2,
        batch_size=32,
        lstm_units_1=8,
        lstm_units_2=0,
        dense_units=8,
        early_stopping_patience=2,
        models_dir=lstm_dir,
    )

    panels = {}
    for ds_id, spec in fcfg.dataset_specs.items():
        panel, splits, scaler = _make_synthetic_panel_and_splits(ds_id, seed=10 if ds_id == "metr_la" else 20)
        panels[ds_id] = (panel, splits, scaler)
        train_and_evaluate_xgboost_for_dataset(panel, splits, scaler, fcfg, spec, xgb_cfg)
        train_and_evaluate_lstm_for_dataset(panel, splits, scaler, fcfg, spec, lstm_cfg)

    # Verify single-dataset aligned sample parity and reproducibility
    p_m, s_m, sc_m = panels["metr_la"]
    res1 = evaluate_dataset_aligned(
        p_m, s_m, sc_m, fcfg, fcfg.dataset_specs["metr_la"], xgb_models_dir=xgb_dir, lstm_models_dir=lstm_dir
    )
    res2 = evaluate_dataset_aligned(
        p_m, s_m, sc_m, fcfg, fcfg.dataset_specs["metr_la"], xgb_models_dir=xgb_dir, lstm_models_dir=lstm_dir
    )

    assert res1["aligned_test_period"]["warm_up_skipped_steps"] == 11
    for h_key in ("15min", "30min"):
        h_rows = [r for r in res1["comparison_rows"] if r["Horizon"] == h_key]
        models_present = {r["Model"] for r in h_rows}
        assert models_present == {
            "Persistence",
            "Historical Mean",
            "Seasonal Naive (24h)",
            "XGBoost",
            "LSTM (Multi-Horizon)",
        }
        # Exact identical sample counts and masked counts across all 5 models
        eval_counts = {r["Evaluated_Samples"] for r in h_rows}
        masked_counts = {r["Masked_Samples"] for r in h_rows}
        assert len(eval_counts) == 1
        assert len(masked_counts) == 1

    assert res1["horizons"]["15min"]["models"]["XGBoost"]["metrics"] == res2["horizons"]["15min"]["models"]["XGBoost"]["metrics"]
    assert res1["horizons"]["15min"]["models"]["LSTM (Multi-Horizon)"]["metrics"] == res2["horizons"]["15min"]["models"]["LSTM (Multi-Horizon)"]["metrics"]

    # Save prepared splits for run_evaluate_models integration check via monkeypatch of loaders or direct splits
    # Test run_evaluate_models by mocking run_unified_model_evaluation output -> verifies CSV/JSON/Markdown creation cleanly
    import training.traffic.evaluate_models as em_mod

    orig_fn = em_mod.run_unified_model_evaluation
    try:
        res_p, res_s, res_sc = panels["pems_bay"]
        p_eval = evaluate_dataset_aligned(
            res_p, res_s, res_sc, fcfg, fcfg.dataset_specs["pems_bay"], xgb_models_dir=xgb_dir, lstm_models_dir=lstm_dir
        )
        fake_unified = {
            "generated_at_utc": "2026-01-01T00:00:00+00:00",
            "evaluation_policy": {
                "target_variable": "traffic_speed",
                "unit": "mph",
                "missing_value_policy": "0.0 dropouts excluded",
                "alignment_note": "Aligned slice",
            },
            "graph_model_status": {
                "model": "Graph WaveNet (A21)",
                "status": "BLOCKED",
                "blocking_reasons": ["Missing sensor coordinates"],
            },
            "comparison_rows": res1["comparison_rows"] + p_eval["comparison_rows"],
            "datasets": {"metr_la": res1, "pems_bay": p_eval},
        }
        em_mod.run_unified_model_evaluation = lambda forecast_cfg=None: fake_unified
        out = run_evaluate_models(fcfg)
    finally:
        em_mod.run_unified_model_evaluation = orig_fn

    csv_file = Path(out["model_comparison_csv"])
    json_file = Path(out["model_comparison_json"])
    md_file = Path(out["evaluation_report_md"])
    assert csv_file.exists() and csv_file.stat().st_size > 0
    assert json_file.exists() and json_file.stat().st_size > 0
    assert md_file.exists() and md_file.stat().st_size > 0

    df_csv = pd.read_csv(csv_file)
    assert set(df_csv["Dataset_ID"].unique()) == {"metr_la", "pems_bay"}
    assert set(df_csv["Horizon"].unique()) == {"15min", "30min"}

    parsed_json = json.loads(json_file.read_text(encoding="utf-8"))
    assert parsed_json["graph_model_status"]["status"] == "BLOCKED"

    md_text = md_file.read_text(encoding="utf-8")
    assert "Graph WaveNet (A21)" in md_text
    assert "BLOCKED" in md_text
