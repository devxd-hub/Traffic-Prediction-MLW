"""Tests for A23 reusable traffic forecast inference module."""

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import pytest

from backend.app.ml.traffic import (
    ArtifactCompatibilityError,
    ArtifactNotFoundError,
    DatasetForecastSpec,
    ForecastPrediction,
    ForecastRequest,
    ForecastValidationError,
    ForecastingConfig,
    HistoricalObservation,
    SUPPORTED_INPUT_FEATURES,
    TrafficForecastEngine,
    XGBOOST_FEATURE_NAMES,
    XGBoostForecastConfig,
    build_feature_matrix_for_slice,
    compute_chronological_splits,
    fit_train_scaler,
    load_dataset_inference_bundle,
    load_inference_engine,
    predict_on_feature_tensor,
    predict_traffic_speed,
    predict_traffic_speed_batch,
    prepare_panel_from_dataframe,
    train_and_evaluate_xgboost_for_dataset,
)


def _build_fixture_models(tmp_path: Path, dataset_ids: tuple = ("metr_la", "pems_bay")):
    models_dir = tmp_path / "models" / "xgboost"
    sensor_rows: List[Dict[str, object]] = []
    panels: Dict[str, object] = {}
    scalers: Dict[str, Dict[str, Dict[str, float]]] = {}
    splits_map: Dict[str, object] = {}

    fcfg = ForecastingConfig(
        history_window_steps=12,
        horizons_minutes=(15, 30, 60),
        splits_dir=tmp_path / "splits",
        metadata_dir=tmp_path / "metadata",
        reports_dir=tmp_path / "reports",
        dataset_specs={
            ds_id: DatasetForecastSpec(
                dataset_id=ds_id,
                source_dataset=ds_id.upper(),
                sampling_interval_minutes=5,
                zero_is_missing=True,
                seasonal_period_minutes=60,
            )
            for ds_id in dataset_ids
        },
    )
    xgb_cfg = XGBoostForecastConfig(
        n_estimators=10,
        max_depth=3,
        early_stopping_rounds=3,
        models_dir=models_dir,
    )

    for ds_idx, ds_id in enumerate(dataset_ids):
        rng = np.random.default_rng(100 + ds_idx)
        n_t, n_s = 320, 3
        ts = pd.date_range("2024-02-01 00:00:00", periods=n_t, freq="5min")
        rows = []
        base = 52.0 + ds_idx * 10.0
        prev1 = [base] * n_s
        prev2 = [base] * n_s
        hist_buf = [[base] for _ in range(n_s)]

        for t_idx, t_val in enumerate(ts):
            wave = 10.0 * np.sin(2.0 * np.pi * t_idx / 48.0)
            h_angle = 2.0 * np.pi * t_val.hour / 24.0
            d_angle = 2.0 * np.pi * t_val.dayofweek / 7.0
            for s_idx in range(n_s):
                spd = float(max(5.0, base + wave + s_idx * 2.0 + rng.normal(0.0, 0.5)))
                if t_idx == n_t - 5 and s_idx == 1:
                    spd = 0.0  # test 0.0 origin dropout parity
                lag1 = prev1[s_idx]
                lag2 = prev2[s_idx]
                lag_window = hist_buf[s_idx][-12:] if t_idx > 0 else [spd]
                rmean = float(np.mean(lag_window)) if t_idx > 0 else spd
                rstd = float(np.std(lag_window, ddof=0)) if len(lag_window) >= 2 else 0.0
                sid = f"{ds_id}_sensor_{s_idx}"
                rows.append(
                    {
                        "dataset_id": ds_id,
                        "source_dataset": ds_id.upper(),
                        "sensor_id": sid,
                        "sensor_index": s_idx,
                        "timestamp": t_val,
                        "traffic_speed": spd,
                        "hour_sin": float(np.float32(np.sin(h_angle))),
                        "hour_cos": float(np.float32(np.cos(h_angle))),
                        "day_sin": float(np.float32(np.sin(d_angle))),
                        "day_cos": float(np.float32(np.cos(d_angle))),
                        "is_weekend": float(1 if t_val.dayofweek >= 5 else 0),
                        "is_rush_hour": float(
                            1 if (7 <= t_val.hour <= 10 or 16 <= t_val.hour <= 19) else 0
                        ),
                        "speed_lag_1": float(lag1),
                        "speed_lag_2": float(lag2),
                        "speed_rolling_mean": rmean,
                        "speed_rolling_std": rstd,
                        "speed_change": float(spd - lag1),
                    }
                )
                prev2[s_idx] = lag1
                prev1[s_idx] = spd
                hist_buf[s_idx].append(spd)

        for s_idx in range(n_s):
            sensor_rows.append(
                {
                    "dataset_id": ds_id,
                    "sensor_id": f"{ds_id}_sensor_{s_idx}",
                    "sensor_index": s_idx,
                    "road_id": None,
                }
            )

        df = pd.DataFrame(rows)
        panel = prepare_panel_from_dataframe(
            df, dataset_id=ds_id, feature_names=SUPPORTED_INPUT_FEATURES
        )
        splits = compute_chronological_splits(len(panel.timestamps), 0.6, 0.2, 0.2)
        scaler = fit_train_scaler(panel.data, panel.feature_names, splits.train_end, True)
        train_and_evaluate_xgboost_for_dataset(
            panel, splits, scaler, fcfg, fcfg.dataset_specs[ds_id], xgb_cfg
        )
        panels[ds_id] = panel
        scalers[ds_id] = scaler
        splits_map[ds_id] = splits

    inv_path = tmp_path / "sensor_metadata_inventory.csv"
    pd.DataFrame(sensor_rows).to_csv(inv_path, index=False)
    return models_dir, inv_path, panels, scalers, splits_map


def _history_from_panel(panel, sensor_idx: int, end_pos: int, length: int = 13) -> List[HistoricalObservation]:
    speed_idx = panel.speed_index
    start = end_pos - length + 1
    return [
        HistoricalObservation(
            timestamp=panel.timestamps[i],
            traffic_speed=float(panel.data[i, sensor_idx, speed_idx]),
        )
        for i in range(start, end_pos + 1)
    ]


def test_model_loading_and_artifact_errors(tmp_path: Path):
    models_dir, inv_path, _, _, _ = _build_fixture_models(tmp_path, dataset_ids=("metr_la",))

    bundle = load_dataset_inference_bundle(
        "metr_la", models_dir=models_dir, sensor_inventory_path=inv_path
    )
    assert bundle.dataset_id == "metr_la"
    assert sorted(bundle.models_by_horizon.keys()) == [15, 30, 60]
    assert bundle.feature_order == XGBOOST_FEATURE_NAMES
    assert len(bundle.sensor_index_map) == 3
    assert bundle.verified_road_map == {}

    engine = load_inference_engine(models_dir=models_dir, preload_datasets=())
    engine.sensor_inventory_path = inv_path
    info = engine.get_model_info("metr_la")
    assert info["selected_model"] == "XGBoost"
    assert info["supported_horizons_minutes"] == [15, 30, 60]

    # Missing model binary
    (models_dir / "metr_la" / "xgb_horizon_30min.ubj").unlink()
    with pytest.raises(ArtifactNotFoundError, match="30min"):
        load_dataset_inference_bundle("metr_la", models_dir=models_dir, sensor_inventory_path=inv_path)

    # Corrupt model binary
    (models_dir / "metr_la" / "xgb_horizon_30min.ubj").write_bytes(b"corrupt-binary")
    with pytest.raises(ArtifactCompatibilityError):
        load_dataset_inference_bundle("metr_la", models_dir=models_dir, sensor_inventory_path=inv_path)

    # Mismatched feature_list ordering
    fl_path = models_dir / "metr_la" / "feature_list.json"
    reversed_feats = list(reversed(XGBOOST_FEATURE_NAMES))
    fl_path.write_text(json.dumps(reversed_feats), encoding="utf-8")
    with pytest.raises(ArtifactCompatibilityError, match="Feature order mismatch"):
        load_dataset_inference_bundle("metr_la", models_dir=models_dir, sensor_inventory_path=inv_path)

    # Missing dataset directory
    with pytest.raises(ArtifactNotFoundError):
        load_dataset_inference_bundle("unknown_city", models_dir=models_dir, sensor_inventory_path=inv_path)


def test_input_validation_errors_and_feature_order(tmp_path: Path):
    models_dir, inv_path, panels, _, _ = _build_fixture_models(tmp_path, dataset_ids=("metr_la",))
    engine = TrafficForecastEngine(models_dir=models_dir, sensor_inventory_path=inv_path)
    panel = panels["metr_la"]
    hist_13 = _history_from_panel(panel, sensor_idx=0, end_pos=250, length=13)
    origin_ts = panel.timestamps[250]

    # Unsupported horizon
    with pytest.raises(ForecastValidationError, match="Unsupported forecast horizon"):
        engine.predict(
            ForecastRequest("metr_la", "metr_la_sensor_0", 45, origin_ts, hist_13)
        )

    # Boolean horizon rejected
    with pytest.raises(ForecastValidationError):
        engine.predict(
            ForecastRequest("metr_la", "metr_la_sensor_0", True, origin_ts, hist_13)  # type: ignore[arg-type]
        )

    # Invalid timestamp format
    with pytest.raises(ForecastValidationError, match="Invalid timestamp"):
        engine.predict(
            ForecastRequest("metr_la", "metr_la_sensor_0", 15, "not-a-date", hist_13)
        )

    # Insufficient historical observations (< 12)
    with pytest.raises(ForecastValidationError, match="Insufficient historical observations"):
        engine.predict(
            ForecastRequest("metr_la", "metr_la_sensor_0", 15, origin_ts, hist_13[-6:])
        )

    # Gap in historical observations (missing step)
    gapped = list(hist_13)
    gapped.pop(5)
    with pytest.raises(ForecastValidationError, match="Missing historical observation"):
        engine.predict(
            ForecastRequest("metr_la", "metr_la_sensor_0", 15, origin_ts, gapped)
        )

    # NaN / missing speed value
    with_nan = list(hist_13)
    with_nan[3] = HistoricalObservation(with_nan[3].timestamp, float("nan"))
    with pytest.raises(ForecastValidationError, match="Out-of-range"):
        engine.predict(
            ForecastRequest("metr_la", "metr_la_sensor_0", 15, origin_ts, with_nan)
        )

    # Future leakage in observations
    future_obs = list(hist_13[1:]) + [
        HistoricalObservation(origin_ts + pd.Timedelta(minutes=5), 55.0)
    ]
    with pytest.raises(ForecastValidationError, match="Future information leakage"):
        engine.predict(
            ForecastRequest("metr_la", "metr_la_sensor_0", 15, origin_ts, future_obs)
        )

    # Unknown sensor_id & fabricated road_id
    with pytest.raises(ForecastValidationError, match="Unknown sensor_id"):
        engine.predict(
            ForecastRequest("metr_la", "nonexistent_sensor", 15, origin_ts, hist_13)
        )
    with pytest.raises(ForecastValidationError, match="Unverified road_id"):
        engine.predict(
            ForecastRequest("metr_la", "metr_la_sensor_0", 15, origin_ts, hist_13, road_id="fake_road_1")
        )

    # Wrong pre-engineered feature ordering
    valid_feats = {name: 1.0 for name in XGBOOST_FEATURE_NAMES}
    valid_feats["sensor_index"] = 0.0
    wrong_order = list(reversed(XGBOOST_FEATURE_NAMES))
    with pytest.raises(ForecastValidationError, match="Feature ordering mismatch"):
        engine.predict(
            ForecastRequest(
                dataset_id="metr_la",
                sensor_id="metr_la_sensor_0",
                forecast_horizon_minutes=15,
                timestamp=origin_ts,
                engineered_features=valid_feats,
                engineered_feature_order=wrong_order,
            )
        )


def test_preprocessing_consistency_batch_and_repeated_inference(tmp_path: Path):
    models_dir, inv_path, panels, scalers, splits_map = _build_fixture_models(
        tmp_path, dataset_ids=("metr_la", "pems_bay")
    )
    engine = TrafficForecastEngine(models_dir=models_dir, sensor_inventory_path=inv_path)

    # 1. Verify exact preprocessing & prediction parity with A19 build_feature_matrix_for_slice
    # Check both clean origin (pos=260, sensor=0) and zero-dropout origin (pos=315, sensor=1)
    p_metr = panels["metr_la"]
    bundle = engine.load_dataset("metr_la")
    x_full = build_feature_matrix_for_slice(
        p_metr, 0, len(p_metr.timestamps), scalers["metr_la"], zero_is_missing=True
    )
    batch_preds_ref = predict_on_feature_tensor(bundle.models_by_horizon[15], x_full)

    for s_idx, pos in ((0, 260), (1, 315)):
        hist = _history_from_panel(p_metr, sensor_idx=s_idx, end_pos=pos, length=13)
        pred_obj = engine.predict(
            ForecastRequest(
                dataset_id="metr_la",
                sensor_id=f"metr_la_sensor_{s_idx}",
                forecast_horizon_minutes=15,
                timestamp=p_metr.timestamps[pos],
                historical_observations=hist,
            )
        )
        assert isinstance(pred_obj, ForecastPrediction)
        assert pred_obj.predicted_value == pytest.approx(
            round(float(batch_preds_ref[pos, s_idx]), 4), abs=1e-4
        )
        assert pred_obj.road_id is None
        assert pred_obj.target_name == "traffic_speed"
        assert pred_obj.target_unit == "mph"
        assert pred_obj.model_name == "XGBoost"
        assert pred_obj.prediction_status == "OK"
        assert pred_obj.forecast_timestamp == (
            p_metr.timestamps[pos] + pd.Timedelta(minutes=15)
        ).isoformat()
        payload = pred_obj.to_dict()
        assert len(payload) == 14

    # 2. Repeated inference consistency & bundle cache reuse
    req_rep = ForecastRequest(
        dataset_id="metr_la",
        sensor_id="metr_la_sensor_0",
        forecast_horizon_minutes=60,
        timestamp=p_metr.timestamps[260],
        historical_observations=_history_from_panel(p_metr, 0, 260, length=13),
    )
    r1 = predict_traffic_speed(req_rep, engine=engine)
    r2 = predict_traffic_speed(req_rep, engine=engine)
    assert r1.predicted_value == r2.predicted_value
    assert r1.prediction_id != r2.prediction_id

    # 3. Batch inference across mixed datasets and horizons preserves order
    p_pems = panels["pems_bay"]
    batch_reqs = [
        ForecastRequest("pems_bay", "pems_bay_sensor_2", 60, p_pems.timestamps[265], _history_from_panel(p_pems, 2, 265, 13)),
        ForecastRequest("metr_la", "metr_la_sensor_0", 30, p_metr.timestamps[260], _history_from_panel(p_metr, 0, 260, 13)),
        ForecastRequest("pems_bay", "pems_bay_sensor_1", 15, p_pems.timestamps[265], _history_from_panel(p_pems, 1, 265, 13)),
    ]
    batch_out = predict_traffic_speed_batch(batch_reqs, engine=engine)
    assert [o.dataset_id for o in batch_out] == ["pems_bay", "metr_la", "pems_bay"]
    assert [o.forecast_horizon_minutes for o in batch_out] == [60, 30, 15]
    for req_i, out_i in zip(batch_reqs, batch_out):
        single = engine.predict(req_i)
        assert out_i.predicted_value == single.predicted_value


def test_explicit_baseline_fallback_only_when_configured(tmp_path: Path):
    _, inv_path, panels, _, _ = _build_fixture_models(tmp_path, dataset_ids=("metr_la",))
    missing_dir = tmp_path / "does_not_exist"
    panel = panels["metr_la"]
    hist = _history_from_panel(panel, sensor_idx=0, end_pos=250, length=13)
    req = ForecastRequest("metr_la", "metr_la_sensor_0", 15, panel.timestamps[250], hist, sensor_index=0)

    # Default engine MUST error when model artifacts are missing
    strict_engine = TrafficForecastEngine(
        models_dir=missing_dir, sensor_inventory_path=inv_path, allow_baseline_fallback=False
    )
    with pytest.raises(ArtifactNotFoundError):
        strict_engine.predict(req)

    # Explicit fallback engine clearly marks output as Persistence fallback
    fb_engine = TrafficForecastEngine(
        models_dir=missing_dir, sensor_inventory_path=inv_path, allow_baseline_fallback=True
    )
    fb_pred = fb_engine.predict(req)
    assert fb_pred.prediction_status == "BASELINE_FALLBACK"
    assert "Persistence" in fb_pred.model_name
    assert fb_pred.predicted_value == pytest.approx(round(float(hist[-1].traffic_speed), 4), abs=1e-4)
