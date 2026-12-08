"""Tests for A30 traffic anomaly features, persistence, and detection models."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.app.ml.anomaly import (
    ANOMALY_FEATURE_NAMES,
    AnomalyModelConfig,
    apply_disruption_persistence,
    build_anomaly_feature_slice,
    fit_anomaly_baseline_stats,
    load_anomaly_model_bundle,
    score_observations_with_model,
    train_and_evaluate_anomaly_for_dataset,
)
from backend.app.ml.traffic import (
    DatasetForecastSpec,
    SUPPORTED_INPUT_FEATURES,
    compute_chronological_splits,
    prepare_panel_from_dataframe,
)


def _make_anomaly_panel(dataset_id: str = "metr_la", n_t: int = 300, n_s: int = 3):
    rng = np.random.default_rng(42)
    base_ts = pd.date_range("2024-03-01 00:00:00", periods=n_t, freq="5min")
    # Inject a 1-hour DST-like jump near t=260 to verify gap reset logic
    ts = pd.DatetimeIndex(
        [t if i < 260 else t + pd.Timedelta(minutes=60) for i, t in enumerate(base_ts)]
    )
    rows = []
    prev1 = [62.0] * n_s
    prev2 = [62.0] * n_s
    for t_idx, t_val in enumerate(ts):
        wave = 6.0 * np.sin(2.0 * np.pi * t_idx / 48.0)
        for s_idx in range(n_s):
            spd = float(max(20.0, 60.0 + wave + s_idx + rng.normal(0.0, 0.5)))
            if t_idx == 220 and s_idx == 0:
                spd = 0.0  # loop-detector outage
            if 240 <= t_idx <= 243 and s_idx == 1:
                spd = 18.0  # injected sudden disruption burst in test split
            lag1, lag2 = prev1[s_idx], prev2[s_idx]
            rows.append(
                {
                    "dataset_id": dataset_id,
                    "source_dataset": dataset_id.upper(),
                    "sensor_id": f"{dataset_id}_s{s_idx}",
                    "sensor_index": s_idx,
                    "timestamp": t_val,
                    "traffic_speed": spd,
                    "hour_sin": float(np.sin(2.0 * np.pi * t_val.hour / 24.0)),
                    "hour_cos": float(np.cos(2.0 * np.pi * t_val.hour / 24.0)),
                    "day_sin": float(np.sin(2.0 * np.pi * t_val.dayofweek / 7.0)),
                    "day_cos": float(np.cos(2.0 * np.pi * t_val.dayofweek / 7.0)),
                    "is_weekend": float(1 if t_val.dayofweek >= 5 else 0),
                    "is_rush_hour": float(1 if (7 <= t_val.hour <= 10 or 16 <= t_val.hour <= 19) else 0),
                    "speed_lag_1": lag1,
                    "speed_lag_2": lag2,
                    "speed_rolling_mean": float((spd + lag1 + lag2) / 3.0),
                    "speed_rolling_std": float(np.std([spd, lag1, lag2])),
                    "speed_change": float(spd - lag1),
                }
            )
            prev2[s_idx], prev1[s_idx] = lag1, spd
    df = pd.DataFrame(rows)
    panel = prepare_panel_from_dataframe(
        df, dataset_id=dataset_id, feature_names=SUPPORTED_INPUT_FEATURES
    )
    splits = compute_chronological_splits(len(panel.timestamps), 0.6, 0.2, 0.2)
    return panel, splits


def test_feature_outage_mask_dst_reset_and_persistence():
    panel, splits = _make_anomaly_panel()
    stats = fit_anomaly_baseline_stats(panel, train_end=splits.train_end, zero_is_outage=True)
    x_full, valid_mask, clean_trans = build_anomaly_feature_slice(
        panel, 0, len(panel.timestamps), stats, expected_interval_minutes=5, zero_is_outage=True
    )

    assert x_full.shape == (300, 3, len(ANOMALY_FEATURE_NAMES))
    # Outage at t=220, s=0 must be masked invalid and transitions at 220 & 221 reset
    assert not valid_mask[220, 0]
    assert not clean_trans[220, 0]
    assert not clean_trans[221, 0]
    # DST jump at t=260 resets clean_transition across all sensors
    assert not clean_trans[260].any()

    # Persistence check: consecutive burst (240..243) hits streak=4 -> disruption from t=242
    anom = np.zeros_like(valid_mask, dtype=bool)
    anom[240:244, 1] = True
    anom[219, 0] = True
    anom[220:222, 0] = True  # broken at t=220 outage!
    disr, streaks = apply_disruption_persistence(
        anom, valid_mask, panel.timestamps, persistence_steps=3, expected_interval_minutes=5
    )
    assert disr[242, 1] and disr[243, 1]
    assert streaks[243, 1] == 4
    # Sensor 0 streak reset across t=220 outage -> never reaches 3
    assert streaks[221, 0] == 1
    assert not disr[221, 0]


def test_train_save_load_and_detect_injected_drop(tmp_path: Path):
    panel, splits = _make_anomaly_panel()
    spec = DatasetForecastSpec(dataset_id="metr_la", source_dataset="METR-LA", zero_is_missing=True)
    cfg = AnomalyModelConfig(
        models_dir=tmp_path / "models",
        max_train_samples=500,
        lof_train_samples=200,
        lof_eval_max_samples=500,
        ae_epochs=2,
        ae_batch_size=64,
    )

    res = train_and_evaluate_anomaly_for_dataset(panel, splits, spec, cfg, save_artifacts=True)
    assert set(res["models"].keys()) == {
        "conditional_z_baseline",
        "isolation_forest",
        "local_outlier_factor",
        "autoencoder",
    }

    # Verify serialization, reload, and higher score on abrupt injected drop vs normal steady state
    for m_id in ("isolation_forest", "local_outlier_factor", "autoencoder"):
        bundle = load_anomaly_model_bundle("metr_la", m_id, models_dir=cfg.models_dir)
        assert bundle["threshold_config"]["threshold_value"] == pytest.approx(
            res["thresholds"][m_id], abs=1e-5
        )

        x_te, mask_te, _ = build_anomaly_feature_slice(
            panel, splits.val_end, splits.total_timestamps, bundle["baseline_stats"]
        )
        # Index inside test split corresponding to global t=241 (injected 18 mph drop on sensor 1)
        rel_drop = 241 - splits.val_end
        drop_vec = x_te[rel_drop : rel_drop + 1, 1, :]
        norm_vec = x_te[5:6, 2, :]
        s_drop = score_observations_with_model(m_id, bundle["estimator"], drop_vec)[0]
        s_norm = score_observations_with_model(m_id, bundle["estimator"], norm_vec)[0]
        assert s_drop > s_norm


def test_real_saved_a30_models_present_and_scorable():
    models_dir = Path("E:/PROJECTS/ROADGUARD-1/models/anomaly")
    rng = np.random.default_rng(9)
    x_dummy = rng.normal(0.0, 1.0, size=(5, len(ANOMALY_FEATURE_NAMES))).astype(np.float32)
    for ds_id in ("metr_la", "pems_bay"):
        for m_id in ("isolation_forest", "local_outlier_factor", "autoencoder"):
            bundle = load_anomaly_model_bundle(ds_id, m_id, models_dir=models_dir)
            scores = score_observations_with_model(m_id, bundle["estimator"], x_dummy)
            assert len(scores) == 5
            assert np.all(np.isfinite(scores))
