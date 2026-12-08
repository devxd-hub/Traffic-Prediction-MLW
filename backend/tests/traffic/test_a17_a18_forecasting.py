"""Unit tests for ROADGUARD A17 & A18 — Forecasting Objective, Data Prep, and Baselines."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from backend.app.ml.traffic.baselines import (
    compute_forecast_metrics,
    evaluate_baselines_for_dataset,
    fit_historical_mean,
    predict_persistence,
    predict_seasonal_naive,
)
from backend.app.ml.traffic.forecasting_config import (
    SUPPORTED_INPUT_FEATURES,
    DatasetForecastSpec,
    ForecastingConfig,
)
from backend.app.ml.traffic.forecasting_data import (
    build_horizon_targets,
    build_windowed_samples,
    compute_chronological_splits,
    fit_train_scaler,
    prepare_forecasting_dataset,
    prepare_panel_from_dataframe,
)


def _make_synthetic_harmonized_df() -> pd.DataFrame:
    """Create deterministic 5-min synthetic DataFrame with 2 datasets sharing sensor '1001'."""
    ts = pd.date_range("2025-01-01 00:00:00", periods=400, freq="5min")
    rows = []
    for ds_id, base_speed in (("metr_la", 50.0), ("pems_bay", 70.0)):
        for s_idx, sid in enumerate(("1001", "1002")):
            for t_i, t_val in enumerate(ts):
                speed = base_speed + s_idx * 5.0 + float(np.sin(2.0 * np.pi * t_i / 288.0) * 4.0)
                if ds_id == "metr_la" and sid == "1001" and t_i == 350:
                    speed = 0.0  # simulated dropout in test split
                rows.append(
                    {
                        "dataset_id": ds_id,
                        "source_dataset": ds_id.upper(),
                        "sensor_id": sid,
                        "sensor_index": s_idx,
                        "timestamp": t_val,
                        "traffic_speed": speed,
                        "hour_sin": float(np.sin(2.0 * np.pi * t_val.hour / 24.0)),
                        "hour_cos": float(np.cos(2.0 * np.pi * t_val.hour / 24.0)),
                        "day_sin": float(np.sin(2.0 * np.pi * t_val.dayofweek / 7.0)),
                        "day_cos": float(np.cos(2.0 * np.pi * t_val.dayofweek / 7.0)),
                        "is_weekend": int(t_val.dayofweek >= 5),
                        "is_rush_hour": int(7 <= t_val.hour <= 10),
                        "speed_lag_1": speed,
                        "speed_lag_2": speed,
                        "speed_rolling_mean": speed,
                        "speed_rolling_std": 0.5,
                        "speed_change": 0.0,
                    }
                )
    df = pd.DataFrame(rows)
    # Shuffle rows intentionally to verify chronological sorting restores exact order
    return df.sample(frac=1.0, random_state=42).reset_index(drop=True)


class TestA17A18Forecasting(unittest.TestCase):
    """Test suite covering A17 data prep, leakage guards, and A18 baselines."""

    def test_horizon_validation_rejects_unsupported_intervals(self):
        spec = DatasetForecastSpec(dataset_id="metr_la", source_dataset="METR-LA", sampling_interval_minutes=5)
        self.assertEqual(spec.horizon_to_steps(15), 3)
        self.assertEqual(spec.horizon_to_steps(30), 6)
        self.assertEqual(spec.horizon_to_steps(60), 12)
        with self.assertRaises(ValueError):
            spec.horizon_to_steps(7)  # unsupported by 5-min sampling

    def test_chronological_sorting_dataset_separation_and_train_only_scaler(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            df = _make_synthetic_harmonized_df()
            cfg = ForecastingConfig(
                splits_dir=tmp / "splits",
                metadata_dir=tmp / "metadata",
                reports_dir=tmp / "reports",
            )

            res_la = prepare_forecasting_dataset("metr_la", cfg, df_override=df, save_outputs=True)
            res_bay = prepare_forecasting_dataset("pems_bay", cfg, df_override=df, save_outputs=True)

            # Dataset separation: sensor '1001' mean in metr_la (~50) vs pems_bay (~70)
            self.assertLess(res_la["scaler_params"]["traffic_speed"]["mean"], 60.0)
            self.assertGreater(res_bay["scaler_params"]["traffic_speed"]["mean"], 65.0)

            # Chronological monotonicity preserved despite shuffled input DataFrame
            panel_la = res_la["panel"]
            self.assertTrue(panel_la.timestamps.is_monotonic_increasing)

            # Train-only scaler invariance: corrupt validation/test speeds and verify scaler is identical
            df_corrupted = df.copy()
            cutoff = panel_la.timestamps[res_la["splits"].train_end]
            df_corrupted.loc[
                (df_corrupted["dataset_id"] == "metr_la") & (df_corrupted["timestamp"] >= cutoff),
                "traffic_speed",
            ] = 9999.0
            res_la_corrupted = prepare_forecasting_dataset(
                "metr_la", cfg, df_override=df_corrupted, save_outputs=False
            )
            self.assertEqual(
                res_la["scaler_params"]["traffic_speed"],
                res_la_corrupted["scaler_params"]["traffic_speed"],
            )

            # Verify persisted .npz and metadata JSONs load cleanly with allow_pickle=False
            train_npz = cfg.splits_dir / "metr_la_train.npz"
            self.assertTrue(train_npz.exists())
            with np.load(train_npz, allow_pickle=False) as archive:
                self.assertEqual(archive["timestamps"].dtype.kind, "U")
                self.assertEqual(archive["raw_data"].ndim, 3)
            self.assertTrue((cfg.metadata_dir / "metr_la_scaler.json").exists())
            self.assertTrue((cfg.metadata_dir / "metr_la_split_info.json").exists())

    def test_exact_timestamp_horizon_alignment_and_window_leakage_prevention(self):
        # Include a 30-min gap after index 3 to confirm target alignment uses exact timestamps
        ts = pd.DatetimeIndex(
            [
                "2025-01-01 00:00:00",
                "2025-01-01 00:05:00",
                "2025-01-01 00:10:00",
                "2025-01-01 00:15:00",
                "2025-01-01 00:45:00",  # 30-min jump
                "2025-01-01 00:50:00",
            ]
        )
        speed = np.array([[10.0], [20.0], [30.0], [40.0], [50.0], [60.0]], dtype=np.float32)
        y_15m, mask_15m = build_horizon_targets(ts, speed, horizon_minutes=15)

        # 00:00 + 15m -> 00:15 (40.0)
        self.assertEqual(y_15m[0, 0], 40.0)
        self.assertTrue(mask_15m[0, 0])
        # 00:05 + 15m -> 00:20 (missing due to gap -> NaN)
        self.assertTrue(np.isnan(y_15m[1, 0]))
        self.assertFalse(mask_15m[1, 0])

        # Windowed samples strictly stay inside [start_idx, end_idx)
        df = _make_synthetic_harmonized_df()
        panel = prepare_panel_from_dataframe(df, "metr_la", SUPPORTED_INPUT_FEATURES)
        splits = compute_chronological_splits(len(panel.timestamps))
        X_train, y_train, _, orig_ts = build_windowed_samples(
            panel,
            start_idx=0,
            end_idx=splits.train_end,
            history_steps=12,
            horizon_minutes=15,
        )
        self.assertEqual(X_train.shape[1:], (12, 2, len(SUPPORTED_INPUT_FEATURES)))
        self.assertEqual(y_train.shape[1], 2)
        # Latest target timestamp must stay strictly before val_start timestamp
        val_start_ts = panel.timestamps[splits.train_end]
        self.assertTrue((orig_ts + pd.Timedelta(minutes=15) < val_start_ts).all())

    def test_baselines_and_metric_calculations(self):
        # Exact metric verification
        y_true = np.array([[10.0, 20.0], [0.0, 40.0]], dtype=np.float32)  # 0.0 masked as dropout
        y_pred = np.array([[12.0, 18.0], [99.0, 44.0]], dtype=np.float32)
        metrics = compute_forecast_metrics(y_true, y_pred, zero_is_missing=True)
        # Valid pairs: (10,12)->err=2, (20,18)->err=2, (40,44)->err=4 => MAE=(2+2+4)/3=2.6667
        self.assertAlmostEqual(metrics.mae, 8.0 / 3.0, places=3)
        self.assertEqual(metrics.evaluated_count, 3)
        self.assertEqual(metrics.masked_count, 1)
        self.assertIsNotNone(metrics.mape_pct)
        self.assertIsNotNone(metrics.smape_pct)

        # Persistence zero-carry-forward check
        mat = np.array([[50.0], [52.0], [0.0], [54.0]], dtype=np.float32)
        pers = predict_persistence(mat, start_idx=2, end_idx=4, history_window_steps=3, zero_is_missing=True)
        self.assertEqual(pers[0, 0], 52.0)  # origin 2 was 0.0 -> carried forward 52.0
        self.assertEqual(pers[1, 0], 54.0)

        # End-to-end baseline evaluation on synthetic 400-step dataset
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            df = _make_synthetic_harmonized_df()
            cfg = ForecastingConfig(
                splits_dir=tmp / "splits",
                metadata_dir=tmp / "metadata",
                reports_dir=tmp / "reports",
            )
            prep = prepare_forecasting_dataset("metr_la", cfg, df_override=df, save_outputs=False)
            res = evaluate_baselines_for_dataset(
                prep["panel"],
                prep["splits"],
                cfg,
                cfg.dataset_specs["metr_la"],
                eval_split="test",
            )
            self.assertEqual(set(res["horizons"].keys()), {"15min", "30min", "60min"})
            # On periodic daily synthetic signal, seasonal_naive_24h should achieve very low error
            self.assertLess(res["horizons"]["60min"]["seasonal_naive_24h"]["mae"], 0.5)
