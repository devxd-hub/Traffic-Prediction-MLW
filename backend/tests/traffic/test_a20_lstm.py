"""Unit tests for ROADGUARD A20 — Sequential LSTM Traffic Forecasting Model."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from backend.app.ml.traffic.forecasting_config import ForecastingConfig
from backend.app.ml.traffic.forecasting_data import prepare_forecasting_dataset
from backend.app.ml.traffic.lstm_model import (
    LSTM_FEATURE_NAMES,
    LSTMForecastConfig,
    build_lstm_feature_grid,
    build_lstm_model,
    build_multihorizon_targets_for_slice,
    create_sliding_sequences,
    load_lstm_model,
    predict_lstm_on_grid,
    train_and_evaluate_lstm_for_dataset,
)


def _make_synthetic_df() -> pd.DataFrame:
    ts = pd.date_range("2025-03-01 00:00:00", periods=160, freq="5min")
    rows = []
    for ds_id, base_speed in (("metr_la", 50.0), ("pems_bay", 65.0)):
        for s_idx, sid in enumerate(("1001", "1002")):
            for t_i, t_val in enumerate(ts):
                # Distinct values per sensor so cross-sensor bleed is immediately detectable
                speed = base_speed + s_idx * 25.0 + float(np.sin(2.0 * np.pi * t_i / 24.0) * 3.0)
                if t_i in (15, 130) and s_idx == 0:
                    speed = 0.0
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
                        "speed_rolling_mean": base_speed + s_idx * 25.0,
                        "speed_rolling_std": 0.5,
                        "speed_change": 0.0,
                    }
                )
    return pd.DataFrame(rows)


class TestA20LSTMForecasting(unittest.TestCase):
    """Test suite for LSTM sequence generation, forward pass, training, and checkpoints."""

    def test_sequence_generation_sensor_isolation_and_invalid_input(self):
        df = _make_synthetic_df()
        f_cfg = ForecastingConfig(horizons_minutes=(15, 30, 60))
        prep = prepare_forecasting_dataset("metr_la", f_cfg, df_override=df, save_outputs=False)
        panel = prep["panel"]
        splits = prep["splits"]

        sensor_means = np.array([50.0, 75.0], dtype=np.float32)
        grid = build_lstm_feature_grid(
            panel, 0, splits.train_end, prep["scaler_params"], sensor_means, zero_is_missing=True
        )
        targets = build_multihorizon_targets_for_slice(
            panel, 0, splits.train_end, f_cfg.horizons_minutes, zero_is_missing=True
        )
        x_seq, y_seq, coords = create_sliding_sequences(
            grid, targets, history_window_steps=12, zero_is_missing=True
        )

        self.assertEqual(x_seq.ndim, 3)
        self.assertEqual(x_seq.shape[1:], (12, len(LSTM_FEATURE_NAMES)))
        self.assertEqual(y_seq.shape, (len(x_seq), 3))
        self.assertTrue(np.all(np.isfinite(x_seq)))

        # Sensor 0 and sensor 1 sequences must stay strictly separated (baseline channel index 3)
        s0_mask = coords[:, 1] == 0
        s1_mask = coords[:, 1] == 1
        self.assertLess(float(x_seq[s0_mask, :, 3].mean()), float(x_seq[s1_mask, :, 3].mean()))

        # Invalid short slice raises ValueError
        with self.assertRaises(ValueError):
            create_sliding_sequences(grid[:5], targets[:5], history_window_steps=12)

        with self.assertRaises(ValueError):
            LSTMForecastConfig(history_window_steps=0)

    def test_forward_pass_train_checkpoint_reload_and_consistency(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            df = _make_synthetic_df()
            f_cfg = ForecastingConfig(
                horizons_minutes=(15, 30, 60),
                splits_dir=tmp / "splits",
                metadata_dir=tmp / "metadata",
                reports_dir=tmp / "reports",
            )
            l_cfg = LSTMForecastConfig(
                history_window_steps=12,
                lstm_units_1=16,
                lstm_units_2=8,
                dense_units=8,
                dropout_rate=0.0,
                batch_size=32,
                epochs=2,
                early_stopping_patience=2,
                random_state=42,
                models_dir=tmp / "lstm_models",
            )

            # Verify forward pass shapes directly
            model = build_lstm_model(len(LSTM_FEATURE_NAMES), 3, l_cfg)
            dummy_x = np.zeros((4, 12, len(LSTM_FEATURE_NAMES)), dtype=np.float32)
            dummy_out = model(dummy_x).numpy()
            self.assertEqual(dummy_out.shape, (4, 3))

            prep = prepare_forecasting_dataset("metr_la", f_cfg, df_override=df, save_outputs=False)
            res = train_and_evaluate_lstm_for_dataset(
                panel=prep["panel"],
                splits=prep["splits"],
                scaler_params=prep["scaler_params"],
                forecast_cfg=f_cfg,
                spec=f_cfg.dataset_specs["metr_la"],
                lstm_cfg=l_cfg,
                save_artifacts=True,
            )

            ds_dir = tmp / "lstm_models" / "metr_la"
            ckpt = ds_dir / "lstm_multihorizon.keras"
            self.assertTrue(ckpt.exists())
            self.assertTrue((ds_dir / "model_config.json").exists())
            self.assertTrue((ds_dir / "feature_order.json").exists())
            self.assertTrue((ds_dir / "scaling_parameters.json").exists())
            self.assertTrue((ds_dir / "training_metadata.json").exists())
            self.assertTrue((ds_dir / "evaluation_metrics.json").exists())

            # Reload checkpoint & verify identical prediction shapes and finite values
            reloaded = load_lstm_model(ckpt)
            scale_meta = json.loads((ds_dir / "scaling_parameters.json").read_text(encoding="utf-8"))
            means = np.asarray(scale_meta["train_sensor_means"], dtype=np.float32)
            splits = prep["splits"]
            test_grid = build_lstm_feature_grid(
                prep["panel"],
                splits.val_end,
                splits.total_timestamps,
                scale_meta["scaler_params"],
                means,
                zero_is_missing=True,
            )
            p1, _ = predict_lstm_on_grid(reloaded, test_grid, 12, 3)
            p2, _ = predict_lstm_on_grid(reloaded, test_grid, 12, 3)
            self.assertEqual(p1.shape, (splits.total_timestamps - splits.val_end, 2, 3))
            np.testing.assert_allclose(p1[11:], p2[11:], rtol=1e-6, atol=1e-6)
            self.assertEqual(set(res["horizons"].keys()), {"15min", "30min", "60min"})
