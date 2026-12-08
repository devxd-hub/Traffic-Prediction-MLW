"""Unit tests for ROADGUARD A19 — XGBoost Traffic Forecasting Model."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from backend.app.ml.traffic.forecasting_config import SUPPORTED_INPUT_FEATURES, ForecastingConfig
from backend.app.ml.traffic.forecasting_data import prepare_forecasting_dataset
from backend.app.ml.traffic.xgboost_model import (
    XGBOOST_FEATURE_NAMES,
    XGBoostForecastConfig,
    build_feature_matrix_for_slice,
    load_xgboost_model,
    predict_on_feature_tensor,
    train_and_evaluate_xgboost_for_dataset,
)


def _make_synthetic_df() -> pd.DataFrame:
    ts = pd.date_range("2025-02-01 00:00:00", periods=180, freq="5min")
    rows = []
    for ds_id, base_speed in (("metr_la", 48.0), ("pems_bay", 68.0)):
        for s_idx, sid in enumerate(("1001", "1002")):
            for t_i, t_val in enumerate(ts):
                speed = base_speed + s_idx * 4.0 + float(np.sin(2.0 * np.pi * t_i / 48.0) * 5.0)
                if t_i in (20, 150) and s_idx == 0:
                    speed = 0.0  # test missing/dropout input handling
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
                        "speed_rolling_mean": base_speed,
                        "speed_rolling_std": 1.0,
                        "speed_change": 0.0,
                    }
                )
    return pd.DataFrame(rows)


class TestA19XGBoostForecasting(unittest.TestCase):
    """Test suite covering training, serialization, inference consistency, and separation."""

    def test_train_serialize_reload_and_inference_consistency(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            df = _make_synthetic_df()
            f_cfg = ForecastingConfig(
                horizons_minutes=(15, 30),
                splits_dir=tmp / "splits",
                metadata_dir=tmp / "metadata",
                reports_dir=tmp / "reports",
            )
            x_cfg = XGBoostForecastConfig(
                n_estimators=25,
                max_depth=3,
                early_stopping_rounds=5,
                random_state=42,
                n_jobs=1,
                models_dir=tmp / "models",
            )

            prep_la = prepare_forecasting_dataset("metr_la", f_cfg, df_override=df, save_outputs=False)
            prep_bay = prepare_forecasting_dataset("pems_bay", f_cfg, df_override=df, save_outputs=False)

            res_la = train_and_evaluate_xgboost_for_dataset(
                panel=prep_la["panel"],
                splits=prep_la["splits"],
                scaler_params=prep_la["scaler_params"],
                forecast_cfg=f_cfg,
                spec=f_cfg.dataset_specs["metr_la"],
                xgb_cfg=x_cfg,
                save_artifacts=True,
            )
            res_bay = train_and_evaluate_xgboost_for_dataset(
                panel=prep_bay["panel"],
                splits=prep_bay["splits"],
                scaler_params=prep_bay["scaler_params"],
                forecast_cfg=f_cfg,
                spec=f_cfg.dataset_specs["pems_bay"],
                xgb_cfg=x_cfg,
                save_artifacts=True,
            )

            # Dataset separation: independent directories & artifacts
            la_dir = tmp / "models" / "metr_la"
            bay_dir = tmp / "models" / "pems_bay"
            for d in (la_dir, bay_dir):
                self.assertTrue((d / "xgb_horizon_15min.ubj").exists())
                self.assertTrue((d / "xgb_horizon_30min.ubj").exists())
                self.assertTrue((d / "feature_list.json").exists())
                self.assertTrue((d / "model_config.json").exists())
                self.assertTrue((d / "preprocessing_metadata.json").exists())
                self.assertTrue((d / "training_metadata.json").exists())
                self.assertTrue((d / "evaluation_metrics.json").exists())

            feature_list = json.loads((la_dir / "feature_list.json").read_text(encoding="utf-8"))
            self.assertEqual(tuple(feature_list), XGBOOST_FEATURE_NAMES)
            pre_meta = json.loads((la_dir / "preprocessing_metadata.json").read_text(encoding="utf-8"))

            # Reload serialized model and verify inference consistency & prediction shape
            loaded_model = load_xgboost_model(la_dir / "xgb_horizon_15min.ubj")
            splits_la = prep_la["splits"]
            x_test = build_feature_matrix_for_slice(
                prep_la["panel"],
                splits_la.val_end,
                splits_la.total_timestamps,
                pre_meta["scaler_params"],
                zero_is_missing=pre_meta["zero_is_missing"],
            )
            # Verify 0.0 dropout in test split (t_i=150) became NaN in traffic_speed with origin_is_zero=1.0
            origin_zero_idx = XGBOOST_FEATURE_NAMES.index("origin_is_zero")
            speed_idx = XGBOOST_FEATURE_NAMES.index("traffic_speed")
            self.assertTrue(np.any(x_test[:, 0, origin_zero_idx] == 1.0))
            zero_rows = x_test[:, 0, origin_zero_idx] == 1.0
            self.assertTrue(np.all(np.isnan(x_test[zero_rows, 0, speed_idx])))

            preds_reloaded = predict_on_feature_tensor(loaded_model, x_test)
            expected_t = splits_la.total_timestamps - splits_la.val_end
            self.assertEqual(preds_reloaded.shape, (expected_t, 2))
            self.assertTrue(np.all(np.isfinite(preds_reloaded)))

            # Reproducibility: second training run with identical seed produces identical test MAE
            res_la_2 = train_and_evaluate_xgboost_for_dataset(
                panel=prep_la["panel"],
                splits=prep_la["splits"],
                scaler_params=prep_la["scaler_params"],
                forecast_cfg=f_cfg,
                spec=f_cfg.dataset_specs["metr_la"],
                xgb_cfg=x_cfg,
                save_artifacts=False,
            )
            self.assertEqual(
                res_la["horizons"]["15min"]["test"]["mae"],
                res_la_2["horizons"]["15min"]["test"]["mae"],
            )
            self.assertGreater(len(res_bay["horizons"]["15min"]["feature_importances"]), 0)
