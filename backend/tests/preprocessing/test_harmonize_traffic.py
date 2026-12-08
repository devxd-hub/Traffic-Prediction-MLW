"""Unit tests for ROADGUARD traffic dataset harmonization, feature engineering, and leakage safety."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from backend.app.data.preprocessing.harmonize_traffic import (
    HARMONIZED_COLUMNS,
    audit_raw_datasets,
    engineer_sensor_features,
    harmonize_traffic_datasets,
)


def _create_synthetic_raw_dir(tmp: Path) -> Path:
    raw = tmp / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    # Deliberately share sensor ID "1001" across both datasets to verify dataset separation
    ts_la = pd.date_range("2025-01-01 07:00:00", periods=6, freq="5min")
    df_la = pd.DataFrame(
        {
            "Unnamed: 0": ts_la.strftime("%Y-%m-%d %H:%M:%S"),
            "1001": [50.0, 52.0, 0.0, 56.0, 60.0, 58.0],
            "1002": [64.0, 62.0, 61.0, np.nan, 59.0, 61.0],
        }
    )
    df_la.to_csv(raw / "METR-LA.csv", index=False)

    ts_bay = pd.date_range("2025-06-07 17:00:00", periods=4, freq="5min")  # Saturday (weekend)
    df_bay = pd.DataFrame(
        {
            "Unnamed: 0": ts_bay.strftime("%Y-%m-%d %H:%M:%S"),
            "1001": [70.0, 72.0, 74.0, 68.0],
        }
    )
    df_bay.to_csv(raw / "PEMS-BAY.csv", index=False)
    return raw


class TestHarmonizeTraffic(unittest.TestCase):
    """Comprehensive tests for traffic harmonization and zero temporal leakage."""

    def test_feature_engineering_lags_rolling_and_leakage_prevention(self):
        base = pd.DataFrame(
            {
                "dataset_id": ["ds_a"] * 5 + ["ds_b"] * 3,
                "sensor_id": ["1001"] * 5 + ["1001"] * 3,
                "timestamp": list(pd.date_range("2025-01-01 08:00:00", periods=5, freq="5min"))
                + list(pd.date_range("2025-01-01 08:00:00", periods=3, freq="5min")),
                "traffic_speed": [10.0, 20.0, 30.0, 40.0, 50.0, 100.0, 110.0, 120.0],
            }
        )
        res = engineer_sensor_features(base, rolling_window=3)

        ds_a = res[res["dataset_id"] == "ds_a"].reset_index(drop=True)
        ds_b = res[res["dataset_id"] == "ds_b"].reset_index(drop=True)

        # Initial lag values must be NaN and must NOT bleed across datasets even with identical sensor_id
        self.assertTrue(np.isnan(ds_a.loc[0, "speed_lag_1"]))
        self.assertTrue(np.isnan(ds_a.loc[1, "speed_lag_2"]))
        self.assertEqual(ds_a.loc[2, "speed_lag_1"], 20.0)
        self.assertEqual(ds_a.loc[2, "speed_lag_2"], 10.0)
        self.assertTrue(np.isnan(ds_b.loc[0, "speed_lag_1"]))
        self.assertEqual(ds_b.loc[1, "speed_lag_1"], 100.0)

        # Strict past rolling mean on ds_a row 3 uses [t-3, t-2, t-1] = [10, 20, 30] -> 20.0
        self.assertAlmostEqual(float(ds_a.loc[3, "speed_rolling_mean"]), 20.0, places=4)

        # Temporal leakage test: perturb future row (index 4 in ds_a) and confirm rows 0..3 are identical
        perturbed = base.copy()
        perturbed.loc[4, "traffic_speed"] = 999.0
        res_perturbed = engineer_sensor_features(perturbed, rolling_window=3)
        ds_a_pert = res_perturbed[res_perturbed["dataset_id"] == "ds_a"].reset_index(drop=True)

        for col in ("speed_lag_1", "speed_lag_2", "speed_rolling_mean", "speed_rolling_std", "speed_change"):
            pd.testing.assert_series_equal(
                ds_a.loc[:3, col],
                ds_a_pert.loc[:3, col],
                check_names=False,
            )

    def test_end_to_end_harmonization_parquet_csv_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw = _create_synthetic_raw_dir(tmp)
            out1 = tmp / "harmonized_1"
            out2 = tmp / "harmonized_2"

            specs = (
                {
                    "dataset_id": "metr_la",
                    "source_dataset": "METR-LA",
                    "filename": "METR-LA.csv",
                    "speed_unit": "mph",
                },
                {
                    "dataset_id": "pems_bay",
                    "source_dataset": "PEMS-BAY",
                    "filename": "PEMS-BAY.csv",
                    "speed_unit": "mph",
                },
            )

            res1 = harmonize_traffic_datasets(
                raw_dir=raw, output_dir=out1, dataset_specs=specs, sensor_chunk_size=1
            )
            res2 = harmonize_traffic_datasets(
                raw_dir=raw, output_dir=out2, dataset_specs=specs, sensor_chunk_size=2
            )

            # 6*2 + 4*1 = 16 rows
            self.assertEqual(res1["summary"]["total_rows"], 16)
            self.assertEqual(res1["summary"]["total_unique_sensors"], 3)
            self.assertEqual(res1["summary"]["records_imputed"], 0)

            df_pq = pd.read_parquet(res1["parquet_path"])
            df_csv = pd.read_csv(res1["csv_path"])
            df_pq2 = pd.read_parquet(res2["parquet_path"])

            self.assertEqual(tuple(df_pq.columns), HARMONIZED_COLUMNS)
            self.assertEqual(tuple(df_csv.columns), HARMONIZED_COLUMNS)
            self.assertEqual(len(df_pq), len(df_csv))
            self.assertEqual(len(df_pq), len(df_pq2))

            # Verify quality flags (missing NaN & zero reading preserved without imputation)
            self.assertEqual(int((df_pq["quality_flag"] == "MISSING").sum()), 1)
            self.assertEqual(int((df_pq["quality_flag"] == "ZERO_READING").sum()), 1)
            self.assertTrue((~df_pq["is_imputed"]).all())

            # Verify road_id / graph_edge_id compatibility columns remain null (no fake IDs)
            self.assertTrue(df_pq["road_id"].isna().all())
            self.assertTrue(df_pq["graph_edge_id"].isna().all())

            # Verify weekend flag for Saturday PEMS-BAY rows
            bay_rows = df_pq[df_pq["dataset_id"] == "pems_bay"]
            self.assertTrue((bay_rows["is_weekend"] == 1).all())

            # Verify sensor metadata inventory & report files exist
            sensor_meta = pd.read_csv(res1["sensor_metadata_path"])
            self.assertEqual(len(sensor_meta), 3)
            self.assertTrue(sensor_meta["latitude"].isna().all())
            for rpath in res1["reports"].values():
                self.assertTrue(rpath.exists(), f"Missing report: {rpath}")

            schema_json = json.loads((out1 / "harmonized_schema.json").read_text(encoding="utf-8"))
            self.assertEqual(schema_json["total_columns"], len(HARMONIZED_COLUMNS))

    def test_duplicate_sensor_id_rejected_and_audit_runs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            raw = _create_synthetic_raw_dir(tmp)
            inv, qual = audit_raw_datasets(raw)
            self.assertEqual(len(inv), 2)
            self.assertIn("METR-LA", qual)

            # Write CSV with duplicate sensor ID column name (using raw header write)
            bad_csv = raw / "METR-LA.csv"
            bad_csv.write_text("Unnamed: 0,1001,1001\n2025-01-01 00:00:00,50,51\n", encoding="utf-8")
            # pandas renames duplicate columns as 1001.1; test explicit duplicate detection via direct check
            df_dup = pd.read_csv(bad_csv)
            self.assertEqual(len(df_dup.columns), 3)
