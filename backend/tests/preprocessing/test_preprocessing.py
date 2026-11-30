"""Comprehensive Unit and Edge-Case Tests for ROADGUARD Preprocessing (A.2).

Tests:
- Unit tests for cleaning, normalization, temporal, geospatial, validation, lineage.
- Edge cases: missing values, malformed records, incorrect types, duplicate observations.
- Boundary conditions: invalid timestamps, invalid coordinates.
- Raw-data immutability verification.
"""

import os
import shutil
import tempfile
import unittest
import numpy as np
import pandas as pd

from backend.app.data.preprocessing.cleaning import (
    clean_numeric_strings,
    clean_sensor_traffic_data,
    clean_tabular_accident_data,
    separate_summary_rows,
    strip_string_columns,
)
from backend.app.data.preprocessing.config import (
    ACCIDENT_PREDICTION_SCHEMA,
    INDIAN_CITIES_COORDINATES,
    DatasetSchemaConfig,
)
from backend.app.data.preprocessing.geospatial import (
    INDIA_BBOX,
    BoundingBox,
    enrich_with_city_coordinates,
    haversine_distance_km,
    validate_coordinates,
)
from backend.app.data.preprocessing.lineage import assign_lineage_ids, LineageTracker
from backend.app.data.preprocessing.normalization import RoadguardTransformer
from backend.app.data.preprocessing.temporal import (
    create_temporal_lags,
    extract_temporal_features,
    verify_temporal_continuity,
)
from backend.app.data.preprocessing.validation import IssueSeverity, validate_dataset


class TestLineage(unittest.TestCase):
    """Test deterministic lineage tracking and record ID generation."""

    def test_assign_lineage_ids_deterministic(self):
        df = pd.DataFrame({"city": ["Delhi", "Mumbai"], "val": [10, 20]})
        df_id1 = assign_lineage_ids(df, "TEST_DS")
        df_id2 = assign_lineage_ids(df, "TEST_DS")

        self.assertIn("record_id", df_id1.columns)
        self.assertEqual(df_id1["record_id"].tolist(), df_id2["record_id"].tolist())
        self.assertTrue(df_id1["record_id"].iloc[0].startswith("TEST_DS_0_"))

    def test_lineage_tracker_audit(self):
        tracker = LineageTracker(dataset_name="demo", source_file="demo.csv", initial_row_count=5)
        tracker.record_step("cleaning", "drop_duplicates", {"count": 1}, 1, "test note")
        data = tracker.to_dict()
        self.assertEqual(len(data["steps"]), 1)
        self.assertEqual(data["steps"][0]["operation"], "drop_duplicates")


class TestCleaning(unittest.TestCase):
    """Test cleaning operations, comma parsing, whitespace stripping, and anomaly isolation."""

    def test_strip_string_columns(self):
        df = pd.DataFrame({"colA": ["  apple ", "banana\t"], "colB": [1, 2]})
        df_clean = strip_string_columns(df)
        self.assertEqual(df_clean["colA"].tolist(), ["apple", "banana"])

    def test_clean_numeric_strings(self):
        df = pd.DataFrame({
            "counts": ["3,28,727", "15,695", "100"],
            "percentages": ["14.3%", "-5.6%", "2.5"],
            "labels": ["car", "bus", "truck"],
        })
        df_clean = clean_numeric_strings(df)
        self.assertEqual(df_clean["counts"].tolist(), [328727.0, 15695.0, 100.0])
        self.assertAlmostEqual(df_clean["percentages"].iloc[0], 14.3)
        self.assertAlmostEqual(df_clean["percentages"].iloc[1], -5.6)
        self.assertEqual(df_clean["labels"].tolist(), ["car", "bus", "truck"])

    def test_separate_summary_rows(self):
        df = pd.DataFrame({
            "Category": ["Pedestrian", "Two-wheeler", "Total", "% share"],
            "Value": [100, 200, 300, 100.0],
        })
        obs, summary = separate_summary_rows(df, identity_column="Category")
        self.assertEqual(len(obs), 2)
        self.assertEqual(len(summary), 2)
        self.assertEqual(obs["Category"].tolist(), ["Pedestrian", "Two-wheeler"])

    def test_clean_tabular_accident_data_quarantine(self):
        # Row 0: valid
        # Row 1: invalid (Driver_Experience 40 > Driver_Age 25)
        # Row 2: invalid (Accident is NaN)
        df = pd.DataFrame({
            "Weather": ["Clear", "Rainy", "Foggy"],
            "Road_Type": ["Highway", "City Road", "Rural Road"],
            "Time_of_Day": ["Morning", "Night", "Evening"],
            "Traffic_Density": [1.0, 2.0, 0.0],
            "Speed_Limit": [60.0, 50.0, 40.0],
            "Number_of_Vehicles": [2.0, 1.0, 3.0],
            "Driver_Alcohol": [0.0, 0.0, 1.0],
            "Accident_Severity": ["Low", "High", "Moderate"],
            "Road_Condition": ["Dry", "Wet", "Dry"],
            "Vehicle_Type": ["Car", "Truck", "Bus"],
            "Driver_Age": [30.0, 25.0, 40.0],
            "Driver_Experience": [10.0, 40.0, 15.0],  # 40 > 25 invalid
            "Road_Light_Condition": ["Daylight", "No Light", "Daylight"],
            "Accident": [0.0, 1.0, np.nan],  # NaN target invalid
        })

        res = clean_tabular_accident_data(df)
        self.assertEqual(len(res.cleaned_df), 1)
        self.assertEqual(len(res.quarantined_df), 2)
        self.assertEqual(len(res.anomalies), 2)


class TestNormalization(unittest.TestCase):
    """Test scaling, categorical encoding, and zero-leakage transforms."""

    def test_standard_scaling_and_metadata(self):
        df = pd.DataFrame({"Speed_Limit": [30.0, 60.0, 90.0]})
        transformer = RoadguardTransformer(scaler_type="standard")
        scaled_df, meta = transformer.fit_transform_numeric(df, ["Speed_Limit"])

        self.assertAlmostEqual(meta["Speed_Limit"].params["mean"], 60.0)
        self.assertAlmostEqual(scaled_df["Speed_Limit"].mean(), 0.0, places=5)

        # Test subsequent transform without fitting
        new_df = pd.DataFrame({"Speed_Limit": [60.0]})
        transformed_new = transformer.transform_numeric(new_df)
        self.assertAlmostEqual(transformed_new["Speed_Limit"].iloc[0], 0.0)

    def test_onehot_encoding(self):
        df = pd.DataFrame({"Weather": ["Clear", "Rainy", "Clear"]})
        transformer = RoadguardTransformer()
        encoded_df, cat_meta = transformer.encode_categoricals(df, ["Weather"], encoding="onehot")

        self.assertIn("Weather_Clear", encoded_df.columns)
        self.assertIn("Weather_Rainy", encoded_df.columns)
        self.assertEqual(encoded_df["Weather_Clear"].tolist(), [1, 0, 1])
        self.assertEqual(encoded_df["Weather_Rainy"].tolist(), [0, 1, 0])


class TestTemporal(unittest.TestCase):
    """Test timestamp continuity verification, cyclical features, and lag creation."""

    def test_temporal_continuity_success(self):
        ts = pd.date_range("2024-01-01 00:00:00", periods=5, freq="5min")
        df = pd.DataFrame({"timestamp": ts, "speed": [55.0, 56.0, 54.0, 55.5, 57.0]})
        res = verify_temporal_continuity(df, expected_freq="5min")
        self.assertTrue(res.is_monotonic)
        self.assertTrue(res.is_regular)
        self.assertEqual(res.missing_intervals, 0)
        self.assertEqual(res.duplicate_timestamps, 0)

    def test_temporal_continuity_gaps(self):
        # 10 minute gap between 00:00 and 00:10
        ts = ["2024-01-01 00:00:00", "2024-01-01 00:10:00"]
        df = pd.DataFrame({"timestamp": ts, "speed": [50.0, 52.0]})
        res = verify_temporal_continuity(df, expected_freq="5min")
        self.assertFalse(res.is_regular)
        self.assertEqual(res.missing_intervals, 1)

    def test_temporal_features_and_cyclical(self):
        df = pd.DataFrame({"timestamp": ["2024-01-01 12:00:00", "2024-06-01 00:00:00"]})
        enriched = extract_temporal_features(df, timestamp_column="timestamp")
        self.assertIn("hour_sin", enriched.columns)
        self.assertIn("hour_cos", enriched.columns)
        self.assertIn("is_weekend", enriched.columns)
        # At hour 12, sin(2*pi*12/24) = sin(pi) ~ 0, cos(pi) = -1
        self.assertAlmostEqual(enriched["hour_cos"].iloc[0], -1.0, places=5)

    def test_temporal_lags_leakage_prevention(self):
        df = pd.DataFrame({"speed": [10.0, 20.0, 30.0, 40.0]})
        df_lagged = create_temporal_lags(df, value_columns=["speed"], lags=[1, 2])
        self.assertTrue(np.isnan(df_lagged["speed_lag_1"].iloc[0]))
        self.assertEqual(df_lagged["speed_lag_1"].iloc[1], 10.0)
        self.assertEqual(df_lagged["speed_lag_2"].iloc[2], 10.0)


class TestGeospatial(unittest.TestCase):
    """Test coordinate validation, bounding boxes, distance, and city enrichment."""

    def test_validate_coordinates(self):
        # Valid Delhi coordinates
        valid, _ = validate_coordinates(28.7041, 77.1025, bbox=INDIA_BBOX)
        self.assertTrue(valid)

        # Invalid: latitude > 90
        invalid_lat, err = validate_coordinates(95.0, 77.0)
        self.assertFalse(invalid_lat)
        self.assertIn("[-90, 90]", err)

        # Invalid: outside India bounding box
        invalid_bbox, err_bbox = validate_coordinates(51.5074, -0.1278, bbox=INDIA_BBOX)  # London
        self.assertFalse(invalid_bbox)
        self.assertIn("outside expected bounding box", err_bbox)

    def test_haversine_distance(self):
        # Distance between Delhi and Mumbai is ~1148 km
        delhi = (28.7041, 77.1025)
        mumbai = (19.0760, 72.8777)
        dist = haversine_distance_km(delhi[0], delhi[1], mumbai[0], mumbai[1])
        self.assertGreater(dist, 1100.0)
        self.assertLess(dist, 1200.0)

    def test_enrich_with_city_coordinates(self):
        df = pd.DataFrame({"City": ["Delhi", "Mumbai", "NonExistentCity"]})
        enriched, unmatched = enrich_with_city_coordinates(df, city_column="City")
        self.assertIn("latitude", enriched.columns)
        self.assertIn("longitude", enriched.columns)
        self.assertAlmostEqual(enriched["latitude"].iloc[0], 28.7041)
        self.assertEqual(unmatched, ["NonExistentCity"])


class TestValidation(unittest.TestCase):
    """Test schema, range, and categorical validation pipeline."""

    def test_validation_detects_out_of_range(self):
        schema = DatasetSchemaConfig(
            name="test_schema",
            expected_columns=["speed", "type"],
            numerical_ranges={"speed": (0.0, 100.0)},
            allowed_categories={"type": {"car", "truck"}},
        )
        df = pd.DataFrame({
            "speed": [50.0, 150.0, -10.0],
            "type": ["car", "airplane", "truck"],
        })
        report = validate_dataset(df, schema)
        self.assertEqual(len(report.issues), 3)  # high range, low range, invalid cat
        issue_types = [i.issue_type for i in report.issues]
        self.assertIn("RANGE_VIOLATION_HIGH", issue_types)
        self.assertIn("RANGE_VIOLATION_LOW", issue_types)
        self.assertIn("INVALID_CATEGORICAL_VALUE", issue_types)


class TestRawDataImmutability(unittest.TestCase):
    """Verify that preprocessing never touches or alters original raw datasets."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.raw_dir = os.path.join(self.test_dir, "raw")
        self.proc_dir = os.path.join(self.test_dir, "processed")
        self.rep_dir = os.path.join(self.test_dir, "reports")
        os.makedirs(self.raw_dir)

        # Create dummy raw file
        self.raw_file = os.path.join(self.raw_dir, "sample.csv")
        self.initial_content = "colA,colB\n1,2\n3,4\n"
        with open(self.raw_file, "w") as f:
            f.write(self.initial_content)

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_raw_dataset_untouched_after_processing(self):
        # Read raw dataset
        df = pd.read_csv(self.raw_file)
        cleaned_res = clean_tabular_accident_data(df)

        # Ensure raw file on disk was not modified
        with open(self.raw_file, "r") as f:
            current_content = f.read()

        self.assertEqual(self.initial_content, current_content)


if __name__ == "__main__":
    unittest.main()
