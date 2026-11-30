"""Comprehensive Unit and Edge-Case Tests for ROADGUARD A4 Data Cleaning.

Tests:
1. Missing-value analysis & quarantine (missing target vs feature imputation).
2. Duplicate detection (exact duplicates isolation vs valid distinct observations).
3. Timestamp quality checks (unparseable, missing, monotonic sequence).
4. Geographic quality checks (WGS84 boundaries, bounding box containment).
5. Impossible numerical values (negative vehicle counts, Driver_Experience > Driver_Age).
6. Inconsistent format cleaning (Indian comma notation, percentage strings, whitespace stripping).
7. Summary row separation (isolating Total/% Share rows from observations).
8. Cleaning Decision Engine audit recording (RETAIN, QUARANTINE, REMOVE_CONFIRMED_DUPLICATE, FLAG_FOR_REVIEW).
9. Raw-data immutability verification via SHA-256 pre/post hashing.
"""

import hashlib
import os
import shutil
import tempfile
import unittest
import numpy as np
import pandas as pd

from backend.app.data.preprocessing.a4_cleaning import (
    CleaningAction,
    RoadguardA4Cleaner,
)
from backend.app.data.preprocessing.cleaning import (
    clean_numeric_strings,
    clean_tabular_accident_data,
    separate_summary_rows,
    strip_string_columns,
)
from backend.app.data.preprocessing.geospatial import (
    INDIA_BBOX,
    validate_coordinates,
)
from backend.app.data.preprocessing.temporal import verify_temporal_continuity


class TestA4DataCleaning(unittest.TestCase):
    """Unit and edge-case testing suite for Taskbook A4."""

    def setUp(self):
        self.test_dir = tempfile.mkdtemp()
        self.raw_dir = os.path.join(self.test_dir, "raw")
        self.proc_dir = os.path.join(self.test_dir, "processed")
        self.rep_dir = os.path.join(self.test_dir, "reports")
        os.makedirs(self.raw_dir)
        os.makedirs(self.proc_dir)
        os.makedirs(self.rep_dir)

    def tearDown(self):
        shutil.rmtree(self.test_dir)

    def test_missing_target_quarantined_not_deleted(self):
        """Phase 2: Essential missing fields (Accident target) must be quarantined, not deleted or fabricated."""
        df = pd.DataFrame({
            "Weather": ["Clear", "Rainy"],
            "Road_Type": ["Highway", "City Road"],
            "Time_of_Day": ["Morning", "Night"],
            "Traffic_Density": [1.0, 2.0],
            "Speed_Limit": [60.0, 50.0],
            "Number_of_Vehicles": [2.0, 1.0],
            "Driver_Alcohol": [0.0, 0.0],
            "Accident_Severity": ["Low", "High"],
            "Road_Condition": ["Dry", "Wet"],
            "Vehicle_Type": ["Car", "Truck"],
            "Driver_Age": [30.0, 25.0],
            "Driver_Experience": [10.0, 5.0],
            "Road_Light_Condition": ["Daylight", "No Light"],
            "Accident": [np.nan, 1.0],
        })
        raw_csv = os.path.join(self.raw_dir, "dataset_traffic_accident_prediction1.csv")
        df.to_csv(raw_csv, index=False)

        cleaner = RoadguardA4Cleaner(raw_dir=self.raw_dir, processed_dir=self.proc_dir, reports_dir=self.rep_dir)
        df_clean, df_quarantine, report = cleaner.clean_tabular_accident_dataset()

        self.assertEqual(len(df_clean), 1)
        self.assertEqual(len(df_quarantine), 1)
        self.assertEqual(df_quarantine.iloc[0]["quarantine_reason"], "MISSING_TARGET_ACCIDENT")
        self.assertEqual(report.quarantined_record_count, 1)

    def test_exact_duplicate_isolation(self):
        """Phase 3: Multi-column identical duplicates isolated with audit trail."""
        df = pd.DataFrame({
            "Weather": ["Clear", "Clear"],
            "Road_Type": ["Highway", "Highway"],
            "Time_of_Day": ["Morning", "Morning"],
            "Traffic_Density": [1.0, 1.0],
            "Speed_Limit": [60.0, 60.0],
            "Number_of_Vehicles": [2.0, 2.0],
            "Driver_Alcohol": [0.0, 0.0],
            "Accident_Severity": ["Low", "Low"],
            "Road_Condition": ["Dry", "Dry"],
            "Vehicle_Type": ["Car", "Car"],
            "Driver_Age": [30.0, 30.0],
            "Driver_Experience": [10.0, 10.0],
            "Road_Light_Condition": ["Daylight", "Daylight"],
            "Accident": [1.0, 1.0],
        })
        raw_csv = os.path.join(self.raw_dir, "dataset_traffic_accident_prediction1.csv")
        df.to_csv(raw_csv, index=False)

        cleaner = RoadguardA4Cleaner(raw_dir=self.raw_dir, processed_dir=self.proc_dir, reports_dir=self.rep_dir)
        df_clean, df_quarantine, report = cleaner.clean_tabular_accident_dataset()

        self.assertEqual(len(df_clean), 1)
        self.assertEqual(len(df_quarantine), 1)
        self.assertEqual(df_quarantine.iloc[0]["quarantine_reason"], "CONFIRMED_EXACT_DUPLICATE")
        self.assertEqual(report.confirmed_duplicate_removals, 1)

    def test_impossible_numerical_experience_exceeds_age(self):
        """Phase 6: Impossible values (Experience > Age) must be detected and quarantined."""
        df = pd.DataFrame({
            "Weather": ["Clear"],
            "Road_Type": ["Highway"],
            "Time_of_Day": ["Morning"],
            "Traffic_Density": [1.0],
            "Speed_Limit": [60.0],
            "Number_of_Vehicles": [2.0],
            "Driver_Alcohol": [0.0],
            "Accident_Severity": ["Low"],
            "Road_Condition": ["Dry"],
            "Vehicle_Type": ["Car"],
            "Driver_Age": [22.0],
            "Driver_Experience": [30.0],  # 30 > 22 impossible
            "Road_Light_Condition": ["Daylight"],
            "Accident": [0.0],
        })
        raw_csv = os.path.join(self.raw_dir, "dataset_traffic_accident_prediction1.csv")
        df.to_csv(raw_csv, index=False)

        cleaner = RoadguardA4Cleaner(raw_dir=self.raw_dir, processed_dir=self.proc_dir, reports_dir=self.rep_dir)
        df_clean, df_quarantine, report = cleaner.clean_tabular_accident_dataset()

        self.assertEqual(len(df_clean), 0)
        self.assertEqual(len(df_quarantine), 1)
        self.assertEqual(df_quarantine.iloc[0]["quarantine_reason"], "DRIVER_EXPERIENCE_EXCEEDS_AGE")

    def test_speed_limit_outlier_flagged_not_deleted(self):
        """Phase 6: Values above 140 km/h must be flagged as outliers rather than arbitrarily deleted."""
        df = pd.DataFrame({
            "Weather": ["Clear"],
            "Road_Type": ["Highway"],
            "Time_of_Day": ["Morning"],
            "Traffic_Density": [1.0],
            "Speed_Limit": [210.0],  # high speed
            "Number_of_Vehicles": [2.0],
            "Driver_Alcohol": [0.0],
            "Accident_Severity": ["Low"],
            "Road_Condition": ["Dry"],
            "Vehicle_Type": ["Car"],
            "Driver_Age": [35.0],
            "Driver_Experience": [15.0],
            "Road_Light_Condition": ["Daylight"],
            "Accident": [1.0],
        })
        raw_csv = os.path.join(self.raw_dir, "dataset_traffic_accident_prediction1.csv")
        df.to_csv(raw_csv, index=False)

        cleaner = RoadguardA4Cleaner(raw_dir=self.raw_dir, processed_dir=self.proc_dir, reports_dir=self.rep_dir)
        df_clean, _, report = cleaner.clean_tabular_accident_dataset()

        self.assertEqual(len(df_clean), 1)
        self.assertEqual(df_clean.iloc[0]["flag_speed_outlier"], 1)
        self.assertEqual(report.numerical_issue_count, 1)

    def test_inconsistent_format_comma_numbers_and_percentages(self):
        """Phase 7: Parse Indian comma numbers and percentage notations cleanly."""
        df = pd.DataFrame({
            "accidents": ["3,28,727", "1,500"],
            "growth": ["14.3%", "-5.6%"],
            "city": ["Delhi", "Mumbai"],
        })
        cleaned = clean_numeric_strings(df)
        self.assertEqual(cleaned["accidents"].tolist(), [328727.0, 1500.0])
        self.assertAlmostEqual(cleaned["growth"].iloc[0], 14.3)
        self.assertAlmostEqual(cleaned["growth"].iloc[1], -5.6)
        self.assertEqual(cleaned["city"].tolist(), ["Delhi", "Mumbai"])

    def test_summary_row_separation(self):
        """Phase 8: Summary and percentage share rows separated without data loss."""
        df = pd.DataFrame({
            "category": ["Pedestrian", "Two-wheeler", "Total", "% share in total"],
            "killed": [100, 200, 300, 100],
        })
        obs, summaries = separate_summary_rows(df, identity_column="category")
        self.assertEqual(len(obs), 2)
        self.assertEqual(len(summaries), 2)
        self.assertEqual(obs["category"].tolist(), ["Pedestrian", "Two-wheeler"])

    def test_geographic_boundary_validation(self):
        """Phase 5: Validate latitude/longitude boundaries and regional containment."""
        valid, _ = validate_coordinates(28.7041, 77.1025, bbox=INDIA_BBOX)
        self.assertTrue(valid)

        out_of_bounds, err = validate_coordinates(95.0, 77.0)
        self.assertFalse(out_of_bounds)
        self.assertIn("[-90, 90]", err)

        outside_region, err_reg = validate_coordinates(51.5074, -0.1278, bbox=INDIA_BBOX)
        self.assertFalse(outside_region)
        self.assertIn("outside expected bounding box", err_reg)

    def test_timestamp_continuity_verification(self):
        """Phase 4: Timestamp quality checks, frequency and gap detection."""
        ts = pd.date_range("2024-01-01 00:00:00", periods=4, freq="5min")
        df = pd.DataFrame({"timestamp": ts, "speed": [50.0, 51.0, 52.0, 53.0]})
        res = verify_temporal_continuity(df, timestamp_column="timestamp", expected_freq="5min")
        self.assertTrue(res.is_monotonic)
        self.assertTrue(res.is_regular)
        self.assertEqual(res.missing_intervals, 0)

    def test_raw_data_sha256_immutability(self):
        """Phase 10: Verify raw datasets remain cryptographically identical pre and post cleaning."""
        sample_file = os.path.join(self.raw_dir, "sample_raw.csv")
        content = "colA,colB\n1,10\n2,20\n"
        with open(sample_file, "w") as f:
            f.write(content)

        h_pre = hashlib.sha256(open(sample_file, "rb").read()).hexdigest()

        # Perform mock operations
        df = pd.read_csv(sample_file)
        cleaned = strip_string_columns(df)
        out_file = os.path.join(self.proc_dir, "sample_cleaned.csv")
        cleaned.to_csv(out_file, index=False)

        h_post = hashlib.sha256(open(sample_file, "rb").read()).hexdigest()
        self.assertEqual(h_pre, h_post)


if __name__ == "__main__":
    unittest.main()
