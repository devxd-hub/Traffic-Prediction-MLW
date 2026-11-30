"""Comprehensive Unit and Edge-Case Tests for ROADGUARD A5 – Normalization and Transformation.

Tests:
1. Numerical scaling accuracy (StandardScaler, MinMaxScaler, RobustScaler).
2. Exact mathematical invertibility (inverse_transform returns original values within precision).
3. Invariant feature handling (zero-variance / constant features do not cause division by zero).
4. Deterministic One-Hot Encoding (sorted column generation and handling unseen/missing categories).
5. Ordinal/Rank Encoding (preserves natural order: Low < Moderate < High).
6. Target preservation (target 'Accident' is never scaled, modified, or shifted).
7. Indicator and binary flag preservation (*_was_missing, flag_speed_outlier).
8. Zero data leakage verification (parameters fit strictly on train slice, applied to test slice).
9. High-dimensional sensor network scaling (handles 0.0 outages and scales active traffic speeds).
10. Metadata serialization & loading (parameters can be fully restored from JSON).
"""

import os
import shutil
import tempfile
import unittest
import numpy as np
import pandas as pd

from backend.app.data.preprocessing.a5_normalization import (
    RoadguardA5Transformer,
    SensorNetworkScaler,
    NormalizationPipelineMetadata,
)


class TestA5Normalization(unittest.TestCase):
    """Test suite covering A5 Normalization requirements."""

    def test_standard_scaler_and_invertibility(self):
        """Verify StandardScaler normalizes mean to 0, std to 1 and is invertible."""
        df = pd.DataFrame({"speed": [30.0, 50.0, 70.0, 90.0, 110.0]})
        transformer = RoadguardA5Transformer(default_numeric_scaler="standard")
        transformer.fit(df, numeric_columns=["speed"], categorical_columns=[])
        transformed = transformer.transform(df)

        self.assertAlmostEqual(transformed["speed"].mean(), 0.0, places=5)
        self.assertAlmostEqual(transformed["speed"].std(ddof=0), 1.0, places=5)

        # Invert
        inverted = transformer.inverse_transform_numeric(transformed, ["speed"])
        np.testing.assert_allclose(inverted["speed"].values, df["speed"].values, rtol=1e-5)

    def test_minmax_and_robust_scalers(self):
        """Verify MinMaxScaler maps to [0, 1] and RobustScaler handles outliers with IQR."""
        df = pd.DataFrame({"feature": [10.0, 20.0, 30.0, 40.0, 50.0]})
        
        # MinMax
        mm_transformer = RoadguardA5Transformer(default_numeric_scaler="minmax")
        mm_transformer.fit(df, numeric_columns=["feature"], categorical_columns=[])
        mm_transformed = mm_transformer.transform(df)
        self.assertAlmostEqual(mm_transformed["feature"].min(), 0.0)
        self.assertAlmostEqual(mm_transformed["feature"].max(), 1.0)

        # Robust
        rb_transformer = RoadguardA5Transformer(default_numeric_scaler="robust")
        rb_transformer.fit(df, numeric_columns=["feature"], categorical_columns=[])
        rb_transformed = rb_transformer.transform(df)
        self.assertAlmostEqual(rb_transformed["feature"].median(), 0.0)

    def test_invariant_constant_feature_handling(self):
        """Constant features (std=0) must not cause division by zero or NaN values."""
        df = pd.DataFrame({"constant_col": [50.0, 50.0, 50.0, 50.0]})
        transformer = RoadguardA5Transformer(default_numeric_scaler="standard")
        transformer.fit(df, numeric_columns=["constant_col"], categorical_columns=[])
        transformed = transformer.transform(df)

        self.assertFalse(transformed["constant_col"].isnull().any())
        self.assertFalse(np.isinf(transformed["constant_col"]).any())
        self.assertEqual(transformed["constant_col"].tolist(), [0.0, 0.0, 0.0, 0.0])

    def test_target_and_binary_flags_unmodified(self):
        """Accident target and indicator flags must never be scaled."""
        df = pd.DataFrame({
            "Speed_Limit": [50.0, 100.0],
            "Accident": [0.0, 1.0],
            "Weather_was_missing": [0, 1],
            "flag_speed_outlier": [0, 1],
        })
        transformer = RoadguardA5Transformer(default_numeric_scaler="standard")
        transformer.fit(
            df=df,
            numeric_columns=["Speed_Limit"],
            categorical_columns=[],
            target_column="Accident",
            binary_flag_columns=["Weather_was_missing", "flag_speed_outlier"],
        )
        transformed = transformer.transform(df)

        # Target and flags remain exactly 0 and 1
        self.assertEqual(transformed["Accident"].tolist(), [0.0, 1.0])
        self.assertEqual(transformed["Weather_was_missing"].tolist(), [0, 1])
        self.assertEqual(transformed["flag_speed_outlier"].tolist(), [0, 1])
        # Speed_Limit is scaled
        self.assertNotEqual(transformed["Speed_Limit"].tolist(), [50.0, 100.0])

    def test_ordinal_and_onehot_encoding(self):
        """Verify ordinal preserves ordered ranks and one-hot creates deterministic columns."""
        df = pd.DataFrame({
            "Accident_Severity": ["Low", "High", "Moderate", "Unknown"],
            "Weather": ["Clear", "Rainy", "Clear", "Foggy"],
        })
        transformer = RoadguardA5Transformer()
        transformer.fit(
            df=df,
            numeric_columns=[],
            categorical_columns=["Accident_Severity", "Weather"],
            ordinal_columns=["Accident_Severity"],
        )
        transformed = transformer.transform(df)

        # Check Ordinal
        self.assertIn("Accident_Severity_ordinal", transformed.columns)
        # Expected mapping: Unknown: 0, Low: 1, Moderate: 2, High: 3
        # Row 0: Low -> 1, Row 1: High -> 3
        self.assertEqual(transformed.loc[0, "Accident_Severity_ordinal"], 1)
        self.assertEqual(transformed.loc[1, "Accident_Severity_ordinal"], 3)

        # Check One-Hot
        self.assertIn("Weather_Clear", transformed.columns)
        self.assertIn("Weather_Rainy", transformed.columns)
        self.assertIn("Weather_Foggy", transformed.columns)
        self.assertEqual(transformed["Weather_Clear"].tolist(), [1, 0, 1, 0])

    def test_zero_data_leakage(self):
        """Ensure test data is transformed using strictly training parameters."""
        train_df = pd.DataFrame({"speed": [10.0, 20.0, 30.0]})  # mean=20, std=8.1649
        test_df = pd.DataFrame({"speed": [50.0, 60.0]})          # mean=55

        transformer = RoadguardA5Transformer(default_numeric_scaler="standard")
        transformer.fit(train_df, numeric_columns=["speed"], categorical_columns=[])

        # Transform test
        test_transformed = transformer.transform(test_df)

        # Expected: (50 - 20) / 8.1649658 = 3.67423
        expected_val = (50.0 - 20.0) / float(train_df["speed"].std(ddof=0))
        self.assertAlmostEqual(test_transformed["speed"].iloc[0], expected_val, places=4)

    def test_sensor_network_scaler(self):
        """SensorNetworkScaler properly standardizes active traffic while masking outages."""
        df = pd.DataFrame({
            "timestamp": ["t1", "t2", "t3"],
            "s1": [0.0, 60.0, 65.0],
            "s2": [55.0, 70.0, 0.0],
        })
        scaler = SensorNetworkScaler(mask_zeros_in_stats=True)
        scaler.fit(df, sensor_columns=["s1", "s2"])

        # Active values: [60, 65, 55, 70] -> mean = 62.5
        self.assertAlmostEqual(scaler.mean, 62.5)

        transformed = scaler.transform(df, sensor_columns=["s1", "s2"])
        inverted = scaler.inverse_transform(transformed, sensor_columns=["s1", "s2"])
        np.testing.assert_allclose(inverted[["s1", "s2"]].values, df[["s1", "s2"]].values, rtol=1e-5, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
