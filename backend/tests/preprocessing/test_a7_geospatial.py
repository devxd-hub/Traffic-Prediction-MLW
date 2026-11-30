"""Comprehensive Unit and Edge-Case Tests for ROADGUARD A7 – Geospatial Data Processing.

Tests:
1. Physical coordinate interval checks (WGS84 lat: [-90, 90], lon: [-180, 180]).
2. Null, NaN, and malformed coordinate detection.
3. Regional bounding box containment validation (India BBox, California BBox).
4. Great-circle Haversine distance accuracy (verified against known geographic distances: Delhi to Mumbai ~1148 km).
5. Inter-location pairwise distance matrix symmetry and zero diagonal ($d_{ii} = 0, d_{ij} = d_{ji}$).
6. Thresholded Gaussian kernel spatial adjacency matrix generation:
    - Diagonal is 0.
    - Nodes farther than threshold have 0 weight.
    - Nearby nodes have weights bounded in (0, 1].
7. Indian city & state canonical coordinate enrichment.
"""

import unittest
import numpy as np
import pandas as pd

from backend.app.data.preprocessing.a7_geospatial import (
    CALIFORNIA_BBOX,
    INDIA_BBOX,
    INDIAN_STATES_COORDINATES,
    BoundingBox,
    RoadguardA7GeospatialProcessor,
)
from backend.app.data.preprocessing.config import INDIAN_CITIES_COORDINATES


class TestA7GeospatialProcessing(unittest.TestCase):
    """Test suite covering A7 Geospatial Data Processing requirements."""

    def setUp(self):
        self.processor = RoadguardA7GeospatialProcessor()

    def test_coordinate_validation_physical_and_bbox(self):
        """Physical interval and regional bounding box validation."""
        # Valid: Delhi
        valid_delhi, err = self.processor.validate_coordinate_pair(28.7041, 77.1025, bbox=INDIA_BBOX)
        self.assertTrue(valid_delhi)
        self.assertIsNone(err)

        # Invalid: latitude > 90
        inv_lat, err_lat = self.processor.validate_coordinate_pair(95.0, 77.0)
        self.assertFalse(inv_lat)
        self.assertIn("[-90, 90]", err_lat)

        # Invalid: longitude > 180
        inv_lon, err_lon = self.processor.validate_coordinate_pair(20.0, 185.0)
        self.assertFalse(inv_lon)
        self.assertIn("[-180, 180]", err_lon)

        # Null / NaN check
        inv_nan, _ = self.processor.validate_coordinate_pair(np.nan, 77.0)
        self.assertFalse(inv_nan)

        # Outside India Bounding Box: Los Angeles (34.05, -118.24)
        inv_la, err_la = self.processor.validate_coordinate_pair(34.05, -118.24, bbox=INDIA_BBOX)
        self.assertFalse(inv_la)
        self.assertIn("outside bounding box", err_la)

        # Inside California Bounding Box: Los Angeles
        valid_la, _ = self.processor.validate_coordinate_pair(34.05, -118.24, bbox=CALIFORNIA_BBOX)
        self.assertTrue(valid_la)

    def test_haversine_distance_accuracy(self):
        """Haversine distance between Delhi and Mumbai must match physical distance (~1148 km)."""
        delhi = (28.7041, 77.1025)
        mumbai = (19.0760, 72.8777)

        dist = self.processor.haversine_distance(delhi[0], delhi[1], mumbai[0], mumbai[1])
        # Known geodesic distance is approximately 1148 km (+- 15 km)
        self.assertGreater(dist, 1130.0)
        self.assertLess(dist, 1165.0)

        # Distance to self must be 0
        dist_self = self.processor.haversine_distance(delhi[0], delhi[1], delhi[0], delhi[1])
        self.assertEqual(dist_self, 0.0)

    def test_pairwise_distance_matrix_symmetry(self):
        """Distance matrix must be symmetric with zeroes along diagonal."""
        locations = {
            "Delhi": (28.7041, 77.1025),
            "Mumbai": (19.0760, 72.8777),
            "Bengaluru": (12.9716, 77.5946),
        }
        dist_df = self.processor.build_pairwise_distance_matrix(locations)

        # Check shape
        self.assertEqual(dist_df.shape, (3, 3))
        # Zero diagonal
        for name in locations:
            self.assertEqual(dist_df.loc[name, name], 0.0)
        # Symmetry: dist(Delhi, Mumbai) == dist(Mumbai, Delhi)
        self.assertAlmostEqual(dist_df.loc["Delhi", "Mumbai"], dist_df.loc["Mumbai", "Delhi"])
        self.assertAlmostEqual(dist_df.loc["Delhi", "Bengaluru"], dist_df.loc["Bengaluru", "Delhi"])

    def test_spatial_adjacency_matrix(self):
        """Adjacency matrix weights must follow thresholded Gaussian kernel."""
        locations = {
            "CityA": (28.0, 77.0),
            "CityB_Near": (28.1, 77.1),      # ~14 km away
            "CityC_Far": (12.0, 77.0),       # ~1700 km away
        }
        dist_df = self.processor.build_pairwise_distance_matrix(locations)
        adj_df = self.processor.build_spatial_adjacency_matrix(
            dist_df, distance_threshold_km=50.0, sigma_km=20.0
        )

        # Diagonal is 0
        self.assertEqual(adj_df.loc["CityA", "CityA"], 0.0)

        # Nearby node gets positive weight <= 1.0
        w_near = adj_df.loc["CityA", "CityB_Near"]
        self.assertGreater(w_near, 0.0)
        self.assertLessEqual(w_near, 1.0)

        # Far node exceeds threshold (50 km) -> weight must be 0.0
        self.assertEqual(adj_df.loc["CityA", "CityC_Far"], 0.0)

    def test_canonical_coordinates_contained_in_india(self):
        """All predefined Indian cities and states must be inside India bounding box."""
        for city, (lat, lon) in INDIAN_CITIES_COORDINATES.items():
            valid, err = self.processor.validate_coordinate_pair(lat, lon, bbox=INDIA_BBOX)
            self.assertTrue(valid, f"City '{city}' coordinates ({lat}, {lon}) failed: {err}")

        for state, (lat, lon) in INDIAN_STATES_COORDINATES.items():
            valid, err = self.processor.validate_coordinate_pair(lat, lon, bbox=INDIA_BBOX)
            self.assertTrue(valid, f"State '{state}' coordinates ({lat}, {lon}) failed: {err}")


if __name__ == "__main__":
    unittest.main()
