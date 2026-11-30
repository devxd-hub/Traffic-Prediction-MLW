"""ROADGUARD Geospatial Data Processing Module (A7).

Handles:
- Coordinate validation (WGS84 EPSG:4326 lat/long boundaries).
- Bounding box containment checking (e.g., India bounding box: lat 6.0-38.0, lon 68.0-98.0; LA/California).
- Geocoding and canonical location mapping for Indian cities and states.
- Great-circle Haversine distance calculations between road nodes/sensors.
- Anomaly quarantine for invalid or impossible spatial coordinates.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from .config import INDIAN_CITIES_COORDINATES


@dataclass(frozen=True)
class BoundingBox:
    """Geographic bounding box in WGS84 coordinates."""
    min_lat: float
    max_lat: float
    min_lon: float
    max_lon: float

    def contains(self, lat: float, lon: float) -> bool:
        """Check whether a point is within the bounding box."""
        return self.min_lat <= lat <= self.max_lat and self.min_lon <= lon <= self.max_lon


# Standard Regional Bounding Boxes
INDIA_BBOX = BoundingBox(min_lat=6.0, max_lat=38.5, min_lon=68.0, max_lon=98.5)
CALIFORNIA_BBOX = BoundingBox(min_lat=32.0, max_lat=42.5, min_lon=-125.0, max_lon=-114.0)


def validate_coordinates(
    lat: float,
    lon: float,
    bbox: Optional[BoundingBox] = None,
) -> Tuple[bool, Optional[str]]:
    """Validate latitude and longitude against WGS84 physical boundaries and optional regional bounding box."""
    if lat is None or lon is None or np.isnan(lat) or np.isnan(lon):
        return False, "Null coordinates"

    # WGS84 global physical limits
    if not (-90.0 <= lat <= 90.0):
        return False, f"Latitude {lat} out of physical range [-90, 90]"
    if not (-180.0 <= lon <= 180.0):
        return False, f"Longitude {lon} out of physical range [-180, 180]"

    # Regional bounding box check
    if bbox is not None and not bbox.contains(lat, lon):
        return False, f"Coordinates ({lat}, {lon}) outside expected bounding box {bbox}"

    return True, None


def haversine_distance_km(
    lat1: float,
    lon1: float,
    lat2: float,
    lon2: float,
) -> float:
    """Calculate the great circle distance between two points on Earth in kilometers using Haversine formula."""
    r = 6371.0  # Earth's radius in kilometers

    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(delta_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(delta_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return r * c


def enrich_with_city_coordinates(
    df: pd.DataFrame,
    city_column: str = "City",
    coord_lookup: Optional[Dict[str, Tuple[float, float]]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """Enrich Indian road accident city datasets with canonical WGS84 coordinates.

    Returns: (enriched_df, unmatched_cities)
    """
    if coord_lookup is None:
        coord_lookup = INDIAN_CITIES_COORDINATES

    df_out = df.copy()
    if city_column not in df_out.columns:
        raise KeyError(f"City column '{city_column}' not found in dataframe.")

    lats = []
    lons = []
    unmatched = []

    for city in df_out[city_column]:
        city_clean = str(city).strip()
        if city_clean in coord_lookup:
            lat, lon = coord_lookup[city_clean]
            lats.append(lat)
            lons.append(lon)
        else:
            lats.append(np.nan)
            lons.append(np.nan)
            if city_clean and city_clean.lower() != "nan" and city_clean.lower() != "total":
                unmatched.append(city_clean)

    df_out["latitude"] = lats
    df_out["longitude"] = lons

    return df_out, list(set(unmatched))
