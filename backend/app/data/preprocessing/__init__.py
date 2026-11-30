"""ROADGUARD Data Preprocessing Package.

Submodules:
- config: Centralized schema and directory configuration
- lineage: Lineage tracking, record tagging, and audit trail
- cleaning: Missing value handling, duplicate detection, string stripping, type casting
- normalization: Robust numerical scaling, categorical encoding, scale metadata tracking
- temporal: Datetime parsing, frequency verification, cyclical encoding, lag feature generation
- geospatial: Coordinate validation, bounding box checks, spatial distance calculation, geocoding
- validation: Complete schema validation rules, boundary checks, anomaly alerts
- reporting: Quality audit generation, JSON/Markdown summaries, error isolating
- pipeline: End-to-end orchestration pipeline
"""

from .config import (
    DatasetSchemaConfig,
    ACCIDENT_PREDICTION_SCHEMA,
    SENSOR_DATA_SCHEMA,
    INDIAN_CITIES_COORDINATES,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    REPORTS_DIR,
)

__all__ = [
    "DatasetSchemaConfig",
    "ACCIDENT_PREDICTION_SCHEMA",
    "SENSOR_DATA_SCHEMA",
    "INDIAN_CITIES_COORDINATES",
    "PROJECT_ROOT",
    "RAW_DATA_DIR",
    "PROCESSED_DATA_DIR",
    "REPORTS_DIR",
]
