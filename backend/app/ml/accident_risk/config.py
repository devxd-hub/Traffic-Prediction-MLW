"""Configuration and canonical schemas for ROADGUARD A24/A25 Accident Risk Modeling."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_RAW_DATA_DIR = PROJECT_ROOT / "datasets" / "raw"
DEFAULT_ACCIDENT_RISK_DIR = PROJECT_ROOT / "datasets" / "processed" / "accident_risk"
DEFAULT_ACCIDENT_REPORTS_DIR = PROJECT_ROOT / "reports" / "accident_risk"
DEFAULT_ACCIDENT_DOCS_DIR = PROJECT_ROOT / "docs" / "ml" / "accident_risk"
DEFAULT_ROAD_NETWORK_DIR = PROJECT_ROOT / "datasets" / "processed" / "road_network"
DEFAULT_TRAFFIC_HARMONIZED_PARQUET = (
    PROJECT_ROOT / "datasets" / "processed" / "harmonized" / "traffic_harmonized.parquet"
)

TARGET_COLUMN = "accident_risk_label"
SOURCE_TARGET_COLUMN = "Accident"

# Strictly allowed raw scenario/context input columns present at prediction time
ALLOWED_RAW_CATEGORICAL_FEATURES: Tuple[str, ...] = (
    "Weather",
    "Road_Type",
    "Time_of_Day",
    "Road_Condition",
    "Vehicle_Type",
    "Road_Light_Condition",
)

ALLOWED_RAW_NUMERIC_FEATURES: Tuple[str, ...] = (
    "Traffic_Density",
    "Speed_Limit",
    "Number_of_Vehicles",
    "Driver_Alcohol",
    "Driver_Age",
    "Driver_Experience",
)

# Outcome / post-incident / audit columns strictly prohibited from model feature matrix X
EXCLUDED_LEAKAGE_COLUMNS: Tuple[str, ...] = (
    "Accident_Severity",
    "Accident_Severity_was_missing",
    "Accident",
    "accident_risk_label",
    "quarantine_reason",
    "split",
    "record_id",
)

ENGINEERED_RISK_FEATURES: Tuple[str, ...] = (
    "time_of_day_approx_hour",
    "time_of_day_sin",
    "time_of_day_cos",
    "is_rush_hour_estimate",
    "is_adverse_weather",
    "is_adverse_road_condition",
    "is_low_visibility",
    "driver_age_minus_experience",
    "driver_license_margin_flag",
    "missing_feature_count",
)

RISK_TIER_LABELS: Tuple[str, str, str] = ("LOW", "MODERATE", "HIGH")

DEFAULT_RISK_TIER_THRESHOLDS: Dict[str, float] = {
    "low_max_exclusive": 0.30,
    "moderate_max_exclusive": 0.60,
}

# Indian annual city macro tables (2023-2024) kept strictly separate from tabular training rows
INDIAN_CITY_MACRO_FILES: Tuple[str, ...] = (
    "road-accidents-2024-cities-accidents-fatalities.csv",
    "road-accidents-2024-cities-fatalities-mode.csv",
    "road-accidents-2024-cities-fatalities-traffic-violation.csv",
)


@dataclass(frozen=True)
class AccidentRiskConfig:
    """Configuration for A24 target policy and A25 risk-data preparation."""

    raw_dir: Path = DEFAULT_RAW_DATA_DIR
    processed_dir: Path = DEFAULT_ACCIDENT_RISK_DIR
    reports_dir: Path = DEFAULT_ACCIDENT_REPORTS_DIR
    docs_dir: Path = DEFAULT_ACCIDENT_DOCS_DIR
    road_network_dir: Path = DEFAULT_ROAD_NETWORK_DIR
    traffic_harmonized_parquet: Path = DEFAULT_TRAFFIC_HARMONIZED_PARQUET
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_state: int = 42
    speed_outlier_threshold: float = 140.0
    driver_license_min_age: float = 14.0
    tier_thresholds: Dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_RISK_TIER_THRESHOLDS)
    )

    def __post_init__(self) -> None:
        ratio_sum = self.train_ratio + self.val_ratio + self.test_ratio
        if not (0.999 <= ratio_sum <= 1.001):
            raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum:.4f}.")
        if min(self.train_ratio, self.val_ratio, self.test_ratio) <= 0.0:
            raise ValueError("All split ratios must be > 0.")
        object.__setattr__(self, "raw_dir", Path(self.raw_dir))
        object.__setattr__(self, "processed_dir", Path(self.processed_dir))
        object.__setattr__(self, "reports_dir", Path(self.reports_dir))
        object.__setattr__(self, "docs_dir", Path(self.docs_dir))
        object.__setattr__(self, "road_network_dir", Path(self.road_network_dir))
        object.__setattr__(
            self, "traffic_harmonized_parquet", Path(self.traffic_harmonized_parquet)
        )
