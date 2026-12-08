"""Canonical taxonomy, scope configuration, and output contracts for ROADGUARD A29.

Defines what constitutes a statistical traffic anomaly vs. a possible traffic
disruption vs. an externally confirmed incident without implementing detection
models yet (implemented in A30).
"""

from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, FrozenSet, Optional, Tuple

from backend.app.ml.traffic.forecasting_config import (
    DEFAULT_DATASET_SPECS,
    DEFAULT_HARMONIZED_PARQUET,
    DatasetForecastSpec,
    PROJECT_ROOT,
)

DEFAULT_ANOMALY_DOCS_DIR = PROJECT_ROOT / "docs" / "ml" / "anomaly"
DEFAULT_ANOMALY_REPORTS_DIR = PROJECT_ROOT / "reports" / "anomaly"


class EventCategory(str, Enum):
    """Strict three-tier semantic distinction mandated by A29."""

    STATISTICAL_ANOMALY = "STATISTICAL_ANOMALY"
    TRAFFIC_DISRUPTION = "TRAFFIC_DISRUPTION"
    CONFIRMED_INCIDENT = "CONFIRMED_INCIDENT"


# Automated unsupervised / residual detectors MUST NEVER emit CONFIRMED_INCIDENT
AUTOMATED_DETECTOR_ALLOWED_CATEGORIES: FrozenSet[EventCategory] = frozenset(
    {EventCategory.STATISTICAL_ANOMALY, EventCategory.TRAFFIC_DISRUPTION}
)


class ObservationStatus(str, Enum):
    """Operational observation state emitted by future A30 anomaly detectors."""

    NORMAL = "NORMAL"
    STATISTICAL_ANOMALY = "STATISTICAL_ANOMALY"
    POSSIBLE_TRAFFIC_DISRUPTION = "POSSIBLE_TRAFFIC_DISRUPTION"
    SENSOR_OUTAGE_EXCLUDED = "SENSOR_OUTAGE_EXCLUDED"


# Verified monitored inputs vs explicitly unavailable traffic variables in current repo
MONITORED_VARIABLES: Tuple[str, ...] = (
    "traffic_speed",
    "speed_change",
    "speed_pct_change",
    "speed_rolling_mean",
    "speed_rolling_std",
)

UNAVAILABLE_TRAFFIC_VARIABLES: Tuple[str, ...] = (
    "traffic_flow",
    "traffic_volume",
    "lane_occupancy",
    "verified_incident_label",
    "road_id",
    "graph_edge_id",
)

ZERO_OUTAGE_POLICY_NOTE = (
    "Zero values (0.0 mph) and NaNs in METR-LA (8.1094%) and PEMS-BAY (0.0031%) represent "
    "sensor/loop-detector dropouts and must be isolated as SENSOR_OUTAGE_EXCLUDED rather "
    "than scored as abrupt slowdowns or accidents."
)


@dataclass(frozen=True)
class AnomalyDetectionScopeConfig:
    """Configuration defining valid spatial/temporal scope for A30 detectors."""

    harmonized_parquet_path: Path = DEFAULT_HARMONIZED_PARQUET
    sampling_interval_minutes: int = 5
    context_window_steps: int = 12  # 60-minute backward window matching A17/A23
    disruption_persistence_steps: int = 3  # >=15 min sustained deviation for disruption tier
    unit: str = "mph"
    zero_is_sensor_outage: bool = True
    spatial_entity_level: str = "sensor_id"  # road_id 100% null (0/532 geocoded)
    dataset_specs: Dict[str, DatasetForecastSpec] = field(
        default_factory=lambda: dict(DEFAULT_DATASET_SPECS)
    )

    def __post_init__(self) -> None:
        if self.sampling_interval_minutes <= 0:
            raise ValueError("sampling_interval_minutes must be > 0.")
        if self.context_window_steps < 2:
            raise ValueError("context_window_steps must be >= 2.")
        if self.disruption_persistence_steps < 1:
            raise ValueError("disruption_persistence_steps must be >= 1.")
        object.__setattr__(
            self, "harmonized_parquet_path", Path(self.harmonized_parquet_path)
        )


@dataclass(frozen=True)
class AnomalyOutputContract:
    """Standardized schema separating anomaly score from non-existent accident probability."""

    event_id: str
    dataset_id: str
    sensor_id: str
    road_id: Optional[str]  # Strictly None unless verified sensor-to-road mapping exists
    timestamp: str
    observation_status: ObservationStatus
    event_category: Optional[EventCategory]  # None when NORMAL or SENSOR_OUTAGE_EXCLUDED
    anomaly_score: Optional[float]  # Unsupervised deviation score (NOT accident probability)
    detection_threshold: float
    observed_speed_mph: Optional[float]
    expected_baseline_speed_mph: Optional[float]
    consecutive_anomalous_steps: int
    detection_confidence: Optional[float] = None  # None: no labeled incident ground truth
    confidence_note: str = (
        "No ground-truth incident labels exist in METR-LA/PEMS-BAY; anomaly_score measures "
        "statistical deviation rather than calibrated incident probability."
    )
    explanation: str = ""

    def __post_init__(self) -> None:
        if self.event_category == EventCategory.CONFIRMED_INCIDENT:
            raise ValueError(
                "Automated anomaly detectors cannot emit CONFIRMED_INCIDENT without external verified incident records."
            )

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["observation_status"] = self.observation_status.value
        payload["event_category"] = (
            self.event_category.value if self.event_category is not None else None
        )
        return payload
