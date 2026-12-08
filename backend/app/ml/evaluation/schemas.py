"""Schemas and controlled exceptions for ROADGUARD's Unified ML Evaluation Framework."""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import uuid


PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_EVALUATION_REPORTS_DIR = PROJECT_ROOT / "reports" / "ml" / "evaluation"
EVALUATION_FRAMEWORK_VERSION = "EVAL.1.0.0"

VALID_EVALUATION_TASKS: Tuple[str, ...] = (
    "traffic_forecasting_regression",
    "accident_risk_classification",
    "anomaly_detection_unsupervised",
    "anomaly_detection_synthetic_benchmark",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class EvaluationError(Exception):
    """Base controlled exception for ROADGUARD ML evaluation."""


class EvaluationValidationError(EvaluationError, ValueError):
    """Raised when target/prediction shapes, types, NaNs, or inputs are invalid."""


class UnsupportedEvaluationError(EvaluationError):
    """Raised when an invalid metric or missing artifact evaluation is requested."""


@dataclass(frozen=True)
class EvaluationRecord:
    """Standardized evaluation result structure emitted across all ROADGUARD model families."""

    model_name: str
    model_version: str
    task: str
    dataset_reference: str
    evaluation_split: str
    target: str
    metrics: Dict[str, Any]
    evaluation_timestamp: str = field(default_factory=utc_now_iso)
    evaluation_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    schema_version: str = EVALUATION_FRAMEWORK_VERSION
    horizon_minutes: Optional[int] = None
    baseline_comparison: Optional[Dict[str, Any]] = None
    warnings: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        for req in ("model_name", "model_version", "task", "dataset_reference", "evaluation_split", "target"):
            val = getattr(self, req)
            if not isinstance(val, str) or not val.strip():
                raise EvaluationValidationError(f"'{req}' must be a non-empty string.")
        if self.task not in VALID_EVALUATION_TASKS:
            raise EvaluationValidationError(
                f"Unsupported task '{self.task}'; expected one of {VALID_EVALUATION_TASKS}."
            )
        if not isinstance(self.metrics, dict) or not self.metrics:
            raise EvaluationValidationError("metrics dictionary cannot be empty.")

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["warnings"] = list(self.warnings)
        return payload

    def to_flat_row(self) -> Dict[str, Any]:
        """Flatten top-level scalar metrics for CSV/table reporting without losing provenance."""
        row: Dict[str, Any] = {
            "evaluation_id": self.evaluation_id,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "task": self.task,
            "dataset_reference": self.dataset_reference,
            "evaluation_split": self.evaluation_split,
            "horizon_minutes": self.horizon_minutes,
            "target": self.target,
            "evaluation_timestamp": self.evaluation_timestamp,
        }
        for k, v in self.metrics.items():
            if isinstance(v, (int, float, bool, str)) or v is None:
                row[k] = v
        if self.baseline_comparison:
            for k, v in self.baseline_comparison.items():
                if isinstance(v, (int, float, bool, str)) or v is None:
                    row[f"vs_baseline_{k}"] = v
        row["warnings_count"] = len(self.warnings)
        return row
