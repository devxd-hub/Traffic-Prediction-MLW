"""Schemas, constants, and validation exceptions for ROADGUARD Experiment Tracking (A37)."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
DEFAULT_REGISTRY_DB_NAME = "roadguard_experiments.db"
TRACKING_SCHEMA_VERSION = "A37.1.0"
EXPERIMENT_NAME_PREFIX = "roadguard"

VALID_RUN_STATUSES: Tuple[str, ...] = ("RUNNING", "FINISHED", "FAILED", "BLOCKED")
VALID_ARTIFACT_TYPES: Tuple[str, ...] = (
    "model",
    "preprocessing",
    "config",
    "report",
    "plot",
    "metadata",
)


class RegistryError(Exception):
    """Base controlled exception for ROADGUARD experiment tracking."""


class RegistryValidationError(RegistryError, ValueError):
    """Raised when experiment/run identifiers, metrics, parameters, or paths are invalid."""


class RegistryNotFoundError(RegistryError, KeyError):
    """Raised when a requested experiment or run ID does not exist in tracking storage."""


@dataclass(frozen=True)
class ExperimentRecord:
    """Logical experiment grouping related training/evaluation runs."""

    experiment_id: str
    experiment_name: str
    task_domain: str
    description: str = ""
    created_at_utc: str = ""

    def __post_init__(self) -> None:
        if not self.experiment_id.strip():
            raise RegistryValidationError("experiment_id must be non-empty.")
        if not self.experiment_name.strip():
            raise RegistryValidationError("experiment_name must be non-empty.")
        if not self.task_domain.strip():
            raise RegistryValidationError("task_domain must be non-empty.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DatasetMetadataRecord:
    """Dataset identity, fingerprint, schema, and split provenance without fabricating gaps."""

    dataset_name: str
    dataset_source: str
    target_variable: str
    dataset_version: Optional[str] = None
    dataset_fingerprint: Optional[str] = None
    dimensions: Dict[str, Any] = field(default_factory=dict)
    feature_schema: Tuple[str, ...] = field(default_factory=tuple)
    split_info: Dict[str, Any] = field(default_factory=dict)
    missing_fields: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.dataset_name.strip():
            raise RegistryValidationError("dataset_name must be non-empty.")
        if not self.dataset_source.strip():
            raise RegistryValidationError("dataset_source must be non-empty.")
        if not self.target_variable.strip():
            raise RegistryValidationError("target_variable must be non-empty.")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["feature_schema"] = list(self.feature_schema)
        d["missing_fields"] = list(self.missing_fields)
        return d


@dataclass(frozen=True)
class ArtifactRecord:
    """Tracked artifact path with integrity metadata (never duplicates binary model files)."""

    artifact_name: str
    artifact_type: str
    artifact_path: str
    exists_on_disk: bool
    size_bytes: Optional[int] = None
    sha256_checksum: Optional[str] = None
    note: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.artifact_name.strip():
            raise RegistryValidationError("artifact_name must be non-empty.")
        if self.artifact_type not in VALID_ARTIFACT_TYPES:
            raise RegistryValidationError(
                f"Invalid artifact_type '{self.artifact_type}'; expected {VALID_ARTIFACT_TYPES}."
            )
        if not self.artifact_path.strip():
            raise RegistryValidationError("artifact_path must be non-empty.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RunRecord:
    """Core identity and lifecycle record for one tracked experiment run."""

    run_id: str
    experiment_id: str
    experiment_name: str
    run_name: str
    task_id: str
    model_name: str
    model_version: Optional[str]
    status: str
    start_time_utc: str
    end_time_utc: Optional[str] = None
    tags: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for req in ("run_id", "experiment_id", "experiment_name", "run_name", "task_id", "model_name"):
            val = getattr(self, req)
            if not isinstance(val, str) or not val.strip():
                raise RegistryValidationError(f"'{req}' must be a non-empty string.")
        if self.status not in VALID_RUN_STATUSES:
            raise RegistryValidationError(
                f"Invalid run status '{self.status}'; expected one of {VALID_RUN_STATUSES}."
            )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RunManifest:
    """Full self-contained JSON manifest persisted alongside SQLite index for a run."""

    schema_version: str
    run: RunRecord
    parameters: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, float] = field(default_factory=dict)
    datasets: Tuple[DatasetMetadataRecord, ...] = field(default_factory=tuple)
    evaluation_metadata: Dict[str, Any] = field(default_factory=dict)
    artifacts: Tuple[ArtifactRecord, ...] = field(default_factory=tuple)
    environment_info: Dict[str, Any] = field(default_factory=dict)
    reproducibility_status: str = "PARTIAL"
    missing_metadata: Tuple[str, ...] = field(default_factory=tuple)
    notes: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run": self.run.to_dict(),
            "parameters": self.parameters,
            "metrics": self.metrics,
            "datasets": [d.to_dict() for d in self.datasets],
            "evaluation_metadata": self.evaluation_metadata,
            "artifacts": [a.to_dict() for a in self.artifacts],
            "environment_info": self.environment_info,
            "reproducibility_status": self.reproducibility_status,
            "missing_metadata": list(self.missing_metadata),
            "notes": list(self.notes),
        }
