"""Local SQLite + JSON manifest experiment tracker for ROADGUARD (A37).

Designed as a zero-infrastructure alternative to MLflow (not installed in the repo),
requiring no tracking server or cloud account, storing queryable SQLite metadata in
`<tracking_dir>/roadguard_experiments.db` and self-contained JSON run manifests in
`<tracking_dir>/runs/<experiment_slug>/<run_id>/run_manifest.json`.
"""

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import re
import sqlite3
import sys
import threading
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence
import uuid

from .schemas import (
    DEFAULT_EXPERIMENTS_DIR,
    DEFAULT_REGISTRY_DB_NAME,
    EXPERIMENT_NAME_PREFIX,
    PROJECT_ROOT,
    TRACKING_SCHEMA_VERSION,
    VALID_RUN_STATUSES,
    ArtifactRecord,
    DatasetMetadataRecord,
    ExperimentRecord,
    RegistryNotFoundError,
    RegistryValidationError,
    RunManifest,
    RunRecord,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slugify(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name.strip()).strip("_")


def format_experiment_name(task_domain: str, pipeline_name: str) -> str:
    """Enforce consistent `roadguard/<task_domain>/<pipeline_name>` naming convention."""
    d = _slugify(task_domain.lower())
    p = _slugify(pipeline_name.lower())
    if not d or not p:
        raise RegistryValidationError("Both task_domain and pipeline_name must be non-empty.")
    return f"{EXPERIMENT_NAME_PREFIX}/{d}/{p}"


def compute_file_sha256(path: Path, chunk_size: int = 1 << 20) -> Optional[str]:
    """Compute SHA-256 hex digest of an existing file without loading multi-GB blobs in RAM."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def capture_environment_info() -> Dict[str, Any]:
    """Safely capture Python runtime and installed ML dependency versions without importing TF."""
    packages = (
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "xgboost",
        "tensorflow",
        "shap",
        "joblib",
        "networkx",
    )
    versions: Dict[str, Optional[str]] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "package_versions": versions,
    }


def _to_relative_str(path: Path) -> str:
    p = Path(path)
    try:
        return str(p.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    except Exception:
        return str(p)


class ExperimentTracker:
    """Thread-safe local SQLite + JSON experiment and artifact registry."""

    def __init__(
        self,
        tracking_dir: Path = DEFAULT_EXPERIMENTS_DIR,
        db_name: str = DEFAULT_REGISTRY_DB_NAME,
    ) -> None:
        self.tracking_dir = Path(tracking_dir)
        self.db_path = self.tracking_dir / db_name
        self.runs_dir = self.tracking_dir / "runs"
        self._lock = threading.RLock()
        self._init_storage()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_storage(self) -> None:
        self.tracking_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    experiment_id TEXT PRIMARY KEY,
                    experiment_name TEXT UNIQUE NOT NULL,
                    task_domain TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    created_at_utc TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    experiment_id TEXT NOT NULL,
                    experiment_name TEXT NOT NULL,
                    run_name TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT,
                    status TEXT NOT NULL,
                    start_time_utc TEXT NOT NULL,
                    end_time_utc TEXT,
                    tags_json TEXT NOT NULL DEFAULT '{}',
                    canonical_key TEXT UNIQUE,
                    manifest_path TEXT NOT NULL,
                    FOREIGN KEY (experiment_id) REFERENCES experiments(experiment_id)
                );
                CREATE TABLE IF NOT EXISTS metrics (
                    run_id TEXT NOT NULL,
                    metric_key TEXT NOT NULL,
                    metric_value REAL NOT NULL,
                    PRIMARY KEY (run_id, metric_key),
                    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
                );
                CREATE TABLE IF NOT EXISTS params (
                    run_id TEXT NOT NULL,
                    param_key TEXT NOT NULL,
                    param_value_json TEXT NOT NULL,
                    PRIMARY KEY (run_id, param_key),
                    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
                );
                """
            )

    def _manifest_file(self, experiment_name: str, run_id: str) -> Path:
        return self.runs_dir / _slugify(experiment_name) / run_id / "run_manifest.json"

    def _read_manifest_or_raise(self, run_id: str) -> RunManifest:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT manifest_path FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        if row is None:
            raise RegistryNotFoundError(f"Run '{run_id}' does not exist in tracker.")
        m_path = Path(row["manifest_path"])
        if not m_path.is_absolute():
            m_path = PROJECT_ROOT / m_path
        if not m_path.exists():
            raise RegistryNotFoundError(
                f"Run '{run_id}' DB record exists, but manifest file is missing at '{m_path}'."
            )
        raw = json.loads(m_path.read_text(encoding="utf-8"))
        run_d = raw["run"]
        return RunManifest(
            schema_version=raw.get("schema_version", TRACKING_SCHEMA_VERSION),
            run=RunRecord(**run_d),
            parameters=raw.get("parameters", {}),
            metrics=raw.get("metrics", {}),
            datasets=tuple(
                DatasetMetadataRecord(
                    dataset_name=d["dataset_name"],
                    dataset_source=d["dataset_source"],
                    target_variable=d["target_variable"],
                    dataset_version=d.get("dataset_version"),
                    dataset_fingerprint=d.get("dataset_fingerprint"),
                    dimensions=d.get("dimensions", {}),
                    feature_schema=tuple(d.get("feature_schema", [])),
                    split_info=d.get("split_info", {}),
                    missing_fields=tuple(d.get("missing_fields", [])),
                )
                for d in raw.get("datasets", [])
            ),
            evaluation_metadata=raw.get("evaluation_metadata", {}),
            artifacts=tuple(ArtifactRecord(**a) for a in raw.get("artifacts", [])),
            environment_info=raw.get("environment_info", {}),
            reproducibility_status=raw.get("reproducibility_status", "PARTIAL"),
            missing_metadata=tuple(raw.get("missing_metadata", [])),
            notes=tuple(raw.get("notes", [])),
        )

    def _write_manifest(self, manifest: RunManifest) -> Path:
        m_path = self._manifest_file(manifest.run.experiment_name, manifest.run.run_id)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")
        return m_path

    # ------------------------------------------------------------------
    # Experiment Lifecycle
    # ------------------------------------------------------------------
    def create_experiment(
        self,
        experiment_name: str,
        task_domain: str,
        description: str = "",
        exist_ok: bool = True,
    ) -> ExperimentRecord:
        if not isinstance(experiment_name, str) or not experiment_name.strip():
            raise RegistryValidationError("experiment_name must be non-empty.")
        clean_name = experiment_name.strip()

        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM experiments WHERE experiment_name = ?", (clean_name,)
            ).fetchone()
            if existing is not None:
                if not exist_ok:
                    raise RegistryValidationError(f"Experiment '{clean_name}' already exists.")
                return ExperimentRecord(**dict(existing))

            rec = ExperimentRecord(
                experiment_id=str(uuid.uuid4()),
                experiment_name=clean_name,
                task_domain=task_domain.strip(),
                description=description.strip(),
                created_at_utc=_utc_now(),
            )
            conn.execute(
                """
                INSERT INTO experiments (experiment_id, experiment_name, task_domain, description, created_at_utc)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    rec.experiment_id,
                    rec.experiment_name,
                    rec.task_domain,
                    rec.description,
                    rec.created_at_utc,
                ),
            )
            return rec

    def get_experiment(self, experiment_name_or_id: str) -> Optional[ExperimentRecord]:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM experiments WHERE experiment_name = ? OR experiment_id = ?",
                (experiment_name_or_id, experiment_name_or_id),
            ).fetchone()
        return ExperimentRecord(**dict(row)) if row is not None else None

    def list_experiments(self) -> List[ExperimentRecord]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM experiments ORDER BY created_at_utc ASC, experiment_name ASC"
            ).fetchall()
        return [ExperimentRecord(**dict(r)) for r in rows]

    # ------------------------------------------------------------------
    # Run Lifecycle & Structured Logging
    # ------------------------------------------------------------------
    def start_run(
        self,
        experiment_name: str,
        *,
        run_name: str,
        task_id: str,
        model_name: str,
        model_version: Optional[str] = None,
        status: str = "RUNNING",
        tags: Optional[Mapping[str, str]] = None,
        task_domain: Optional[str] = None,
        source_run_timestamp: Optional[str] = None,
        canonical_key: Optional[str] = None,
        capture_env: bool = True,
        reproducibility_status: str = "PARTIAL",
        missing_metadata: Sequence[str] = (),
        notes: Sequence[str] = (),
    ) -> RunRecord:
        if status not in VALID_RUN_STATUSES:
            raise RegistryValidationError(f"Invalid status '{status}'.")

        exp = self.get_experiment(experiment_name)
        if exp is None:
            inferred_domain = task_domain or (
                experiment_name.split("/")[1] if "/" in experiment_name else "general"
            )
            exp = self.create_experiment(experiment_name, task_domain=inferred_domain, exist_ok=True)

        clean_tags = {str(k): str(v) for k, v in (tags or {}).items()}
        with self._lock, self._connect() as conn:
            if canonical_key is not None:
                prev = conn.execute(
                    "SELECT run_id, manifest_path FROM runs WHERE canonical_key = ?", (canonical_key,)
                ).fetchone()
                if prev is not None:
                    old_id = str(prev["run_id"])
                    old_m = Path(str(prev["manifest_path"]))
                    if not old_m.is_absolute():
                        old_m = PROJECT_ROOT / old_m
                    if old_m.exists():
                        old_m.unlink(missing_ok=True)
                        if old_m.parent.exists() and not any(old_m.parent.iterdir()):
                            old_m.parent.rmdir()
                    conn.execute("DELETE FROM runs WHERE run_id = ?", (old_id,))

            run_id = str(uuid.uuid4())
            start_ts = source_run_timestamp or _utc_now()
            end_ts = start_ts if status in ("FINISHED", "FAILED", "BLOCKED") else None

            run_rec = RunRecord(
                run_id=run_id,
                experiment_id=exp.experiment_id,
                experiment_name=exp.experiment_name,
                run_name=run_name,
                task_id=task_id,
                model_name=model_name,
                model_version=model_version,
                status=status,
                start_time_utc=start_ts,
                end_time_utc=end_ts,
                tags=clean_tags,
            )
            manifest = RunManifest(
                schema_version=TRACKING_SCHEMA_VERSION,
                run=run_rec,
                environment_info=capture_environment_info() if capture_env else {},
                reproducibility_status=reproducibility_status,
                missing_metadata=tuple(missing_metadata),
                notes=tuple(notes),
            )
            m_path = self._write_manifest(manifest)

            conn.execute(
                """
                INSERT INTO runs (
                    run_id, experiment_id, experiment_name, run_name, task_id, model_name,
                    model_version, status, start_time_utc, end_time_utc, tags_json, canonical_key, manifest_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_rec.run_id,
                    run_rec.experiment_id,
                    run_rec.experiment_name,
                    run_rec.run_name,
                    run_rec.task_id,
                    run_rec.model_name,
                    run_rec.model_version,
                    run_rec.status,
                    run_rec.start_time_utc,
                    run_rec.end_time_utc,
                    json.dumps(run_rec.tags),
                    canonical_key,
                    _to_relative_str(m_path),
                ),
            )
            return run_rec

    def log_params(self, run_id: str, params: Mapping[str, Any]) -> None:
        """Log hyperparameters, preprocessing config, random seed, or feature configuration."""
        with self._lock:
            manifest = self._read_manifest_or_raise(run_id)
            merged = dict(manifest.parameters)
            for k, v in params.items():
                if not isinstance(k, str) or not k.strip():
                    raise RegistryValidationError("Parameter keys must be non-empty strings.")
                merged[k] = v
            updated = RunManifest(
                schema_version=manifest.schema_version,
                run=manifest.run,
                parameters=merged,
                metrics=manifest.metrics,
                datasets=manifest.datasets,
                evaluation_metadata=manifest.evaluation_metadata,
                artifacts=manifest.artifacts,
                environment_info=manifest.environment_info,
                reproducibility_status=manifest.reproducibility_status,
                missing_metadata=manifest.missing_metadata,
                notes=manifest.notes,
            )
            self._write_manifest(updated)
            with self._connect() as conn:
                for k, v in params.items():
                    conn.execute(
                        "INSERT OR REPLACE INTO params (run_id, param_key, param_value_json) VALUES (?, ?, ?)",
                        (run_id, k, json.dumps(v, default=str)),
                    )

    def log_metrics(self, run_id: str, metrics: Mapping[str, float]) -> None:
        """Log finite numeric evaluation or performance metrics."""
        clean_metrics: Dict[str, float] = {}
        for k, v in metrics.items():
            if not isinstance(k, str) or not k.strip():
                raise RegistryValidationError("Metric keys must be non-empty strings.")
            if isinstance(v, bool):
                raise RegistryValidationError(f"Metric '{k}' cannot be bool.")
            fv = float(v)
            if not math.isfinite(fv):
                raise RegistryValidationError(f"Metric '{k}' must be finite, got {v!r}.")
            clean_metrics[k] = round(fv, 6)

        with self._lock:
            manifest = self._read_manifest_or_raise(run_id)
            merged = dict(manifest.metrics)
            merged.update(clean_metrics)
            updated = RunManifest(
                schema_version=manifest.schema_version,
                run=manifest.run,
                parameters=manifest.parameters,
                metrics=merged,
                datasets=manifest.datasets,
                evaluation_metadata=manifest.evaluation_metadata,
                artifacts=manifest.artifacts,
                environment_info=manifest.environment_info,
                reproducibility_status=manifest.reproducibility_status,
                missing_metadata=manifest.missing_metadata,
                notes=manifest.notes,
            )
            self._write_manifest(updated)
            with self._connect() as conn:
                for k, v in clean_metrics.items():
                    conn.execute(
                        "INSERT OR REPLACE INTO metrics (run_id, metric_key, metric_value) VALUES (?, ?, ?)",
                        (run_id, k, v),
                    )

    def log_dataset(self, run_id: str, dataset: DatasetMetadataRecord) -> None:
        """Attach dataset metadata and explicit missing-field provenance to a run."""
        with self._lock:
            manifest = self._read_manifest_or_raise(run_id)
            updated = RunManifest(
                schema_version=manifest.schema_version,
                run=manifest.run,
                parameters=manifest.parameters,
                metrics=manifest.metrics,
                datasets=tuple([*manifest.datasets, dataset]),
                evaluation_metadata=manifest.evaluation_metadata,
                artifacts=manifest.artifacts,
                environment_info=manifest.environment_info,
                reproducibility_status=manifest.reproducibility_status,
                missing_metadata=manifest.missing_metadata,
                notes=manifest.notes,
            )
            self._write_manifest(updated)

    def log_evaluation_metadata(self, run_id: str, eval_meta: Mapping[str, Any]) -> None:
        """Attach evaluation dataset, evaluation period, and comparison details."""
        with self._lock:
            manifest = self._read_manifest_or_raise(run_id)
            merged = dict(manifest.evaluation_metadata)
            merged.update(dict(eval_meta))
            updated = RunManifest(
                schema_version=manifest.schema_version,
                run=manifest.run,
                parameters=manifest.parameters,
                metrics=manifest.metrics,
                datasets=manifest.datasets,
                evaluation_metadata=merged,
                artifacts=manifest.artifacts,
                environment_info=manifest.environment_info,
                reproducibility_status=manifest.reproducibility_status,
                missing_metadata=manifest.missing_metadata,
                notes=manifest.notes,
            )
            self._write_manifest(updated)

    def log_artifact(
        self,
        run_id: str,
        path: Path,
        artifact_type: str,
        artifact_name: Optional[str] = None,
        compute_hash: bool = True,
        note: Optional[str] = None,
    ) -> ArtifactRecord:
        """Record an artifact path and optional SHA-256 digest cleanly."""
        p = Path(path)
        exists = p.exists()
        size_b = p.stat().st_size if exists and p.is_file() else None
        digest = compute_file_sha256(p) if (compute_hash and exists and p.is_file()) else None
        rec = ArtifactRecord(
            artifact_name=artifact_name or p.name,
            artifact_type=artifact_type,
            artifact_path=_to_relative_str(p),
            exists_on_disk=exists,
            size_bytes=size_b,
            sha256_checksum=digest,
            note=note,
        )
        with self._lock:
            manifest = self._read_manifest_or_raise(run_id)
            updated = RunManifest(
                schema_version=manifest.schema_version,
                run=manifest.run,
                parameters=manifest.parameters,
                metrics=manifest.metrics,
                datasets=manifest.datasets,
                evaluation_metadata=manifest.evaluation_metadata,
                artifacts=tuple([*manifest.artifacts, rec]),
                environment_info=manifest.environment_info,
                reproducibility_status=manifest.reproducibility_status,
                missing_metadata=manifest.missing_metadata,
                notes=manifest.notes,
            )
            self._write_manifest(updated)
        return rec

    def update_reproducibility(
        self,
        run_id: str,
        *,
        reproducibility_status: Optional[str] = None,
        missing_metadata: Optional[Sequence[str]] = None,
        notes: Optional[Sequence[str]] = None,
    ) -> None:
        with self._lock:
            manifest = self._read_manifest_or_raise(run_id)
            updated = RunManifest(
                schema_version=manifest.schema_version,
                run=manifest.run,
                parameters=manifest.parameters,
                metrics=manifest.metrics,
                datasets=manifest.datasets,
                evaluation_metadata=manifest.evaluation_metadata,
                artifacts=manifest.artifacts,
                environment_info=manifest.environment_info,
                reproducibility_status=reproducibility_status or manifest.reproducibility_status,
                missing_metadata=tuple(missing_metadata) if missing_metadata is not None else manifest.missing_metadata,
                notes=tuple(notes) if notes is not None else manifest.notes,
            )
            self._write_manifest(updated)

    def end_run(self, run_id: str, status: str = "FINISHED", end_time_utc: Optional[str] = None) -> RunRecord:
        if status not in VALID_RUN_STATUSES or status == "RUNNING":
            raise RegistryValidationError(f"Terminal run status cannot be '{status}'.")
        ts = end_time_utc or _utc_now()
        with self._lock:
            manifest = self._read_manifest_or_raise(run_id)
            new_run = RunRecord(
                run_id=manifest.run.run_id,
                experiment_id=manifest.run.experiment_id,
                experiment_name=manifest.run.experiment_name,
                run_name=manifest.run.run_name,
                task_id=manifest.run.task_id,
                model_name=manifest.run.model_name,
                model_version=manifest.run.model_version,
                status=status,
                start_time_utc=manifest.run.start_time_utc,
                end_time_utc=ts,
                tags=manifest.run.tags,
            )
            updated = RunManifest(
                schema_version=manifest.schema_version,
                run=new_run,
                parameters=manifest.parameters,
                metrics=manifest.metrics,
                datasets=manifest.datasets,
                evaluation_metadata=manifest.evaluation_metadata,
                artifacts=manifest.artifacts,
                environment_info=manifest.environment_info,
                reproducibility_status=manifest.reproducibility_status,
                missing_metadata=manifest.missing_metadata,
                notes=manifest.notes,
            )
            self._write_manifest(updated)
            with self._connect() as conn:
                conn.execute(
                    "UPDATE runs SET status = ?, end_time_utc = ? WHERE run_id = ?",
                    (status, ts, run_id),
                )
            return new_run

    @contextmanager
    def track_run(
        self,
        experiment_name: str,
        *,
        run_name: str,
        task_id: str,
        model_name: str,
        model_version: Optional[str] = None,
        tags: Optional[Mapping[str, str]] = None,
        task_domain: Optional[str] = None,
        canonical_key: Optional[str] = None,
    ) -> Iterator[RunRecord]:
        """Context manager automatically closing a run as FINISHED or FAILED."""
        run = self.start_run(
            experiment_name,
            run_name=run_name,
            task_id=task_id,
            model_name=model_name,
            model_version=model_version,
            tags=tags,
            task_domain=task_domain,
            canonical_key=canonical_key,
        )
        try:
            yield run
        except Exception as exc:
            self.update_reproducibility(run.run_id, notes=[f"Run failed: {exc}"])
            self.end_run(run.run_id, status="FAILED")
            raise
        else:
            cur = self.get_run(run.run_id)
            if cur.run.status == "RUNNING":
                self.end_run(run.run_id, status="FINISHED")

    # ------------------------------------------------------------------
    # Query & Retrieval
    # ------------------------------------------------------------------
    def get_run(self, run_id: str) -> RunManifest:
        with self._lock:
            return self._read_manifest_or_raise(run_id)

    def list_runs(
        self,
        *,
        experiment_name: Optional[str] = None,
        task_id: Optional[str] = None,
        model_name: Optional[str] = None,
        status: Optional[str] = None,
    ) -> List[RunManifest]:
        clauses: List[str] = []
        args: List[Any] = []
        if experiment_name is not None:
            clauses.append("experiment_name = ?")
            args.append(experiment_name)
        if task_id is not None:
            clauses.append("task_id = ?")
            args.append(task_id)
        if model_name is not None:
            clauses.append("model_name = ?")
            args.append(model_name)
        if status is not None:
            clauses.append("status = ?")
            args.append(status)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT run_id FROM runs {where_sql} ORDER BY start_time_utc ASC, run_name ASC",
                tuple(args),
            ).fetchall()
        return [self._read_manifest_or_raise(str(r["run_id"])) for r in rows]
