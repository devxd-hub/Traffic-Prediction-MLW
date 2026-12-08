"""Unified model artifact registry, path resolver, and integrity validator (A38).

Integrates directly with A37 ExperimentTracker SQLite storage (`roadguard_experiments.db`)
while preserving original physical paths under `models/`, `datasets/`, and `reports/`
so existing A23/A28/A32 inference loaders continue working with zero duplication.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from backend.app.ml.accident_risk.baseline_models import DEFAULT_RISK_MODELS_DIR
from backend.app.ml.accident_risk.config import DEFAULT_ACCIDENT_REPORTS_DIR, DEFAULT_ACCIDENT_RISK_DIR
from backend.app.ml.anomaly.features import ANOMALY_FEATURE_NAMES
from backend.app.ml.anomaly.models import DEFAULT_ANOMALY_MODELS_DIR
from backend.app.ml.traffic.lstm_model import DEFAULT_LSTM_MODELS_DIR, LSTM_FEATURE_NAMES
from backend.app.ml.traffic.xgboost_model import DEFAULT_XGBOOST_MODELS_DIR, XGBOOST_FEATURE_NAMES

from .schemas import (
    DEFAULT_EXPERIMENTS_DIR,
    PROJECT_ROOT,
    RegistryError,
    RegistryNotFoundError,
    RegistryValidationError,
)
from .tracker import ExperimentTracker, compute_file_sha256

ARTIFACT_SCHEMA_VERSION = "A38.1.0"


class ArtifactMissingError(RegistryNotFoundError):
    """Raised when a requested model artifact bundle or required file is missing."""


class ArtifactIntegrityError(RegistryError):
    """Raised when artifact file sizes, SHA-256 checksums, or metadata checks fail."""


class ArtifactCompatibilityError(RegistryValidationError):
    """Raised when model-to-preprocessing schemas, versions, or configs are incompatible."""


@dataclass(frozen=True)
class ArtifactFileEntry:
    """Single required or supporting artifact file tracked within a versioned bundle."""

    role: str
    artifact_type: str
    path: str
    required: bool
    exists_on_disk: bool
    size_bytes: Optional[int]
    sha256_checksum: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ArtifactBundleRecord:
    """Versioned logical model artifact bundle linked to A37 tracking run_id."""

    schema_version: str
    bundle_id: str
    model_family: str
    model_name: str
    scope: str
    model_version: str
    run_id: Optional[str]
    primary_model_role: str
    status: str
    calibration_status: Optional[str]
    registered_at_utc: str
    files: Tuple[ArtifactFileEntry, ...]
    metadata_summary: Dict[str, Any] = field(default_factory=dict)

    def get_path(self, role: str, *, resolve_abs: bool = True) -> Path:
        for entry in self.files:
            if entry.role == role:
                p = Path(entry.path)
                return (PROJECT_ROOT / p) if (resolve_abs and not p.is_absolute()) else p
        raise ArtifactMissingError(
            f"Role '{role}' not registered in bundle '{self.bundle_id}'."
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "bundle_id": self.bundle_id,
            "model_family": self.model_family,
            "model_name": self.model_name,
            "scope": self.scope,
            "model_version": self.model_version,
            "run_id": self.run_id,
            "primary_model_role": self.primary_model_role,
            "status": self.status,
            "calibration_status": self.calibration_status,
            "registered_at_utc": self.registered_at_utc,
            "files": [f.to_dict() for f in self.files],
            "metadata_summary": self.metadata_summary,
        }


@dataclass(frozen=True)
class ArtifactValidationReport:
    """Result of deep existence, size, SHA-256, and compatibility validation."""

    bundle_id: str
    valid: bool
    missing_required_roles: Tuple[str, ...] = field(default_factory=tuple)
    checksum_mismatches: Tuple[str, ...] = field(default_factory=tuple)
    size_mismatches: Tuple[str, ...] = field(default_factory=tuple)
    compatibility_errors: Tuple[str, ...] = field(default_factory=tuple)
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    checked_at_utc: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for k in (
            "missing_required_roles",
            "checksum_mismatches",
            "size_mismatches",
            "compatibility_errors",
            "warnings",
        ):
            d[k] = list(d[k])
        return d


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", s.strip()).strip("_")


def _rel_path(path: Path) -> str:
    p = Path(path)
    try:
        return str(p.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    except Exception:
        return str(p)


def _abs_path(path_str: str) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _inspect_file(role: str, artifact_type: str, path: Path, required: bool = True) -> ArtifactFileEntry:
    p = Path(path)
    exists = p.exists() and p.is_file()
    size_b = p.stat().st_size if exists else None
    digest = compute_file_sha256(p) if exists else None
    return ArtifactFileEntry(
        role=role,
        artifact_type=artifact_type,
        path=_rel_path(p),
        required=required,
        exists_on_disk=exists,
        size_bytes=size_b,
        sha256_checksum=digest,
    )


def _read_json_file(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _check_bundle_compatibility(bundle: ArtifactBundleRecord) -> Tuple[List[str], List[str]]:
    """Verify domain-specific metadata, version, and model-to-preprocessing schema parity."""
    errors: List[str] = []
    warnings: List[str] = []
    by_role = {f.role: f for f in bundle.files}

    def _load_role_json(role: str) -> Optional[Any]:
        entry = by_role.get(role)
        if entry is None:
            return None
        p = _abs_path(entry.path)
        if not p.exists():
            return None
        try:
            return _read_json_file(p)
        except Exception as exc:
            errors.append(f"Corrupt JSON for role '{role}': {exc}")
            return None

    if bundle.model_family == "traffic_forecasting" and bundle.model_name == "xgboost":
        feats = _load_role_json("feature_schema")
        prep = _load_role_json("preprocessing")
        cfg = _load_role_json("config")
        if feats is not None and tuple(feats) != XGBOOST_FEATURE_NAMES:
            errors.append("feature_schema mismatch against XGBOOST_FEATURE_NAMES (17 features).")
        if prep is not None:
            sp = prep.get("scaler_params", {})
            for req_key in ("traffic_speed", "speed_rolling_mean", "speed_rolling_std", "speed_change"):
                if req_key not in sp:
                    errors.append(f"preprocessing_metadata missing scaler_params['{req_key}'].")
        if cfg is not None and "random_state" not in cfg:
            errors.append("model_config missing random_state.")

    elif bundle.model_family == "traffic_forecasting" and bundle.model_name == "lstm":
        feats = _load_role_json("feature_schema")
        prep = _load_role_json("preprocessing")
        if feats is not None and tuple(feats) != LSTM_FEATURE_NAMES:
            errors.append("LSTM feature_order mismatch against LSTM_FEATURE_NAMES (11 features).")
        if prep is not None:
            if prep.get("dataset_id") != bundle.scope:
                errors.append(
                    f"LSTM scaling_parameters dataset_id='{prep.get('dataset_id')}' != '{bundle.scope}'."
                )
            if "traffic_speed" not in prep.get("scaler_params", {}):
                errors.append("LSTM scaling_parameters.json missing scaler_params['traffic_speed'].")

    elif bundle.model_family == "accident_risk":
        meta = _load_role_json("model_metadata")
        schema = _load_role_json("feature_schema")
        prep = _load_role_json("preprocessing")
        medians = _load_role_json("imputation_medians")
        eval_rep = _load_role_json("evaluation_metrics")
        if meta is not None:
            if meta.get("model_version") != bundle.model_version:
                errors.append(
                    f"Version mismatch: model_metadata='{meta.get('model_version')}' vs bundle='{bundle.model_version}'."
                )
            if schema is not None:
                expected_cols = schema.get("model_ready_feature_columns", [])
                if meta.get("feature_schema") != expected_cols or len(expected_cols) == 0:
                    errors.append("model_metadata feature_schema differs from feature_schema.json.")
        if prep is not None and "scalers" not in prep:
            errors.append("preprocessing_metadata.json missing fitted 'scalers'.")
        if medians is not None and not isinstance(medians, dict):
            errors.append("imputation_medians_train_only.json must be a mapping.")
        if eval_rep is not None:
            c_info = eval_rep.get("models", {}).get(bundle.model_name, {}).get("calibration_analysis", {})
            if c_info and c_info.get("calibration_applied") is not True:
                warnings.append("Calibration not applied (NOT_CALIBRATED relative risk score).")

    elif bundle.model_family == "anomaly_detection":
        feats = _load_role_json("feature_schema")
        th_cfg = _load_role_json("threshold_config")
        prep_entry = by_role.get("preprocessing")
        if feats is not None and tuple(feats) != ANOMALY_FEATURE_NAMES:
            errors.append("Anomaly feature_schema mismatch against ANOMALY_FEATURE_NAMES (10 features).")
        if th_cfg is not None:
            th_v = th_cfg.get("threshold_value")
            if th_v is None or float(th_v) <= 0.0:
                errors.append("threshold_config threshold_value must be positive.")
        if prep_entry is not None and _abs_path(prep_entry.path).exists():
            try:
                with np.load(_abs_path(prep_entry.path), allow_pickle=False) as d:
                    if str(d["dataset_id"][0]) != bundle.scope:
                        errors.append(
                            f"baseline_stats.npz dataset_id='{d['dataset_id'][0]}' != bundle.scope='{bundle.scope}'."
                        )
            except Exception as exc:
                errors.append(f"Corrupt baseline_stats.npz: {exc}")

    return errors, warnings


class ArtifactManager:
    """Unified versioned model artifact manager backed by ExperimentTracker's SQLite DB."""

    def __init__(
        self,
        tracking_dir: Path = DEFAULT_EXPERIMENTS_DIR,
        tracker: Optional[ExperimentTracker] = None,
    ) -> None:
        self.tracker = tracker or ExperimentTracker(tracking_dir=tracking_dir)
        self.tracking_dir = self.tracker.tracking_dir
        self.artifacts_dir = self.tracking_dir / "artifacts"
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        self._init_table()

    def _init_table(self) -> None:
        with self.tracker._lock, self.tracker._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS model_artifacts (
                    bundle_id TEXT PRIMARY KEY,
                    model_family TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    scope TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    run_id TEXT,
                    status TEXT NOT NULL,
                    registered_at_utc TEXT NOT NULL,
                    manifest_path TEXT NOT NULL,
                    UNIQUE (model_family, model_name, scope, model_version)
                );
                """
            )

    def _bundle_manifest_path(self, model_family: str, model_name: str, scope: str, model_version: str) -> Path:
        return (
            self.artifacts_dir
            / _slug(model_family)
            / _slug(model_name)
            / _slug(scope)
            / _slug(model_version)
            / "artifact_bundle.json"
        )

    def register_bundle(
        self,
        *,
        model_family: str,
        model_name: str,
        scope: str,
        model_version: str,
        file_specs: Sequence[Tuple[str, str, Path, bool]],
        primary_model_role: str,
        run_id: Optional[str] = None,
        calibration_status: Optional[str] = None,
        metadata_summary: Optional[Mapping[str, Any]] = None,
    ) -> ArtifactBundleRecord:
        """Validate files + internal compatibility and register a versioned artifact bundle."""
        for req_s in (model_family, model_name, scope, model_version, primary_model_role):
            if not isinstance(req_s, str) or not req_s.strip():
                raise RegistryValidationError("Bundle identity fields must be non-empty strings.")
        if not file_specs:
            raise RegistryValidationError("file_specs cannot be empty.")

        entries = tuple(
            _inspect_file(role=r, artifact_type=a_type, path=p, required=req)
            for r, a_type, p, req in file_specs
        )
        bundle_id = f"{model_family}/{model_name}/{scope}/{model_version}"
        rec = ArtifactBundleRecord(
            schema_version=ARTIFACT_SCHEMA_VERSION,
            bundle_id=bundle_id,
            model_family=model_family.strip(),
            model_name=model_name.strip(),
            scope=scope.strip(),
            model_version=model_version.strip(),
            run_id=run_id,
            primary_model_role=primary_model_role,
            status="REGISTERED",
            calibration_status=calibration_status,
            registered_at_utc=_utc_now(),
            files=entries,
            metadata_summary=dict(metadata_summary or {}),
        )

        # Refuse registering broken or incomplete bundles
        val_report = self.validate_bundle_record(rec, check_checksums=True, check_compatibility=True)
        if not val_report.valid:
            raise ArtifactIntegrityError(
                f"Cannot register invalid artifact bundle '{bundle_id}': {val_report.to_dict()}"
            )

        m_path = self._bundle_manifest_path(model_family, model_name, scope, model_version)
        m_path.parent.mkdir(parents=True, exist_ok=True)
        m_path.write_text(json.dumps(rec.to_dict(), indent=2), encoding="utf-8")

        with self.tracker._lock, self.tracker._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO model_artifacts (
                    bundle_id, model_family, model_name, scope, model_version,
                    run_id, status, registered_at_utc, manifest_path
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.bundle_id,
                    rec.model_family,
                    rec.model_name,
                    rec.scope,
                    rec.model_version,
                    rec.run_id,
                    rec.status,
                    rec.registered_at_utc,
                    _rel_path(m_path),
                ),
            )
        return rec

    def _read_bundle_manifest(self, manifest_path: str) -> ArtifactBundleRecord:
        p = _abs_path(manifest_path)
        if not p.exists():
            raise ArtifactMissingError(f"Artifact bundle manifest missing at '{p}'.")
        raw = _read_json_file(p)
        return ArtifactBundleRecord(
            schema_version=raw.get("schema_version", ARTIFACT_SCHEMA_VERSION),
            bundle_id=raw["bundle_id"],
            model_family=raw["model_family"],
            model_name=raw["model_name"],
            scope=raw["scope"],
            model_version=raw["model_version"],
            run_id=raw.get("run_id"),
            primary_model_role=raw["primary_model_role"],
            status=raw.get("status", "REGISTERED"),
            calibration_status=raw.get("calibration_status"),
            registered_at_utc=raw["registered_at_utc"],
            files=tuple(ArtifactFileEntry(**f) for f in raw["files"]),
            metadata_summary=raw.get("metadata_summary", {}),
        )

    def resolve_bundle(
        self,
        model_family: str,
        model_name: str,
        scope: str = "default",
        model_version: Optional[str] = None,
    ) -> ArtifactBundleRecord:
        """Resolve exact or latest registered version; never substitutes a different model."""
        with self.tracker._lock, self.tracker._connect() as conn:
            if model_version is not None:
                row = conn.execute(
                    """
                    SELECT manifest_path FROM model_artifacts
                    WHERE model_family = ? AND model_name = ? AND scope = ? AND model_version = ?
                    """,
                    (model_family, model_name, scope, model_version),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT manifest_path FROM model_artifacts
                    WHERE model_family = ? AND model_name = ? AND scope = ?
                    ORDER BY registered_at_utc DESC LIMIT 1
                    """,
                    (model_family, model_name, scope),
                ).fetchone()
        if row is None:
            raise ArtifactMissingError(
                f"No registered artifact bundle found for ({model_family}, {model_name}, {scope}, version={model_version})."
            )
        return self._read_bundle_manifest(str(row["manifest_path"]))

    def list_bundles(
        self,
        *,
        model_family: Optional[str] = None,
        model_name: Optional[str] = None,
        scope: Optional[str] = None,
    ) -> List[ArtifactBundleRecord]:
        clauses: List[str] = []
        args: List[Any] = []
        if model_family is not None:
            clauses.append("model_family = ?")
            args.append(model_family)
        if model_name is not None:
            clauses.append("model_name = ?")
            args.append(model_name)
        if scope is not None:
            clauses.append("scope = ?")
            args.append(scope)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.tracker._lock, self.tracker._connect() as conn:
            rows = conn.execute(
                f"SELECT manifest_path FROM model_artifacts {where_sql} ORDER BY bundle_id ASC",
                tuple(args),
            ).fetchall()
        return [self._read_bundle_manifest(str(r["manifest_path"])) for r in rows]

    def list_versions(self, model_family: str, model_name: str, scope: str = "default") -> List[str]:
        return [
            b.model_version
            for b in self.list_bundles(model_family=model_family, model_name=model_name, scope=scope)
        ]

    def get_model_metadata(
        self,
        model_family: str,
        model_name: str,
        scope: str = "default",
        model_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        bundle = self.resolve_bundle(model_family, model_name, scope, model_version=model_version)
        return bundle.to_dict()

    @staticmethod
    def validate_bundle_record(
        bundle: ArtifactBundleRecord,
        *,
        check_checksums: bool = True,
        check_compatibility: bool = True,
    ) -> ArtifactValidationReport:
        """Validate existence, byte size, SHA-256 digest, and schema parity against live files."""
        missing_req: List[str] = []
        size_bad: List[str] = []
        hash_bad: List[str] = []

        for entry in bundle.files:
            p = _abs_path(entry.path)
            exists = p.exists() and p.is_file()
            if not exists:
                if entry.required:
                    missing_req.append(entry.role)
                continue
            cur_size = p.stat().st_size
            if cur_size <= 0 or (entry.size_bytes is not None and cur_size != entry.size_bytes):
                size_bad.append(f"{entry.role}: expected {entry.size_bytes}B, found {cur_size}B")
            if check_checksums and entry.sha256_checksum is not None:
                cur_hash = compute_file_sha256(p)
                if cur_hash != entry.sha256_checksum:
                    hash_bad.append(f"{entry.role}: sha256 mismatch")

        comp_errs: List[str] = []
        warnings: List[str] = []
        if check_compatibility and not missing_req:
            comp_errs, warnings = _check_bundle_compatibility(bundle)

        valid = not (missing_req or size_bad or hash_bad or comp_errs)
        return ArtifactValidationReport(
            bundle_id=bundle.bundle_id,
            valid=valid,
            missing_required_roles=tuple(missing_req),
            checksum_mismatches=tuple(hash_bad),
            size_mismatches=tuple(size_bad),
            compatibility_errors=tuple(comp_errs),
            warnings=tuple(warnings),
            checked_at_utc=_utc_now(),
        )

    def validate_bundle(
        self,
        model_family: str,
        model_name: str,
        scope: str = "default",
        model_version: Optional[str] = None,
        *,
        check_checksums: bool = True,
        check_compatibility: bool = True,
    ) -> ArtifactValidationReport:
        bundle = self.resolve_bundle(model_family, model_name, scope, model_version=model_version)
        return self.validate_bundle_record(
            bundle, check_checksums=check_checksums, check_compatibility=check_compatibility
        )


def register_existing_roadguard_artifacts(
    tracking_dir: Path = DEFAULT_EXPERIMENTS_DIR,
) -> Dict[str, Any]:
    """Inventory and register all genuinely trained ROADGUARD model artifact bundles."""
    mgr = ArtifactManager(tracking_dir=tracking_dir)
    tracker = mgr.tracker
    registered_ids: List[str] = []
    validation_summary: Dict[str, bool] = {}

    def _find_run_id(canonical_prefix: str) -> Optional[str]:
        with tracker._connect() as conn:
            row = conn.execute(
                "SELECT run_id FROM runs WHERE canonical_key = ? LIMIT 1", (canonical_prefix,)
            ).fetchone()
        return str(row["run_id"]) if row is not None else None

    # 1. Traffic Forecasting: XGBoost (A19/A22 primary) & LSTM (A20 comparator)
    for ds_id in ("metr_la", "pems_bay"):
        xgb_dir = DEFAULT_XGBOOST_MODELS_DIR / ds_id
        tr_meta = _read_json_file(xgb_dir / "training_metadata.json")
        xgb_ver = f"xgboost-{tr_meta.get('xgboost_version', '3.4.1')}-{ds_id}"
        rec_x = mgr.register_bundle(
            model_family="traffic_forecasting",
            model_name="xgboost",
            scope=ds_id,
            model_version=xgb_ver,
            run_id=_find_run_id(f"a19:{ds_id}:15min"),
            primary_model_role="model_15m",
            metadata_summary={"horizons_minutes": [15, 30, 60], "selected_primary_a22": True},
            file_specs=[
                ("model_15m", "model", xgb_dir / "xgb_horizon_15min.ubj", True),
                ("model_30m", "model", xgb_dir / "xgb_horizon_30min.ubj", True),
                ("model_60m", "model", xgb_dir / "xgb_horizon_60min.ubj", True),
                ("preprocessing", "preprocessing", xgb_dir / "preprocessing_metadata.json", True),
                ("feature_schema", "config", xgb_dir / "feature_list.json", True),
                ("config", "config", xgb_dir / "model_config.json", True),
                ("training_metadata", "metadata", xgb_dir / "training_metadata.json", True),
                ("evaluation_metrics", "report", xgb_dir / "evaluation_metrics.json", True),
            ],
        )
        registered_ids.append(rec_x.bundle_id)
        validation_summary[rec_x.bundle_id] = mgr.validate_bundle_record(rec_x).valid

        lstm_dir = DEFAULT_LSTM_MODELS_DIR / ds_id
        rec_l = mgr.register_bundle(
            model_family="traffic_forecasting",
            model_name="lstm",
            scope=ds_id,
            model_version=f"keras-lstm-{ds_id}-a20",
            run_id=_find_run_id(f"a20:{ds_id}:lstm"),
            primary_model_role="model",
            metadata_summary={"horizons_minutes": [15, 30, 60], "selected_primary_a22": False},
            file_specs=[
                ("model", "model", lstm_dir / "lstm_multihorizon.keras", True),
                ("preprocessing", "preprocessing", lstm_dir / "scaling_parameters.json", True),
                ("feature_schema", "config", lstm_dir / "feature_order.json", True),
                ("config", "config", lstm_dir / "model_config.json", True),
                ("training_metadata", "metadata", lstm_dir / "training_metadata.json", True),
                ("evaluation_metrics", "report", lstm_dir / "evaluation_metrics.json", True),
            ],
        )
        registered_ids.append(rec_l.bundle_id)
        validation_summary[rec_l.bundle_id] = mgr.validate_bundle_record(rec_l).valid

    # 2. Accident Risk: LogReg (A27 selected), Random Forest, Constrained XGBoost
    eval_rep_path = DEFAULT_ACCIDENT_REPORTS_DIR / "evaluation" / "evaluation_report.json"
    for m_id, art_name in (
        ("logistic_regression", "model.joblib"),
        ("random_forest", "model.joblib"),
        ("xgboost", "model.ubj"),
    ):
        m_dir = DEFAULT_RISK_MODELS_DIR / m_id
        meta = _read_json_file(m_dir / "model_metadata.json")
        rec_r = mgr.register_bundle(
            model_family="accident_risk",
            model_name=m_id,
            scope="default",
            model_version=str(meta["model_version"]),
            run_id=_find_run_id(f"a26:{m_id}"),
            primary_model_role="model",
            calibration_status="NOT_CALIBRATED_INSUFFICIENT_VAL_DATA",
            metadata_summary={"selected_primary_a27": (m_id == "logistic_regression"), "feature_count": meta.get("feature_count")},
            file_specs=[
                ("model", "model", m_dir / art_name, True),
                ("model_metadata", "metadata", m_dir / "model_metadata.json", True),
                ("preprocessing", "preprocessing", DEFAULT_ACCIDENT_RISK_DIR / "preprocessing_metadata.json", True),
                ("imputation_medians", "preprocessing", DEFAULT_ACCIDENT_RISK_DIR / "imputation_medians_train_only.json", True),
                ("feature_schema", "config", DEFAULT_ACCIDENT_RISK_DIR / "schemas" / "feature_schema.json", True),
                ("evaluation_metrics", "report", eval_rep_path, False),
            ],
        )
        registered_ids.append(rec_r.bundle_id)
        validation_summary[rec_r.bundle_id] = mgr.validate_bundle_record(rec_r).valid

    # 3. Anomaly Detection: IsolationForest (A31 selected), Autoencoder, LOF
    for ds_id in ("metr_la", "pems_bay"):
        ds_dir = DEFAULT_ANOMALY_MODELS_DIR / ds_id
        for m_id, art_name in (
            ("isolation_forest", "model.joblib"),
            ("autoencoder", "model.keras"),
            ("local_outlier_factor", "model.joblib"),
        ):
            m_dir = ds_dir / m_id
            rec_a = mgr.register_bundle(
                model_family="anomaly_detection",
                model_name=m_id,
                scope=ds_id,
                model_version=f"A30.1.0-{m_id}",
                run_id=_find_run_id(f"a30:{ds_id}:{m_id}"),
                primary_model_role="model",
                metadata_summary={"selected_primary_a31": (m_id == "isolation_forest"), "ground_truth_labels": False},
                file_specs=[
                    ("model", "model", m_dir / art_name, True),
                    ("preprocessing", "preprocessing", ds_dir / "baseline_stats.npz", True),
                    ("feature_schema", "config", ds_dir / "feature_schema.json", True),
                    ("config", "config", m_dir / "model_config.json", True),
                    ("threshold_config", "config", m_dir / "threshold_config.json", True),
                ],
            )
            registered_ids.append(rec_a.bundle_id)
            validation_summary[rec_a.bundle_id] = mgr.validate_bundle_record(rec_a).valid

    return {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "registered_count": len(registered_ids),
        "all_valid": all(validation_summary.values()),
        "registered_bundles": registered_ids,
        "validation_summary": validation_summary,
        "unregistered_blocked_models": {
            "traffic_forecasting/graph_wavenet": "BLOCKED in A21 (0/532 geocoded sensors; zero trained weights)"
        },
    }
