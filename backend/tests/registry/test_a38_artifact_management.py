"""Tests for ROADGUARD A38 Model Artifact Management.

Clearly separates:
1. Mocked / temporary-directory unit tests (registration, path resolution,
   version listing, missing files, invalid metadata/version mismatch, SHA-256 tampering).
2. Real saved-artifact tests registered into isolated `tmp_path` tracking storage
   and loaded cleanly through A23/A28/A32 inference engines without retraining.
"""

from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.ml.accident_risk.inference import AccidentRiskEngine  # noqa: E402
from backend.app.ml.anomaly.events import AnomalyEventService  # noqa: E402
from backend.app.ml.registry import (  # noqa: E402
    ArtifactIntegrityError,
    ArtifactManager,
    ArtifactMissingError,
    register_existing_roadguard_artifacts,
)
from backend.app.ml.traffic.inference import TrafficForecastEngine  # noqa: E402


# ==============================================================================
# PART 1: MOCKED / TEMPORARY-DIRECTORY UNIT TESTS
# ==============================================================================


def test_register_resolve_version_lookup_and_directory_convention(tmp_path: Path) -> None:
    """Register versioned dummy bundles and verify path convention, resolution, and lookup."""
    mgr = ArtifactManager(tracking_dir=tmp_path / "exp")
    m1 = tmp_path / "m_v1.bin"
    m2 = tmp_path / "m_v2.bin"
    cfg = tmp_path / "cfg.json"
    m1.write_bytes(b"weights-v1")
    m2.write_bytes(b"weights-v2-newer")
    cfg.write_text('{"n_estimators": 100}', encoding="utf-8")

    b1 = mgr.register_bundle(
        model_family="custom_family",
        model_name="demo_model",
        scope="metr_la",
        model_version="v1.0.0",
        primary_model_role="model",
        file_specs=[("model", "model", m1, True), ("config", "config", cfg, True)],
    )
    b2 = mgr.register_bundle(
        model_family="custom_family",
        model_name="demo_model",
        scope="metr_la",
        model_version="v2.0.0",
        primary_model_role="model",
        file_specs=[("model", "model", m2, True), ("config", "config", cfg, True)],
    )

    assert b1.bundle_id == "custom_family/demo_model/metr_la/v1.0.0"
    assert (tmp_path / "exp" / "artifacts" / "custom_family" / "demo_model" / "metr_la" / "v2.0.0" / "artifact_bundle.json").exists()
    assert mgr.list_versions("custom_family", "demo_model", "metr_la") == ["v1.0.0", "v2.0.0"]

    latest = mgr.resolve_bundle("custom_family", "demo_model", "metr_la")
    assert latest.model_version == "v2.0.0"
    exact = mgr.resolve_bundle("custom_family", "demo_model", "metr_la", model_version="v1.0.0")
    assert exact.model_version == "v1.0.0"
    assert mgr.get_model_metadata("custom_family", "demo_model", "metr_la", "v1.0.0")["bundle_id"] == b1.bundle_id

    # Never silently substitutes a different model when missing
    with pytest.raises(ArtifactMissingError):
        mgr.resolve_bundle("custom_family", "nonexistent_model", "metr_la")


def test_missing_preprocessing_invalid_metadata_and_checksum_tampering(tmp_path: Path) -> None:
    """Integrity checks must reject missing files, schema mismatches, and corrupted checksums."""
    mgr = ArtifactManager(tracking_dir=tmp_path / "exp")
    model_f = tmp_path / "model.joblib"
    meta_f = tmp_path / "model_metadata.json"
    prep_f = tmp_path / "preprocessing_metadata.json"
    med_f = tmp_path / "imputation_medians_train_only.json"
    sch_f = tmp_path / "feature_schema.json"

    model_f.write_bytes(b"fake-joblib")
    prep_f.write_text('{"scalers": {}}', encoding="utf-8")
    med_f.write_text('{"Driver_Age": 30}', encoding="utf-8")
    sch_f.write_text('{"model_ready_feature_columns": ["Traffic_Density"]}', encoding="utf-8")

    # 1. Version mismatch between model_metadata.json and registered bundle version -> refused
    meta_f.write_text('{"model_version": "WRONG_VER", "feature_schema": ["Traffic_Density"]}', encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="Version mismatch"):
        mgr.register_bundle(
            model_family="accident_risk",
            model_name="logistic_regression",
            scope="default",
            model_version="A26.1.0-logreg",
            primary_model_role="model",
            file_specs=[
                ("model", "model", model_f, True),
                ("model_metadata", "metadata", meta_f, True),
                ("preprocessing", "preprocessing", prep_f, True),
                ("imputation_medians", "preprocessing", med_f, True),
                ("feature_schema", "config", sch_f, True),
            ],
        )

    # 2. Register clean bundle, then tamper with model file bytes & verify checksum/size catches it
    meta_f.write_text('{"model_version": "A26.1.0-logreg", "feature_schema": ["Traffic_Density"]}', encoding="utf-8")
    mgr.register_bundle(
        model_family="accident_risk",
        model_name="logistic_regression",
        scope="default",
        model_version="A26.1.0-logreg",
        primary_model_role="model",
        file_specs=[
            ("model", "model", model_f, True),
            ("model_metadata", "metadata", meta_f, True),
            ("preprocessing", "preprocessing", prep_f, True),
            ("imputation_medians", "preprocessing", med_f, True),
            ("feature_schema", "config", sch_f, True),
        ],
    )
    assert mgr.validate_bundle("accident_risk", "logistic_regression", "default").valid is True

    model_f.write_bytes(b"corrupted-different-length")
    rep_corrupt = mgr.validate_bundle("accident_risk", "logistic_regression", "default")
    assert rep_corrupt.valid is False
    assert rep_corrupt.size_mismatches
    assert rep_corrupt.checksum_mismatches

    prep_f.unlink()
    rep_missing = mgr.validate_bundle("accident_risk", "logistic_regression", "default")
    assert rep_missing.valid is False
    assert "preprocessing" in rep_missing.missing_required_roles


# ==============================================================================
# PART 2: REAL ARTIFACT REGISTRATION & LOADER COMPATIBILITY (ISOLATED DB)
# ==============================================================================


def test_real_roadguard_artifacts_register_validate_and_load_cleanly(tmp_path: Path) -> None:
    """Register real saved models into temp registry DB and confirm A23/A28/A32 loaders work."""
    out = register_existing_roadguard_artifacts(tracking_dir=tmp_path / "real_registry")
    assert out["registered_count"] == 13
    assert out["all_valid"] is True
    assert "traffic_forecasting/graph_wavenet" in out["unregistered_blocked_models"]

    mgr = ArtifactManager(tracking_dir=tmp_path / "real_registry")

    # Verify TrafficForecastEngine compatibility
    b_xgb = mgr.resolve_bundle("traffic_forecasting", "xgboost", "metr_la")
    t_eng = TrafficForecastEngine(models_dir=b_xgb.get_path("model_15m").parent.parent)
    loaded_t = t_eng.load_dataset("metr_la")
    assert 15 in loaded_t.models_by_horizon

    # Verify AccidentRiskEngine compatibility
    b_risk = mgr.resolve_bundle("accident_risk", "logistic_regression", "default")
    r_eng = AccidentRiskEngine(
        models_dir=b_risk.get_path("model").parent.parent,
        processed_dir=b_risk.get_path("preprocessing").parent,
    )
    loaded_r = r_eng.load()
    assert loaded_r.model_version == b_risk.model_version
    assert "NOT_CALIBRATED" in loaded_r.calibration_status

    # Verify AnomalyEventService compatibility
    b_anom = mgr.resolve_bundle("anomaly_detection", "isolation_forest", "pems_bay")
    a_svc = AnomalyEventService(
        "pems_bay",
        "isolation_forest",
        models_dir=b_anom.get_path("preprocessing").parent.parent,
    )
    loaded_a = a_svc.load()
    assert loaded_a["model_id"] == "isolation_forest"

    # Verify .gitignore covers binary artifacts
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in ("models/**/*.ubj", "models/**/*.joblib", "models/**/*.keras", "models/**/*.npz", "experiments/*.db"):
        assert pattern in gitignore
