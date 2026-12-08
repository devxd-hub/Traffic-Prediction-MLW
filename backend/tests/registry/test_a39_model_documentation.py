"""Consistency and integrity tests for ROADGUARD A39 Model Documentation & Catalogue."""

from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.explainability import RoadguardExplainer  # noqa: E402
from backend.app.ml.registry import (  # noqa: E402
    DEFAULT_MODEL_CARDS_DIR,
    DEFAULT_MODEL_CATALOGUE_PATH,
    MODEL_CARD_ENTRIES,
    ArtifactManager,
    ExperimentTracker,
    RegistryNotFoundError,
    get_model_card_path,
    list_documented_models,
    load_model_card_text,
    validate_model_documentation,
)


def test_model_documentation_completeness_and_artifact_links() -> None:
    """Every catalogue entry, model card section A-I, and artifact path must validate cleanly."""
    res = validate_model_documentation()
    assert res["valid"] is True, f"Documentation errors: {res['errors']}"
    assert res["documented_card_count"] == 10
    assert res["blocked_or_excluded_count"] == 6
    assert DEFAULT_MODEL_CATALOGUE_PATH.exists()


def test_model_cards_match_experiment_tracker_and_artifact_manager() -> None:
    """Verify consistent model versions and identifiers across cards, ArtifactManager, and ExperimentTracker."""
    tracker = ExperimentTracker()
    mgr = ArtifactManager()
    bundles = {b.bundle_id for b in mgr.list_bundles()}
    run_versions = {r.run.model_version for r in tracker.list_runs() if r.run.model_version}

    assert "traffic_forecasting/xgboost/metr_la/xgboost-3.4.1-metr_la" in bundles
    assert "accident_risk/logistic_regression/default/A26.1.0-logreg" in bundles
    assert "anomaly_detection/isolation_forest/metr_la/A30.1.0-isolation_forest" in bundles

    for entry in list_documented_models():
        text = load_model_card_text(entry.model_key)
        assert entry.model_family in text
        if entry.version not in ("xgboost-3.4.1", "keras-lstm-a20"):
            assert entry.version in text
        if entry.has_trained_binary and entry.version.startswith(("A26", "A30")):
            assert entry.version in run_versions

    # Discovery lookup raises cleanly on unknown keys
    with pytest.raises(RegistryNotFoundError):
        get_model_card_path("graph_wavenet_nonexistent")


def test_explainability_and_blocked_model_status_documented_honestly() -> None:
    """Confirm Graph WaveNet stays labeled BLOCKED and excluded explainability models match A33."""
    catalogue_text = DEFAULT_MODEL_CATALOGUE_PATH.read_text(encoding="utf-8")
    assert "BLOCKED" in catalogue_text
    assert "Graph WaveNet" in catalogue_text

    # No standalone card exists for untrained Graph WaveNet
    assert not (DEFAULT_MODEL_CARDS_DIR / "traffic_graph_wavenet.md").exists()

    exp = RoadguardExplainer()
    matrix = exp.get_model_support_matrix()
    for excluded in ("traffic_graph_wavenet", "traffic_lstm", "anomaly_autoencoder", "anomaly_local_outlier_factor"):
        assert excluded in matrix["excluded_or_blocked_models"]
