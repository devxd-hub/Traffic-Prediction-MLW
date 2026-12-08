"""Guard and status verification tests for ROADGUARD A34 (Graph Model Explainability).

Confirms strictly from real repository state that:
1. No graph-based forecasting model has been trained and A21 remains BLOCKED.
2. RoadguardExplainer does NOT expose or fabricate any graph explanation.
3. Calls attempting graph global/local explanations fail cleanly with UnsupportedModelError.
4. Required A34 documentation exists with NOT APPLICABLE / BLOCKED evidence.
"""

from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.explainability import (
    UNSUPPORTED_EXPLAINABILITY_MODELS,
    RoadguardExplainer,
    UnsupportedModelError,
)
from backend.app.ml.traffic.graph_readiness import audit_graph_forecasting_readiness


def test_real_repo_has_no_trained_graph_model_and_a21_is_blocked() -> None:
    """Verify repository state objectively justifies A34 NOT APPLICABLE status."""
    audit = audit_graph_forecasting_readiness()
    assert audit.ready_for_graph_forecasting is False
    assert audit.status == "BLOCKED"
    assert audit.checks["graph_exists"] is False
    assert audit.checks["sensor_coordinates_available"] is False

    models_traffic_dir = PROJECT_ROOT / "models" / "traffic"
    for candidate in ("graph_wavenet", "dcrnn", "stgcn"):
        cdir = models_traffic_dir / candidate
        assert not (cdir.exists() and any(cdir.rglob("*"))), f"Unexpected graph model artifact directory: {cdir}"


def test_graph_explainability_status_reports_not_applicable() -> None:
    """RoadguardExplainer.get_graph_explainability_status() must expose accurate blocker evidence."""
    exp = RoadguardExplainer()
    status = exp.get_graph_explainability_status()

    assert status["task_id"] == "A34"
    assert status["applicable"] is False
    assert status["status"] == "NOT_APPLICABLE_BLOCKED_ON_A21"
    assert status["candidate_architecture"] == "Graph WaveNet"
    assert status["trained_graph_artifacts_found"] == []
    assert status["graph_readiness_status"] == "BLOCKED"
    assert len(status["missing_prerequisites"]) >= 2


def test_no_unsupported_graph_explanation_is_exposed() -> None:
    """Direct graph model registry and explain calls must raise UnsupportedModelError cleanly."""
    exp = RoadguardExplainer()
    assert "traffic_graph_wavenet" in UNSUPPORTED_EXPLAINABILITY_MODELS
    assert "traffic_graph_wavenet" in exp.get_model_support_matrix()["excluded_or_blocked_models"]

    with pytest.raises(UnsupportedModelError, match="A21"):
        exp.assert_model_supported("traffic_graph_wavenet")
    with pytest.raises(UnsupportedModelError, match="NOT APPLICABLE"):
        exp.explain_graph_global("metr_la")
    with pytest.raises(UnsupportedModelError, match="NOT APPLICABLE"):
        exp.explain_graph_local("metr_la")


def test_a34_documentation_records_blocked_prerequisites() -> None:
    """Verify docs/ml/explainability/GRAPH_EXPLAINABILITY.md exists and records conditional status."""
    doc_path = PROJECT_ROOT / "docs" / "ml" / "explainability" / "GRAPH_EXPLAINABILITY.md"
    assert doc_path.exists()
    text = doc_path.read_text(encoding="utf-8")
    assert "NOT APPLICABLE" in text
    assert "BLOCKED" in text
    assert "Graph WaveNet" in text
    assert "0 / 532" in text
