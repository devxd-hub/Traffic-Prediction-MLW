"""Model card discovery and documentation consistency checks for Group B/C access (A39)."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .schemas import PROJECT_ROOT, RegistryNotFoundError


DEFAULT_MODEL_CARDS_DIR = PROJECT_ROOT / "docs" / "ml" / "model_cards"
DEFAULT_MODEL_CATALOGUE_PATH = DEFAULT_MODEL_CARDS_DIR / "MODEL_CATALOGUE.md"

REQUIRED_MODEL_CARD_SECTIONS: Tuple[str, ...] = (
    "## A. Model Identity",
    "## B. Purpose",
    "## C. Training Data",
    "## D. Methodology",
    "## E. Evaluation",
    "## F. Artifacts",
    "## G. Explainability",
    "## H. Limitations",
    "## I. Intended Use",
)


@dataclass(frozen=True)
class ModelCardEntry:
    """Stable catalogue metadata pointing Group B RAG and Group C backend to model cards."""

    model_key: str
    model_name: str
    model_family: str
    task_id: str
    version: str
    card_filename: str
    status: str
    evaluated: bool
    has_trained_binary: bool
    inference_ready: bool
    artifact_paths: Tuple[str, ...] = ()

    @property
    def card_path(self) -> Path:
        return DEFAULT_MODEL_CARDS_DIR / self.card_filename

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["card_path"] = str(self.card_path)
        d["artifact_paths"] = list(self.artifact_paths)
        return d


MODEL_CARD_ENTRIES: Tuple[ModelCardEntry, ...] = (
    ModelCardEntry(
        model_key="traffic_baselines",
        model_name="Persistence / Historical Mean / Seasonal Naive (24h)",
        model_family="traffic_forecasting",
        task_id="A18",
        version="baseline-a18",
        card_filename="traffic_baselines_a18.md",
        status="evaluated_reference_baseline",
        evaluated=True,
        has_trained_binary=False,
        inference_ready=True,
        artifact_paths=("reports/traffic_forecasting/baseline_results.json",),
    ),
    ModelCardEntry(
        model_key="traffic_xgboost",
        model_name="XGBoost",
        model_family="traffic_forecasting",
        task_id="A19",
        version="xgboost-3.4.1",
        card_filename="traffic_xgboost.md",
        status="selected_primary_inference",
        evaluated=True,
        has_trained_binary=True,
        inference_ready=True,
        artifact_paths=(
            "models/traffic/xgboost/metr_la/xgb_horizon_15min.ubj",
            "models/traffic/xgboost/pems_bay/xgb_horizon_15min.ubj",
        ),
    ),
    ModelCardEntry(
        model_key="traffic_lstm",
        model_name="LSTM (Multi-Horizon)",
        model_family="traffic_forecasting",
        task_id="A20",
        version="keras-lstm-a20",
        card_filename="traffic_lstm.md",
        status="evaluated_secondary_comparator",
        evaluated=True,
        has_trained_binary=True,
        inference_ready=False,
        artifact_paths=(
            "models/traffic/lstm/metr_la/lstm_multihorizon.keras",
            "models/traffic/lstm/pems_bay/lstm_multihorizon.keras",
        ),
    ),
    ModelCardEntry(
        model_key="accident_risk_logistic_regression",
        model_name="logistic_regression",
        model_family="accident_risk",
        task_id="A26",
        version="A26.1.0-logreg",
        card_filename="accident_risk_logistic_regression.md",
        status="selected_primary_inference_uncalibrated",
        evaluated=True,
        has_trained_binary=True,
        inference_ready=True,
        artifact_paths=("models/accident_risk/baseline/logistic_regression/model.joblib",),
    ),
    ModelCardEntry(
        model_key="accident_risk_random_forest",
        model_name="random_forest",
        model_family="accident_risk",
        task_id="A26",
        version="A26.1.0-rf",
        card_filename="accident_risk_random_forest.md",
        status="evaluated_baseline_comparator",
        evaluated=True,
        has_trained_binary=True,
        inference_ready=False,
        artifact_paths=("models/accident_risk/baseline/random_forest/model.joblib",),
    ),
    ModelCardEntry(
        model_key="accident_risk_xgboost",
        model_name="xgboost",
        model_family="accident_risk",
        task_id="A26",
        version="A26.1.0-xgb",
        card_filename="accident_risk_xgboost.md",
        status="evaluated_baseline_comparator",
        evaluated=True,
        has_trained_binary=True,
        inference_ready=False,
        artifact_paths=("models/accident_risk/baseline/xgboost/model.ubj",),
    ),
    ModelCardEntry(
        model_key="anomaly_conditional_z_baseline",
        model_name="conditional_z_baseline",
        model_family="anomaly_detection",
        task_id="A30",
        version="A30.1.0-conditional_z_baseline",
        card_filename="anomaly_conditional_z_baseline.md",
        status="evaluated_secondary_reference",
        evaluated=True,
        has_trained_binary=False,
        inference_ready=True,
        artifact_paths=(
            "models/anomaly/metr_la/baseline_stats.npz",
            "models/anomaly/pems_bay/baseline_stats.npz",
        ),
    ),
    ModelCardEntry(
        model_key="anomaly_isolation_forest",
        model_name="isolation_forest",
        model_family="anomaly_detection",
        task_id="A30",
        version="A30.1.0-isolation_forest",
        card_filename="anomaly_isolation_forest.md",
        status="selected_primary_inference",
        evaluated=True,
        has_trained_binary=True,
        inference_ready=True,
        artifact_paths=(
            "models/anomaly/metr_la/isolation_forest/model.joblib",
            "models/anomaly/pems_bay/isolation_forest/model.joblib",
        ),
    ),
    ModelCardEntry(
        model_key="anomaly_local_outlier_factor",
        model_name="local_outlier_factor",
        model_family="anomaly_detection",
        task_id="A30",
        version="A30.1.0-local_outlier_factor",
        card_filename="anomaly_local_outlier_factor.md",
        status="evaluated_deprecated_rejected",
        evaluated=True,
        has_trained_binary=True,
        inference_ready=False,
        artifact_paths=(
            "models/anomaly/metr_la/local_outlier_factor/model.joblib",
            "models/anomaly/pems_bay/local_outlier_factor/model.joblib",
        ),
    ),
    ModelCardEntry(
        model_key="anomaly_autoencoder",
        model_name="autoencoder",
        model_family="anomaly_detection",
        task_id="A30",
        version="A30.1.0-autoencoder",
        card_filename="anomaly_autoencoder.md",
        status="evaluated_secondary_not_selected",
        evaluated=True,
        has_trained_binary=True,
        inference_ready=False,
        artifact_paths=(
            "models/anomaly/metr_la/autoencoder/model.keras",
            "models/anomaly/pems_bay/autoencoder/model.keras",
        ),
    ),
)

BLOCKED_OR_EXCLUDED_CATALOGUE_MODELS: Dict[str, str] = {
    "Graph WaveNet": "BLOCKED in A21: 0/532 geocoded sensors and missing OSMnx road_network.",
    "DCRNN": "Evaluated conceptually in A21 only; never implemented or trained.",
    "STGCN": "Evaluated conceptually in A21 only; never implemented or trained.",
    "LightGBM": "Excluded in A26: not installed and redundant for n=549 risk train rows.",
    "CatBoost": "Excluded in A26: not installed and redundant for n=549 risk train rows.",
    "LSTM Autoencoder": "Excluded in A30: high CPU cost and redundant against ANOMALY_FEATURE_NAMES.",
}


def list_documented_models(model_family: Optional[str] = None) -> List[ModelCardEntry]:
    """Return all registered model card metadata entries, optionally filtered by family."""
    if model_family is None:
        return list(MODEL_CARD_ENTRIES)
    return [e for e in MODEL_CARD_ENTRIES if e.model_family == model_family]


def get_model_card_path(model_key: str) -> Path:
    """Resolve stable path to a documented model card by canonical model_key."""
    for entry in MODEL_CARD_ENTRIES:
        if entry.model_key == model_key:
            return entry.card_path
    raise RegistryNotFoundError(
        f"No model card registered for model_key='{model_key}'. "
        f"Available: {[e.model_key for e in MODEL_CARD_ENTRIES]}."
    )


def load_model_card_text(model_key: str) -> str:
    """Read Markdown text of a model card cleanly for Group B RAG or inspection."""
    path = get_model_card_path(model_key)
    if not path.exists():
        raise RegistryNotFoundError(f"Model card file missing at '{path}'.")
    return path.read_text(encoding="utf-8")


def validate_model_documentation(
    cards_dir: Path = DEFAULT_MODEL_CARDS_DIR,
    catalogue_path: Path = DEFAULT_MODEL_CATALOGUE_PATH,
) -> Dict[str, Any]:
    """Check catalogue completeness, section coverage, and artifact path existence."""
    errors: List[str] = []
    if not catalogue_path.exists():
        errors.append(f"Missing central catalogue at '{catalogue_path}'.")
        catalogue_text = ""
    else:
        catalogue_text = catalogue_path.read_text(encoding="utf-8")

    for entry in MODEL_CARD_ENTRIES:
        cpath = cards_dir / entry.card_filename
        if not cpath.exists():
            errors.append(f"Missing model card file for '{entry.model_key}': {cpath}")
            continue
        if entry.card_filename not in catalogue_text:
            errors.append(f"Catalogue does not link '{entry.card_filename}'.")
        text = cpath.read_text(encoding="utf-8")
        for sec in REQUIRED_MODEL_CARD_SECTIONS:
            if sec not in text:
                errors.append(f"Model card '{entry.card_filename}' missing section '{sec}'.")
        if entry.evaluated and "## E. Evaluation" in text and len(text.split("## E. Evaluation")[1].split("## F.")[0].strip()) < 20:
            errors.append(f"Model card '{entry.card_filename}' marked evaluated but section E is empty.")
        for rel_art in entry.artifact_paths:
            if not (PROJECT_ROOT / rel_art).exists():
                errors.append(f"Referenced artifact '{rel_art}' missing for '{entry.model_key}'.")

    for blocked_name in BLOCKED_OR_EXCLUDED_CATALOGUE_MODELS:
        if blocked_name not in catalogue_text:
            errors.append(f"Blocked/excluded model '{blocked_name}' missing from MODEL_CATALOGUE.md.")

    return {
        "valid": len(errors) == 0,
        "documented_card_count": len(MODEL_CARD_ENTRIES),
        "blocked_or_excluded_count": len(BLOCKED_OR_EXCLUDED_CATALOGUE_MODELS),
        "errors": errors,
    }
