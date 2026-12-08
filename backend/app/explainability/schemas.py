"""Structured schemas, model support registry, and exceptions for ROADGUARD A33 explainability."""

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


EXPLAINABILITY_SCHEMA_VERSION = "A33.1.0"

NON_CAUSAL_DISCLAIMER = (
    "Model feature attributions explain statistical sensitivity of the trained model's "
    "numerical output relative to its training background; they do not establish real-world "
    "causality or confirm incident root causes."
)


class ExplanationScope(str, Enum):
    """Explicit separation between dataset-level global importance and per-prediction local explanations."""

    GLOBAL = "global"
    LOCAL = "local"


SUPPORTED_EXPLAINABILITY_MODELS: Dict[str, Dict[str, str]] = {
    "traffic_xgboost": {
        "task_domain": "traffic_forecasting",
        "model_name": "XGBoost",
        "explainer_method": "shap.TreeExplainer",
        "output_space": "predicted_speed_mph",
        "status": "supported_selected_primary",
        "notes": "Exact tree SHAP over 17 engineered features per dataset (metr_la, pems_bay) and horizon (15, 30, 60 min).",
    },
    "accident_risk_logistic_regression": {
        "task_domain": "accident_risk",
        "model_name": "LogisticRegression",
        "explainer_method": "shap.LinearExplainer",
        "output_space": "log_odds_relative_risk",
        "status": "supported_selected_primary",
        "notes": "Exact linear SHAP on standardized 59-feature schema; uncalibrated relative risk propensity (not calibrated crash probability).",
    },
    "accident_risk_random_forest": {
        "task_domain": "accident_risk",
        "model_name": "RandomForestClassifier",
        "explainer_method": "shap.TreeExplainer",
        "output_space": "predicted_class1_score",
        "status": "supported_baseline_comparator",
        "notes": "Tree SHAP class-1 probability decomposition over 59 standardized baseline features.",
    },
    "accident_risk_xgboost": {
        "task_domain": "accident_risk",
        "model_name": "XGBClassifier",
        "explainer_method": "shap.TreeExplainer",
        "output_space": "log_odds_margin",
        "status": "supported_baseline_comparator",
        "notes": "Exact tree SHAP in margin space over 59 baseline features.",
    },
    "anomaly_isolation_forest": {
        "task_domain": "anomaly_detection",
        "model_name": "IsolationForest",
        "explainer_method": "shap.TreeExplainer",
        "output_space": "mean_isolation_path_depth",
        "status": "supported_selected_primary",
        "notes": "Exact tree-path SHAP over 10 anomaly features; negative values indicate shorter isolation paths (stronger anomaly push). Unsupervised heuristic only (zero incident labels).",
    },
}

UNSUPPORTED_EXPLAINABILITY_MODELS: Dict[str, Dict[str, str]] = {
    "traffic_graph_wavenet": {
        "task_domain": "traffic_forecasting",
        "reason": "BLOCKED in A21: model never trained and zero model artifacts exist.",
    },
    "traffic_lstm": {
        "task_domain": "traffic_forecasting",
        "reason": (
            "Excluded by design in A33: sequential Keras LSTM takes 3D (12, 11) tensors and was not selected "
            "in A22; SHAP Gradient/Kernel attribution over recurrent tensors is noisy and TensorFlow-coupled."
        ),
    },
    "anomaly_autoencoder": {
        "task_domain": "anomaly_detection",
        "reason": (
            "Excluded by design in A33: symmetric MSE reconstruction score lacks clean additive Shapley framing "
            "and requires TensorFlow KERAS_HOME isolation; IsolationForest was selected in A31."
        ),
    },
    "anomaly_local_outlier_factor": {
        "task_domain": "anomaly_detection",
        "reason": (
            "Excluded by design in A33: non-parametric k-NN density detector was rejected in A31 due to O(N_ref * N_eval) "
            "latency, making KernelSHAP prohibitively slow for serving."
        ),
    },
}


class ExplainabilityError(Exception):
    """Base controlled exception for ROADGUARD explainability."""


class UnsupportedModelError(ExplainabilityError):
    """Raised when explanations are requested for an untrained, blocked, or excluded model."""


class ExplainabilityArtifactError(ExplainabilityError):
    """Raised when required trained model, schema, or background training artifacts are missing/invalid."""


class ExplainabilityValidationError(ExplainabilityError):
    """Raised when explanation inputs, feature orders, or prediction contexts fail validation."""


@dataclass(frozen=True)
class FeatureContribution:
    """Single feature attribution entry in a local prediction explanation."""

    feature_name: str
    feature_value: Optional[float]
    shap_value: float
    abs_shap_value: float
    direction: str
    rank: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GlobalFeatureImportanceItem:
    """Dataset-level global importance metric computed from a training background sample."""

    feature_name: str
    mean_abs_shap: float
    mean_signed_shap: float
    std_abs_shap: float
    rank: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GlobalExplanation:
    """Global model feature-importance contract strictly separate from local explanations."""

    explanation_id: str
    schema_version: str
    explanation_scope: str
    task_domain: str
    dataset_id: str
    model_key: str
    model_name: str
    model_version: str
    explainer_method: str
    output_space: str
    output_unit: str
    background_split: str
    sample_count: int
    feature_schema: Tuple[str, ...]
    ranked_features: Tuple[GlobalFeatureImportanceItem, ...]
    non_causal_disclaimer: str = NON_CAUSAL_DISCLAIMER
    notes: Tuple[str, ...] = field(default_factory=tuple)
    generated_at_utc: str = ""

    def top_features(self, k: int = 10) -> List[GlobalFeatureImportanceItem]:
        return list(self.ranked_features[: max(0, int(k))])

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["feature_schema"] = list(self.feature_schema)
        payload["ranked_features"] = [item.to_dict() for item in self.ranked_features]
        payload["notes"] = list(self.notes)
        return payload


@dataclass(frozen=True)
class LocalExplanation:
    """Per-prediction local attribution linked to exact prediction_id, model version, and schema."""

    explanation_id: str
    schema_version: str
    explanation_scope: str
    prediction_id: str
    task_domain: str
    dataset_id: str
    entity_identifier: str
    timestamp: str
    model_key: str
    model_name: str
    model_version: str
    explainer_method: str
    output_space: str
    output_unit: str
    base_value: float
    shap_sum: float
    explained_output_value: float
    additivity_error: float
    predicted_value: float
    prediction_summary: Dict[str, Any]
    feature_schema: Tuple[str, ...]
    top_positive_contributors: Tuple[FeatureContribution, ...]
    top_negative_contributors: Tuple[FeatureContribution, ...]
    all_contributions: Tuple[FeatureContribution, ...]
    non_causal_disclaimer: str = NON_CAUSAL_DISCLAIMER
    warnings: Tuple[str, ...] = field(default_factory=tuple)
    generated_at_utc: str = ""

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["feature_schema"] = list(self.feature_schema)
        payload["top_positive_contributors"] = [c.to_dict() for c in self.top_positive_contributors]
        payload["top_negative_contributors"] = [c.to_dict() for c in self.top_negative_contributors]
        payload["all_contributions"] = [c.to_dict() for c in self.all_contributions]
        payload["warnings"] = list(self.warnings)
        return payload
