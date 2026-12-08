"""Standardized cross-model explanation output contract and normalizer (A36).

Maps model-specific GlobalExplanation and LocalExplanation results emitted by
A33 explainers into one uniform, HTTP-independent, JSON-serializable schema
consumed by Group B AI/RAG orchestration, Group C backend APIs, and frontend charts.

Strictly omits graph node/edge attribution fields because A34 is NOT APPLICABLE
(BLOCKED on A21) and never manufactures causal claims or unsupported methods.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .schemas import (
    NON_CAUSAL_DISCLAIMER,
    SUPPORTED_EXPLAINABILITY_MODELS,
    UNSUPPORTED_EXPLAINABILITY_MODELS,
    ExplainabilityValidationError,
    ExplanationScope,
    GlobalExplanation,
    LocalExplanation,
    UnsupportedModelError,
)
from .validation import (
    validate_global_explanation_contract,
    validate_local_explanation_contract,
)

STANDARDIZED_EXPLANATION_SCHEMA_VERSION = "A36.1.0"

SUPPORTED_EXPLANATION_METHODS: Tuple[str, ...] = (
    "shap.TreeExplainer",
    "shap.LinearExplainer",
)

VALID_CONTRIBUTION_DIRECTIONS: Tuple[str, ...] = (
    "increases_target",
    "decreases_target",
    "toward_anomaly",
    "toward_normal",
    "neutral",
    "unsigned_global_importance",
)

DOMAIN_TARGET_VARIABLES: Dict[str, str] = {
    "traffic_forecasting": "traffic_speed",
    "accident_risk": "accident_risk_label",
    "anomaly_detection": "traffic_anomaly_score",
}

_DIRECTION_MAP: Dict[str, str] = {
    "increases_predicted_speed_mph": "increases_target",
    "decreases_predicted_speed_mph": "decreases_target",
    "increases_relative_risk": "increases_target",
    "decreases_relative_risk": "decreases_target",
    "toward_anomaly_shorter_depth": "toward_anomaly",
    "toward_normal_deeper_path": "toward_normal",
    "neutral_zero_impact": "neutral",
}


def _normalize_iso_utc(value: Any, field_name: str = "timestamp") -> str:
    """Validate timestamp and normalize strictly to UTC ISO-8601 (+00:00)."""
    if not isinstance(value, str) or not value.strip():
        raise ExplainabilityValidationError(f"'{field_name}' must be a non-empty string.")
    try:
        ts = pd.Timestamp(value)
    except Exception as exc:
        raise ExplainabilityValidationError(
            f"Unparseable '{field_name}' value '{value}': {exc}"
        ) from exc
    if pd.isna(ts):
        raise ExplainabilityValidationError(f"'{field_name}' resolved to NaT.")
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts.isoformat()


def _validate_finite_number(
    value: Any,
    field_name: str,
    allow_none: bool = False,
) -> Optional[float]:
    if value is None:
        if allow_none:
            return None
        raise ExplainabilityValidationError(f"Required numeric field '{field_name}' cannot be None.")
    if isinstance(value, bool):
        raise ExplainabilityValidationError(f"Field '{field_name}' must be float, not bool.")
    try:
        fval = float(value)
    except (TypeError, ValueError) as exc:
        raise ExplainabilityValidationError(
            f"Invalid numeric value for '{field_name}': {value!r}."
        ) from exc
    if not np.isfinite(fval):
        raise ExplainabilityValidationError(
            f"Field '{field_name}' must be finite, got {value!r}."
        )
    return fval


@dataclass(frozen=True)
class StandardizedFeatureContribution:
    """Normalized feature attribution entry distinguishing global importance from local contributions."""

    feature_name: str
    rank: int
    attribution_role: str
    contribution_value: float
    abs_contribution_value: float
    contribution_direction: str
    feature_value: Optional[float] = None
    reference_stats: Optional[Dict[str, float]] = None

    def __post_init__(self) -> None:
        if not isinstance(self.feature_name, str) or not self.feature_name.strip():
            raise ExplainabilityValidationError("feature_name must be a non-empty string.")
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or self.rank < 1:
            raise ExplainabilityValidationError(f"rank must be int >= 1, got {self.rank!r}.")
        if self.attribution_role not in ("global_feature_importance", "local_feature_contribution"):
            raise ExplainabilityValidationError(
                f"Invalid attribution_role '{self.attribution_role}'."
            )
        _validate_finite_number(self.contribution_value, "contribution_value", allow_none=False)
        abs_v = _validate_finite_number(
            self.abs_contribution_value, "abs_contribution_value", allow_none=False
        )
        assert abs_v is not None
        if abs_v < 0.0:
            raise ExplainabilityValidationError("abs_contribution_value must be >= 0.0.")
        _validate_finite_number(self.feature_value, "feature_value", allow_none=True)
        if self.contribution_direction not in VALID_CONTRIBUTION_DIRECTIONS:
            raise ExplainabilityValidationError(
                f"Invalid contribution_direction '{self.contribution_direction}'; "
                f"expected one of {VALID_CONTRIBUTION_DIRECTIONS}."
            )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StandardizedExplanation:
    """Unified Group B / Group C / Frontend explanation output contract (A36)."""

    explanation_id: str
    schema_version: str
    explanation_scope: str
    prediction_id: Optional[str]
    task_domain: str
    dataset_id: str
    entity_identifier: Optional[str]
    model_name: str
    model_version: str
    explanation_method: str
    target_variable: str
    prediction_output_reference: Optional[Dict[str, Any]]
    important_features: Tuple[StandardizedFeatureContribution, ...]
    feature_contributions: Tuple[StandardizedFeatureContribution, ...]
    contribution_direction_semantics: str
    timestamp: str
    explanation_metadata: Dict[str, Any] = field(default_factory=dict)
    warnings_and_limitations: Tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        for req in (
            "explanation_id",
            "schema_version",
            "task_domain",
            "dataset_id",
            "model_name",
            "model_version",
            "explanation_method",
            "target_variable",
            "contribution_direction_semantics",
        ):
            val = getattr(self, req)
            if not isinstance(val, str) or not val.strip():
                raise ExplainabilityValidationError(f"'{req}' must be a non-empty string.")

        if self.explanation_method not in SUPPORTED_EXPLANATION_METHODS:
            raise UnsupportedModelError(
                f"Unsupported explanation_method '{self.explanation_method}'. "
                f"Supported: {SUPPORTED_EXPLANATION_METHODS}."
            )

        if self.explanation_scope not in (ExplanationScope.GLOBAL.value, ExplanationScope.LOCAL.value):
            raise ExplainabilityValidationError(
                f"explanation_scope must be 'global' or 'local', got {self.explanation_scope!r}."
            )

        if self.explanation_scope == ExplanationScope.LOCAL.value:
            if not isinstance(self.prediction_id, str) or not self.prediction_id.strip():
                raise ExplainabilityValidationError(
                    "Local explanations must associate with a non-empty prediction_id."
                )
            if not isinstance(self.prediction_output_reference, dict) or not self.prediction_output_reference:
                raise ExplainabilityValidationError(
                    "Local explanations must include non-empty prediction_output_reference."
                )
        else:
            if self.prediction_id is not None:
                raise ExplainabilityValidationError(
                    "Global explanations must set prediction_id=None."
                )
            if self.prediction_output_reference is not None:
                raise ExplainabilityValidationError(
                    "Global explanations must set prediction_output_reference=None."
                )

        if not self.feature_contributions:
            raise ExplainabilityValidationError("feature_contributions cannot be empty.")
        if not self.important_features:
            raise ExplainabilityValidationError("important_features cannot be empty.")
        if not self.warnings_and_limitations:
            raise ExplainabilityValidationError(
                "warnings_and_limitations must include non-causal disclaimer."
            )

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["important_features"] = [f.to_dict() for f in self.important_features]
        payload["feature_contributions"] = [f.to_dict() for f in self.feature_contributions]
        payload["warnings_and_limitations"] = list(self.warnings_and_limitations)
        return payload

    def to_json(self, indent: Optional[int] = None) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_rag_summary(self) -> Dict[str, Any]:
        """Return compact, non-causal summary dict ready for Group B RAG / AI grounding."""
        return {
            "explanation_id": self.explanation_id,
            "explanation_scope": self.explanation_scope,
            "prediction_id": self.prediction_id,
            "task_domain": self.task_domain,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "target_variable": self.target_variable,
            "prediction_output_reference": self.prediction_output_reference,
            "top_drivers": [
                {
                    "feature_name": item.feature_name,
                    "rank": item.rank,
                    "contribution_value": item.contribution_value,
                    "contribution_direction": item.contribution_direction,
                    "feature_value": item.feature_value,
                }
                for item in self.important_features
            ],
            "warnings_and_limitations": list(self.warnings_and_limitations),
        }


def _assert_supported_source(model_key: str, explainer_method: str) -> None:
    if model_key in UNSUPPORTED_EXPLAINABILITY_MODELS:
        reason = UNSUPPORTED_EXPLAINABILITY_MODELS[model_key]["reason"]
        raise UnsupportedModelError(
            f"Cannot standardize explanation for excluded/blocked model '{model_key}': {reason}"
        )
    if model_key not in SUPPORTED_EXPLAINABILITY_MODELS:
        raise UnsupportedModelError(
            f"Unknown model_key '{model_key}' cannot be standardized."
        )
    if explainer_method not in SUPPORTED_EXPLANATION_METHODS:
        raise UnsupportedModelError(
            f"Unsupported explanation method '{explainer_method}' for standardized output. "
            f"Supported: {SUPPORTED_EXPLANATION_METHODS}."
        )


def _direction_semantics_for_domain(task_domain: str, scope: str) -> str:
    if scope == ExplanationScope.GLOBAL.value:
        return (
            "Unsigned mean(|SHAP|) global feature importance over training background; "
            "indicates average predictive sensitivity, never direction on a single instance or causality."
        )
    if task_domain == "anomaly_detection":
        return (
            "TreeSHAP path-depth contribution (edges): 'toward_anomaly' (negative) shortens isolation path "
            "depth (stronger anomaly push); 'toward_normal' (positive) deepens path (more normal)."
        )
    if task_domain == "accident_risk":
        return (
            "Additive attribution toward uncalibrated relative risk score/log-odds: "
            "'increases_target' (+) raises relative risk score; 'decreases_target' (-) lowers it."
        )
    return (
        "Additive TreeSHAP contribution in mph relative to training base value: "
        "'increases_target' (+) raises forecasted traffic speed; 'decreases_target' (-) lowers it."
    )


def standardize_explanation(
    explanation: Union[GlobalExplanation, LocalExplanation],
    *,
    top_k: int = 5,
    prediction_reference: Optional[Mapping[str, Any]] = None,
) -> StandardizedExplanation:
    """Validate and standardize a GlobalExplanation or LocalExplanation without recomputing SHAP."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ExplainabilityValidationError(f"top_k must be integer >= 1, got {top_k!r}.")

    if isinstance(explanation, GlobalExplanation):
        _assert_supported_source(explanation.model_key, explanation.explainer_method)
        check = validate_global_explanation_contract(explanation)
        if not check.passed:
            raise ExplainabilityValidationError(
                f"GlobalExplanation failed contract validation: {check.notes}"
            )

        contribs: List[StandardizedFeatureContribution] = []
        for item in explanation.ranked_features:
            contribs.append(
                StandardizedFeatureContribution(
                    feature_name=item.feature_name,
                    rank=item.rank,
                    attribution_role="global_feature_importance",
                    contribution_value=round(float(item.mean_abs_shap), 6),
                    abs_contribution_value=round(float(item.mean_abs_shap), 6),
                    contribution_direction="unsigned_global_importance",
                    feature_value=None,
                    reference_stats={
                        "mean_signed_shap": round(float(item.mean_signed_shap), 6),
                        "std_abs_shap": round(float(item.std_abs_shap), 6),
                    },
                )
            )

        warnings_list: List[str] = [explanation.non_causal_disclaimer or NON_CAUSAL_DISCLAIMER]
        for note in explanation.notes:
            if note and note not in warnings_list:
                warnings_list.append(note)

        ts_utc = (
            _normalize_iso_utc(explanation.generated_at_utc, "generated_at_utc")
            if explanation.generated_at_utc
            else datetime.now(timezone.utc).isoformat()
        )
        return StandardizedExplanation(
            explanation_id=explanation.explanation_id,
            schema_version=STANDARDIZED_EXPLANATION_SCHEMA_VERSION,
            explanation_scope=ExplanationScope.GLOBAL.value,
            prediction_id=None,
            task_domain=explanation.task_domain,
            dataset_id=explanation.dataset_id,
            entity_identifier=None,
            model_name=explanation.model_name,
            model_version=explanation.model_version,
            explanation_method=explanation.explainer_method,
            target_variable=DOMAIN_TARGET_VARIABLES.get(explanation.task_domain, "target"),
            prediction_output_reference=None,
            important_features=tuple(contribs[:top_k]),
            feature_contributions=tuple(contribs),
            contribution_direction_semantics=_direction_semantics_for_domain(
                explanation.task_domain, ExplanationScope.GLOBAL.value
            ),
            timestamp=ts_utc,
            explanation_metadata={
                "source_schema_version": explanation.schema_version,
                "model_key": explanation.model_key,
                "output_space": explanation.output_space,
                "output_unit": explanation.output_unit,
                "background_split": explanation.background_split,
                "sample_count": explanation.sample_count,
                "feature_count": len(explanation.feature_schema),
                "graph_explainability_status": "NOT_APPLICABLE_BLOCKED_ON_A21",
            },
            warnings_and_limitations=tuple(warnings_list),
        )

    if isinstance(explanation, LocalExplanation):
        _assert_supported_source(explanation.model_key, explanation.explainer_method)
        check = validate_local_explanation_contract(explanation)
        if not check.passed:
            raise ExplainabilityValidationError(
                f"LocalExplanation failed contract validation: {check.notes}"
            )

        contribs = []
        for item in explanation.all_contributions:
            norm_dir = _DIRECTION_MAP.get(item.direction)
            if norm_dir is None:
                norm_dir = (
                    "neutral"
                    if abs(float(item.shap_value)) <= 1e-9
                    else (
                        "toward_normal"
                        if explanation.task_domain == "anomaly_detection" and float(item.shap_value) > 0
                        else (
                            "toward_anomaly"
                            if explanation.task_domain == "anomaly_detection"
                            else ("increases_target" if float(item.shap_value) > 0 else "decreases_target")
                        )
                    )
                )
            contribs.append(
                StandardizedFeatureContribution(
                    feature_name=item.feature_name,
                    rank=item.rank,
                    attribution_role="local_feature_contribution",
                    contribution_value=round(float(item.shap_value), 6),
                    abs_contribution_value=round(float(item.abs_shap_value), 6),
                    contribution_direction=norm_dir,
                    feature_value=item.feature_value,
                    reference_stats=None,
                )
            )

        pred_ref: Dict[str, Any] = {
            "prediction_id": explanation.prediction_id,
            "predicted_value": float(explanation.predicted_value),
            "output_unit": explanation.output_unit,
            **dict(explanation.prediction_summary),
        }
        if prediction_reference:
            pred_ref.update(dict(prediction_reference))

        warnings_list = [explanation.non_causal_disclaimer or NON_CAUSAL_DISCLAIMER]
        if explanation.task_domain == "accident_risk" and not any("CALIBRATED" in w for w in explanation.warnings):
            warnings_list.append(
                "Relative risk score is uncalibrated (NOT_CALIBRATED) on synthetic-origin training data."
            )
        for w in explanation.warnings:
            if w and w not in warnings_list:
                warnings_list.append(w)

        ts_utc = _normalize_iso_utc(explanation.timestamp, "timestamp")
        entity_clean = (
            None
            if not explanation.entity_identifier
            or explanation.entity_identifier == "scenario_snapshot_no_road_id"
            else explanation.entity_identifier
        )
        return StandardizedExplanation(
            explanation_id=explanation.explanation_id,
            schema_version=STANDARDIZED_EXPLANATION_SCHEMA_VERSION,
            explanation_scope=ExplanationScope.LOCAL.value,
            prediction_id=explanation.prediction_id,
            task_domain=explanation.task_domain,
            dataset_id=explanation.dataset_id,
            entity_identifier=entity_clean,
            model_name=explanation.model_name,
            model_version=explanation.model_version,
            explanation_method=explanation.explainer_method,
            target_variable=DOMAIN_TARGET_VARIABLES.get(explanation.task_domain, "target"),
            prediction_output_reference=pred_ref,
            important_features=tuple(contribs[:top_k]),
            feature_contributions=tuple(contribs),
            contribution_direction_semantics=_direction_semantics_for_domain(
                explanation.task_domain, ExplanationScope.LOCAL.value
            ),
            timestamp=ts_utc,
            explanation_metadata={
                "source_schema_version": explanation.schema_version,
                "model_key": explanation.model_key,
                "output_space": explanation.output_space,
                "output_unit": explanation.output_unit,
                "base_value": explanation.base_value,
                "shap_sum": explanation.shap_sum,
                "explained_output_value": explanation.explained_output_value,
                "additivity_error": explanation.additivity_error,
                "feature_count": len(explanation.feature_schema),
                "generated_at_utc": explanation.generated_at_utc,
                "graph_explainability_status": "NOT_APPLICABLE_BLOCKED_ON_A21",
            },
            warnings_and_limitations=tuple(warnings_list),
        )

    raise UnsupportedModelError(
        f"Expected GlobalExplanation or LocalExplanation, got unsupported type {type(explanation).__name__}."
    )


def standardize_explanations(
    explanations: Sequence[Union[GlobalExplanation, LocalExplanation]],
    *,
    top_k: int = 5,
) -> List[StandardizedExplanation]:
    """Standardize a batch of validated A33 Global/Local explanations."""
    if not explanations:
        raise ExplainabilityValidationError("explanations sequence cannot be empty.")
    return [standardize_explanation(item, top_k=top_k) for item in explanations]
