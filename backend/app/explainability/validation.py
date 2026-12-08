"""Programmatic explanation validation helpers for ROADGUARD (A35).

Provides reusable validation checks for:
- Structural schema, feature-name integrity, scope isolation, and SHAP additivity.
- Determinism / repeatability across repeated runs for identical inputs.
- Attribution stability & perturbation sensitivity (cosine similarity, L1 shift, rank overlap).
- Missing-feature, multi-horizon, regime-contrast, and background-seed consistency checks.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .schemas import (
    EXPLAINABILITY_SCHEMA_VERSION,
    ExplanationScope,
    GlobalExplanation,
    LocalExplanation,
)


@dataclass(frozen=True)
class ValidationCheckResult:
    """Outcome of a single named explanation validation check."""

    check_name: str
    model_key: str
    passed: bool
    metrics: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_global_explanation_contract(
    global_exp: GlobalExplanation,
    expected_feature_schema: Optional[Sequence[str]] = None,
) -> ValidationCheckResult:
    """Verify global scope isolation, non-negative monotonic ranking, schema match, and train background."""
    reasons: List[str] = []
    if global_exp.schema_version != EXPLAINABILITY_SCHEMA_VERSION:
        reasons.append(f"Unexpected schema_version={global_exp.schema_version}")
    if global_exp.explanation_scope != ExplanationScope.GLOBAL.value:
        reasons.append(f"Expected global scope, got '{global_exp.explanation_scope}'")
    if global_exp.background_split != "train":
        reasons.append(f"Background split must be 'train', got '{global_exp.background_split}'")

    schema = list(global_exp.feature_schema)
    if expected_feature_schema is not None and schema != list(expected_feature_schema):
        reasons.append("feature_schema does not match expected model feature ordering.")

    ranked_names = [item.feature_name for item in global_exp.ranked_features]
    if set(ranked_names) != set(schema) or len(ranked_names) != len(schema):
        reasons.append("ranked_features do not cover exact feature_schema 1:1.")

    vals = [item.mean_abs_shap for item in global_exp.ranked_features]
    ranks = [item.rank for item in global_exp.ranked_features]
    if any(not np.isfinite(v) or v < 0.0 for v in vals):
        reasons.append("mean_abs_shap contains negative or non-finite values.")
    if any(vals[i] < vals[i + 1] for i in range(len(vals) - 1)):
        reasons.append("ranked_features are not monotonically non-increasing by mean_abs_shap.")
    if ranks != list(range(1, len(schema) + 1)):
        reasons.append("Ranks are not contiguous 1..F.")
    if not global_exp.non_causal_disclaimer.strip():
        reasons.append("Missing non_causal_disclaimer.")

    return ValidationCheckResult(
        check_name="global_explanation_contract",
        model_key=global_exp.model_key,
        passed=(len(reasons) == 0),
        metrics={
            "feature_count": len(schema),
            "sample_count": global_exp.sample_count,
            "top_feature": ranked_names[0] if ranked_names else None,
            "top_mean_abs_shap": vals[0] if vals else None,
            "violations": reasons,
        },
        notes="; ".join(reasons) if reasons else "Passed all global schema, scope, and ranking invariants.",
    )


def validate_local_explanation_contract(
    local_exp: LocalExplanation,
    expected_prediction_id: Optional[str] = None,
    expected_model_version: Optional[str] = None,
    expected_feature_schema: Optional[Sequence[str]] = None,
    max_additivity_error: float = 1e-3,
) -> ValidationCheckResult:
    """Verify local prediction_id/version linkage, feature correspondence, additivity, and usefulness."""
    reasons: List[str] = []
    if local_exp.explanation_scope != ExplanationScope.LOCAL.value:
        reasons.append(f"Expected local scope, got '{local_exp.explanation_scope}'")
    if expected_prediction_id is not None and local_exp.prediction_id != expected_prediction_id:
        reasons.append("prediction_id mismatch against explained prediction.")
    if not local_exp.prediction_id.strip():
        reasons.append("prediction_id must be non-empty.")
    if expected_model_version is not None and local_exp.model_version != expected_model_version:
        reasons.append(f"model_version mismatch: {local_exp.model_version} != {expected_model_version}")
    if not local_exp.model_version.strip():
        reasons.append("model_version must be non-empty.")

    schema = list(local_exp.feature_schema)
    if expected_feature_schema is not None and schema != list(expected_feature_schema):
        reasons.append("feature_schema does not match expected feature list.")

    contrib_names = [c.feature_name for c in local_exp.all_contributions]
    if set(contrib_names) != set(schema) or len(contrib_names) != len(schema):
        reasons.append("all_contributions do not match feature_schema 1:1.")

    shap_vals = [c.shap_value for c in local_exp.all_contributions]
    if any(not np.isfinite(s) for s in shap_vals):
        reasons.append("Non-finite SHAP value found in local contributions.")
    if abs(local_exp.additivity_error) > max_additivity_error:
        reasons.append(
            f"additivity_error={local_exp.additivity_error} exceeds threshold={max_additivity_error}."
        )
    if abs((local_exp.base_value + local_exp.shap_sum) - local_exp.explained_output_value) > 1e-3:
        reasons.append("base_value + shap_sum disagrees with explained_output_value.")

    if not local_exp.non_causal_disclaimer.strip():
        reasons.append("Missing non_causal_disclaimer.")
    for c in local_exp.top_positive_contributors:
        if c.shap_value <= 0:
            reasons.append(f"Non-positive entry '{c.feature_name}' in top_positive_contributors.")
    for c in local_exp.top_negative_contributors:
        if c.shap_value >= 0:
            reasons.append(f"Non-negative entry '{c.feature_name}' in top_negative_contributors.")

    return ValidationCheckResult(
        check_name="local_explanation_contract",
        model_key=local_exp.model_key,
        passed=(len(reasons) == 0),
        metrics={
            "prediction_id": local_exp.prediction_id,
            "model_version": local_exp.model_version,
            "feature_count": len(schema),
            "additivity_error": local_exp.additivity_error,
            "explained_output_value": local_exp.explained_output_value,
            "violations": reasons,
        },
        notes="; ".join(reasons) if reasons else "Passed local schema, linkage, additivity, and directionality checks.",
    )


def aligned_shap_vector(local_exp: LocalExplanation) -> np.ndarray:
    """Return local SHAP vector aligned strictly in local_exp.feature_schema order."""
    by_name = {c.feature_name: float(c.shap_value) for c in local_exp.all_contributions}
    return np.asarray([by_name[f] for f in local_exp.feature_schema], dtype=np.float64)


def compute_attribution_similarity(
    exp_a: LocalExplanation,
    exp_b: LocalExplanation,
    top_k: int = 5,
) -> Dict[str, float]:
    """Compare two local explanations in identical feature space (cosine, L1, max diff, top-k Jaccard)."""
    if exp_a.feature_schema != exp_b.feature_schema:
        raise ValueError("Cannot compare explanations with differing feature_schema.")
    va = aligned_shap_vector(exp_a)
    vb = aligned_shap_vector(exp_b)
    norm_a = float(np.linalg.norm(va))
    norm_b = float(np.linalg.norm(vb))
    cosine = (
        float(np.dot(va, vb) / (norm_a * norm_b))
        if norm_a > 1e-12 and norm_b > 1e-12
        else (1.0 if norm_a <= 1e-12 and norm_b <= 1e-12 else 0.0)
    )
    diff = np.abs(va - vb)

    top_a = {c.feature_name for c in exp_a.all_contributions[:top_k]}
    top_b = {c.feature_name for c in exp_b.all_contributions[:top_k]}
    union = top_a | top_b
    jaccard = float(len(top_a & top_b) / len(union)) if union else 1.0

    return {
        "cosine_similarity": round(cosine, 6),
        "l1_distance": round(float(np.sum(diff)), 6),
        "l2_distance": round(float(np.linalg.norm(diff)), 6),
        "max_abs_feature_diff": round(float(np.max(diff)), 6),
        "top_k_jaccard": round(jaccard, 6),
        "output_delta": round(float(exp_b.explained_output_value - exp_a.explained_output_value), 6),
    }


def spearman_rank_correlation(
    global_a: GlobalExplanation,
    global_b: GlobalExplanation,
) -> Dict[str, float]:
    """Compute Spearman rank correlation of feature importances between two global explanations."""
    ranks_a = {item.feature_name: float(item.rank) for item in global_a.ranked_features}
    ranks_b = {item.feature_name: float(item.rank) for item in global_b.ranked_features}
    common = [f for f in global_a.feature_schema if f in ranks_b]
    if len(common) < 2:
        raise ValueError("Need at least 2 common features for Spearman rank correlation.")
    ra = np.asarray([ranks_a[f] for f in common], dtype=np.float64)
    rb = np.asarray([ranks_b[f] for f in common], dtype=np.float64)
    ra_c = ra - np.mean(ra)
    rb_c = rb - np.mean(rb)
    denom = float(np.linalg.norm(ra_c) * np.linalg.norm(rb_c))
    rho = float(np.dot(ra_c, rb_c) / denom) if denom > 1e-12 else 1.0

    top5_a = {item.feature_name for item in global_a.ranked_features[:5]}
    top5_b = {item.feature_name for item in global_b.ranked_features[:5]}
    return {
        "spearman_rho": round(rho, 6),
        "top5_overlap_count": int(len(top5_a & top5_b)),
        "top5_jaccard": round(float(len(top5_a & top5_b) / len(top5_a | top5_b)), 6),
    }


def check_repeatability(
    explain_fn: Callable[[], LocalExplanation],
    repeats: int = 3,
) -> ValidationCheckResult:
    """Execute identical explanation call repeatedly and verify exact deterministic SHAP stability."""
    if repeats < 2:
        raise ValueError("repeats must be >= 2.")
    exps = [explain_fn() for _ in range(repeats)]
    base = exps[0]
    max_diff = 0.0
    versions = {e.model_version for e in exps}
    pred_ids = {e.prediction_id for e in exps}

    for other in exps[1:]:
        sim = compute_attribution_similarity(base, other, top_k=5)
        max_diff = max(max_diff, sim["max_abs_feature_diff"])

    passed = (max_diff <= 1e-7) and (len(versions) == 1)
    return ValidationCheckResult(
        check_name="repeatability_determinism",
        model_key=base.model_key,
        passed=passed,
        metrics={
            "repeats": repeats,
            "max_abs_shap_diff": round(max_diff, 9),
            "unique_model_versions": sorted(versions),
            "distinct_prediction_ids": len(pred_ids),
        },
        notes="Exact deterministic attributions across repeated calls." if passed else "Non-deterministic SHAP variance observed.",
    )
