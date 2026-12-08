"""Reusable accident-risk inference module for ROADGUARD backend integration (A28).

Loads the A27-selected Logistic Regression baseline model (`logistic_regression`),
frozen A25 preprocessing artifacts (`NormalizationPipelineMetadata`, train-only
imputation medians, feature schema), and A27 threshold/tier metadata once, validates
incoming scenario inputs strictly without training or fabricating location IDs,
and outputs structured relative scenario risk assessments.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import uuid

import joblib
import numpy as np
import pandas as pd

from backend.app.data.preprocessing.a5_normalization import (
    NormalizationPipelineMetadata,
    RoadguardA5Transformer,
)
from backend.app.data.preprocessing.config import ACCIDENT_PREDICTION_SCHEMA
from .baseline_models import DEFAULT_RISK_MODELS_DIR, extract_feature_matrix
from .config import (
    ALLOWED_RAW_CATEGORICAL_FEATURES,
    ALLOWED_RAW_NUMERIC_FEATURES,
    AccidentRiskConfig,
    DEFAULT_ACCIDENT_REPORTS_DIR,
    DEFAULT_ACCIDENT_RISK_DIR,
)
from .prepare_risk_data import _add_pre_prediction_features

logger = logging.getLogger("roadguard.accident_risk.inference")

SELECTED_RISK_MODEL_ID = "logistic_regression"
REQUIRED_RAW_INPUT_FIELDS: Tuple[str, ...] = (
    ALLOWED_RAW_NUMERIC_FEATURES + ALLOWED_RAW_CATEGORICAL_FEATURES
)

DEFAULT_EVALUATION_REPORT_JSON = (
    DEFAULT_ACCIDENT_REPORTS_DIR / "evaluation" / "evaluation_report.json"
)
DEFAULT_VAL_SELECTED_THRESHOLD = 0.40
DEFAULT_TERTILE_CUTOFFS: Dict[str, float] = {
    "low_max_exclusive": 0.4183,
    "moderate_max_exclusive": 0.5104,
}


class RiskInferenceError(Exception):
    """Base controlled exception for A28 accident-risk inference."""


class RiskArtifactNotFoundError(RiskInferenceError):
    """Raised when a required model or preprocessing artifact file is missing."""


class RiskArtifactCompatibilityError(RiskInferenceError):
    """Raised when saved artifacts are corrupt, malformed, or schema-incompatible."""


class RiskValidationError(RiskInferenceError):
    """Raised when input payload keys, types, ranges, or categories are invalid."""


class RiskPredictionError(RiskInferenceError):
    """Raised when estimator inference fails unexpectedly at runtime."""


@dataclass(frozen=True)
class AccidentRiskRequest:
    """Standardized scenario input schema required by the A27-selected model."""

    Weather: Optional[str]
    Road_Type: Optional[str]
    Time_of_Day: Optional[str]
    Traffic_Density: Optional[float]
    Speed_Limit: Optional[float]
    Number_of_Vehicles: Optional[float]
    Driver_Alcohol: Optional[float]
    Road_Condition: Optional[str]
    Vehicle_Type: Optional[str]
    Driver_Age: Optional[float]
    Driver_Experience: Optional[float]
    Road_Light_Condition: Optional[str]

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "AccidentRiskRequest":
        """Strictly build request from mapping; rejects missing or unexpected keys."""
        if not isinstance(payload, Mapping):
            raise RiskValidationError(
                f"Expected Mapping or AccidentRiskRequest, got {type(payload).__name__}."
            )
        req_set = set(REQUIRED_RAW_INPUT_FIELDS)
        provided_set = set(payload.keys())
        missing = sorted(req_set - provided_set)
        unexpected = sorted(provided_set - req_set)
        if missing:
            raise RiskValidationError(f"Missing required input features: {missing}.")
        if unexpected:
            raise RiskValidationError(
                f"Unexpected / unsupported input feature names: {unexpected}."
            )
        return cls(**{k: payload[k] for k in REQUIRED_RAW_INPUT_FIELDS})

    def to_raw_dict(self) -> Dict[str, Any]:
        return {k: getattr(self, k) for k in REQUIRED_RAW_INPUT_FIELDS}


@dataclass(frozen=True)
class AccidentRiskPrediction:
    """Structured inference output contract reflecting A24/A27 relative-risk semantics."""

    prediction_id: str
    target_definition: str
    road_or_geographical_identifier: Optional[str]
    prediction_timestamp: str
    prediction_horizon: str
    predicted_class: int
    relative_risk_score: float
    risk_category: str
    decision_threshold: float
    model_name: str
    model_version: str
    calibration_status: str
    warnings: Tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["warnings"] = list(self.warnings)
        return data


@dataclass
class LoadedRiskArtifacts:
    """Cached model estimator, preprocessing transformer, and validated metadata."""

    model_name: str
    model_version: str
    estimator: Any
    feature_schema: Tuple[str, ...]
    transformer: RoadguardA5Transformer
    train_imputation_medians: Dict[str, Any]
    decision_threshold: float
    tertile_cutoffs: Dict[str, float]
    calibration_status: str
    artifact_paths: Dict[str, str]


def _read_json_strict(path: Path, label: str) -> Any:
    if not path.exists():
        raise RiskArtifactNotFoundError(
            f"Missing required {label} artifact at '{path}'."
        )
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RiskArtifactCompatibilityError(
            f"Corrupt or invalid {label} JSON at '{path}': {exc}"
        ) from exc


def _score_to_relative_category(score: float, cutoffs: Mapping[str, float]) -> str:
    if score < float(cutoffs["low_max_exclusive"]):
        return "LOW_RELATIVE_RISK"
    if score < float(cutoffs["moderate_max_exclusive"]):
        return "MODERATE_RELATIVE_RISK"
    return "ELEVATED_RELATIVE_RISK"


def load_risk_inference_artifacts(
    model_id: str = SELECTED_RISK_MODEL_ID,
    models_dir: Path = DEFAULT_RISK_MODELS_DIR,
    processed_dir: Path = DEFAULT_ACCIDENT_RISK_DIR,
    evaluation_report_path: Optional[Path] = DEFAULT_EVALUATION_REPORT_JSON,
    threshold_override: Optional[float] = None,
) -> LoadedRiskArtifacts:
    """Load selected trained model, frozen A25 preprocessor, and A27 threshold metadata."""
    model_dir = Path(models_dir) / model_id
    proc_dir = Path(processed_dir)

    meta_path = model_dir / "model_metadata.json"
    meta = _read_json_strict(meta_path, "model_metadata")
    if not isinstance(meta, dict) or meta.get("model_identifier") != model_id:
        raise RiskArtifactCompatibilityError(
            f"Invalid or mismatched model_metadata.json for '{model_id}' in '{model_dir}'."
        )

    art_path = Path(meta.get("artifact_path", ""))
    if not art_path.exists():
        art_path = model_dir / "model.joblib"
    if not art_path.exists():
        raise RiskArtifactNotFoundError(
            f"Trained model binary not found for '{model_id}' at '{art_path}'."
        )

    try:
        estimator = joblib.load(art_path)
    except Exception as exc:
        raise RiskArtifactCompatibilityError(
            f"Failed to load model artifact '{art_path}': {exc}"
        ) from exc
    if not hasattr(estimator, "predict_proba"):
        raise RiskArtifactCompatibilityError(
            f"Loaded estimator '{art_path}' does not support predict_proba()."
        )

    prep_meta_path = proc_dir / "preprocessing_metadata.json"
    if not prep_meta_path.exists():
        raise RiskArtifactNotFoundError(
            f"Missing required preprocessing_metadata.json artifact at '{prep_meta_path}'."
        )
    try:
        norm_meta = NormalizationPipelineMetadata.load(prep_meta_path)
    except Exception as exc:
        raise RiskArtifactCompatibilityError(
            f"Corrupt preprocessing_metadata.json at '{prep_meta_path}': {exc}"
        ) from exc

    transformer = RoadguardA5Transformer(default_numeric_scaler="standard")
    transformer.metadata = norm_meta
    transformer.fitted = True

    medians_path = proc_dir / "imputation_medians_train_only.json"
    medians = _read_json_strict(medians_path, "imputation_medians_train_only")
    if not isinstance(medians, dict):
        raise RiskArtifactCompatibilityError(
            f"imputation_medians_train_only.json must be a JSON object in '{medians_path}'."
        )

    feat_schema_path = proc_dir / "schemas" / "feature_schema.json"
    feat_schema_json = _read_json_strict(feat_schema_path, "feature_schema")
    expected_features = tuple(feat_schema_json.get("model_ready_feature_columns", []))
    model_features = tuple(meta.get("feature_schema", []))
    if not expected_features or expected_features != model_features:
        raise RiskArtifactCompatibilityError(
            "Feature schema mismatch between feature_schema.json and model_metadata.json."
        )

    # Read A27 threshold, calibration status, and tertiles if evaluation report is present
    threshold = DEFAULT_VAL_SELECTED_THRESHOLD
    cutoffs = dict(DEFAULT_TERTILE_CUTOFFS)
    cal_status = "NOT_CALIBRATED (NOT_APPLIED_INSUFFICIENT_VALIDATION_DATA)"
    if evaluation_report_path is not None and Path(evaluation_report_path).exists():
        eval_json = _read_json_strict(Path(evaluation_report_path), "evaluation_report")
        m_eval = eval_json.get("models", {}).get(model_id, {})
        if "threshold_selection_from_val" in m_eval:
            threshold = float(m_eval["threshold_selection_from_val"]["selected_threshold"])
        if "relative_risk_tiers" in m_eval and "cutoffs" in m_eval["relative_risk_tiers"]:
            cutoffs = dict(m_eval["relative_risk_tiers"]["cutoffs"])
        c_info = m_eval.get("calibration_analysis", {})
        if c_info.get("calibration_applied") is True:
            cal_status = f"CALIBRATED ({c_info.get('recommended_calibration_method', 'applied')})"
        elif "status" in c_info:
            cal_status = f"NOT_CALIBRATED ({c_info['status']})"

    if threshold_override is not None:
        if isinstance(threshold_override, bool) or not (0.0 < float(threshold_override) < 1.0):
            raise RiskValidationError("decision_threshold must be strictly between 0.0 and 1.0.")
        threshold = float(threshold_override)

    return LoadedRiskArtifacts(
        model_name=model_id,
        model_version=str(meta["model_version"]),
        estimator=estimator,
        feature_schema=expected_features,
        transformer=transformer,
        train_imputation_medians=medians,
        decision_threshold=threshold,
        tertile_cutoffs=cutoffs,
        calibration_status=cal_status,
        artifact_paths={
            "model": str(art_path),
            "model_metadata": str(meta_path),
            "preprocessing_metadata": str(prep_meta_path),
            "imputation_medians": str(medians_path),
            "feature_schema": str(feat_schema_path),
        },
    )


def _validate_and_normalize_row(
    raw: Dict[str, Any],
    artifacts: LoadedRiskArtifacts,
    risk_cfg: AccidentRiskConfig,
    allow_missing_feature_values: bool,
) -> Tuple[Dict[str, Any], List[str]]:
    """Validate types, bounds, categories, and apply A25 missing policy if opted in."""
    row: Dict[str, Any] = {}
    warnings: List[str] = []
    imputed_cols: List[str] = []

    # 1. Numeric fields validation against ACCIDENT_PREDICTION_SCHEMA bounds
    num_ranges = ACCIDENT_PREDICTION_SCHEMA.numerical_ranges
    for col in ALLOWED_RAW_NUMERIC_FEATURES:
        val = raw[col]
        if val is None or (isinstance(val, float) and np.isnan(val)):
            if not allow_missing_feature_values:
                raise RiskValidationError(
                    f"Missing value for required numeric feature '{col}' (set allow_missing_feature_values=True to use frozen train-median handling)."
                )
            row[f"{col}_was_missing"] = 1
            row[col] = np.nan
            imputed_cols.append(col)
            continue

        if isinstance(val, bool):
            raise RiskValidationError(f"Feature '{col}' must be numeric, not bool.")
        try:
            fval = float(val)
        except (TypeError, ValueError) as exc:
            raise RiskValidationError(
                f"Invalid numeric value for '{col}': {val!r}."
            ) from exc
        if not np.isfinite(fval):
            raise RiskValidationError(f"Feature '{col}' must be finite, got {val!r}.")

        lo, hi = num_ranges[col]
        if (lo is not None and fval < lo) or (hi is not None and fval > hi):
            raise RiskValidationError(
                f"Feature '{col}' value {fval} outside supported schema bounds [{lo}, {hi}]."
            )
        if col == "Driver_Alcohol" and fval not in (0.0, 1.0):
            raise RiskValidationError(
                f"Feature 'Driver_Alcohol' must be binary 0 or 1, got {fval}."
            )
        row[col] = fval
        row[f"{col}_was_missing"] = 0

    # Domain logic checks matching A4/A25 cleaning rules
    age_val = row["Driver_Age"]
    exp_val = row["Driver_Experience"]
    if (
        isinstance(age_val, float)
        and isinstance(exp_val, float)
        and not np.isnan(age_val)
        and not np.isnan(exp_val)
    ):
        if exp_val > age_val:
            raise RiskValidationError(
                f"Invalid input: Driver_Experience ({exp_val}) cannot exceed Driver_Age ({age_val})."
            )
        if exp_val > age_val - risk_cfg.driver_license_min_age:
            warnings.append(
                f"Narrow Driver_Age/Driver_Experience margin (diff={age_val - exp_val:.1f} yrs); matches synthetic-like source margin flag."
            )

    # Apply frozen train-only medians only when explicitly enabled for NaN cells
    medians = artifacts.train_imputation_medians
    if pd.isna(row["Driver_Age"]):
        exp_c = row["Driver_Experience"]
        base_age = float(medians["Driver_Age"])
        row["Driver_Age"] = (
            float(max(base_age, exp_c + 4.0)) if not pd.isna(exp_c) else base_age
        )
    if pd.isna(row["Driver_Experience"]):
        base_exp = float(medians["Driver_Experience"])
        row["Driver_Experience"] = float(min(base_exp, max(0.0, row["Driver_Age"] - 4.0)))
    for col in ("Traffic_Density", "Speed_Limit", "Number_of_Vehicles", "Driver_Alcohol"):
        if pd.isna(row[col]):
            row[col] = float(medians[col])

    # Speed outlier indicator identical to A4/A25 threshold (> 140)
    is_speed_outlier = 1 if float(row["Speed_Limit"]) > risk_cfg.speed_outlier_threshold else 0
    row["flag_speed_outlier"] = is_speed_outlier
    if is_speed_outlier:
        warnings.append(
            f"Speed_Limit={row['Speed_Limit']} exceeds {risk_cfg.speed_outlier_threshold} outlier flag threshold."
        )

    # 2. Categorical fields validation against ACCIDENT_PREDICTION_SCHEMA allowed sets
    allowed_cats = ACCIDENT_PREDICTION_SCHEMA.allowed_categories
    for col in ALLOWED_RAW_CATEGORICAL_FEATURES:
        val = raw[col]
        if val is None or (isinstance(val, float) and np.isnan(val)):
            if not allow_missing_feature_values:
                raise RiskValidationError(
                    f"Missing value for required categorical feature '{col}' (set allow_missing_feature_values=True to use frozen 'Unknown' policy)."
                )
            row[col] = "Unknown"
            row[f"{col}_was_missing"] = 1
            imputed_cols.append(col)
            continue

        if not isinstance(val, str) or not val.strip():
            raise RiskValidationError(
                f"Feature '{col}' must be a non-empty string, got {val!r}."
            )
        sval = val.strip()
        if sval not in allowed_cats[col]:
            raise RiskValidationError(
                f"Invalid category '{sval}' for '{col}'. Allowed values: {sorted(allowed_cats[col])}."
            )
        row[col] = sval
        row[f"{col}_was_missing"] = 0

    if imputed_cols:
        warnings.append(
            f"Missing input values handled via frozen A25 train policy for columns: {imputed_cols}."
        )
    warnings.append(
        "Uncalibrated relative scenario score (not calibrated accident probability; no road_id/GPS context)."
    )
    return row, warnings


class AccidentRiskEngine:
    """Thread-safe reusable accident-risk inference service independent of FastAPI."""

    def __init__(
        self,
        model_id: str = SELECTED_RISK_MODEL_ID,
        models_dir: Path = DEFAULT_RISK_MODELS_DIR,
        processed_dir: Path = DEFAULT_ACCIDENT_RISK_DIR,
        evaluation_report_path: Optional[Path] = DEFAULT_EVALUATION_REPORT_JSON,
        decision_threshold_override: Optional[float] = None,
        allow_missing_feature_values: bool = False,
        risk_cfg: Optional[AccidentRiskConfig] = None,
    ) -> None:
        self.model_id = model_id
        self.models_dir = Path(models_dir)
        self.processed_dir = Path(processed_dir)
        self.evaluation_report_path = (
            Path(evaluation_report_path) if evaluation_report_path is not None else None
        )
        self.decision_threshold_override = decision_threshold_override
        self.allow_missing_feature_values = bool(allow_missing_feature_values)
        self.risk_cfg = risk_cfg or AccidentRiskConfig(
            processed_dir=self.processed_dir
        )
        self._lock = threading.RLock()
        self._artifacts: Optional[LoadedRiskArtifacts] = None

    def load(self, force_reload: bool = False) -> LoadedRiskArtifacts:
        """Load model & preprocessing artifacts once and cache in memory."""
        with self._lock:
            if force_reload or self._artifacts is None:
                self._artifacts = load_risk_inference_artifacts(
                    model_id=self.model_id,
                    models_dir=self.models_dir,
                    processed_dir=self.processed_dir,
                    evaluation_report_path=self.evaluation_report_path,
                    threshold_override=self.decision_threshold_override,
                )
                logger.info(
                    "Loaded accident risk engine model='%s' (%s), threshold=%.2f, calibration=%s",
                    self._artifacts.model_name,
                    self._artifacts.model_version,
                    self._artifacts.decision_threshold,
                    self._artifacts.calibration_status,
                )
            return self._artifacts

    def get_model_info(self) -> Dict[str, Any]:
        """Report loaded model identity, required raw fields, threshold, and calibration status."""
        art = self.load()
        return {
            "model_name": art.model_name,
            "model_version": art.model_version,
            "required_input_fields": list(REQUIRED_RAW_INPUT_FIELDS),
            "model_ready_feature_count": len(art.feature_schema),
            "decision_threshold": art.decision_threshold,
            "tertile_cutoffs": art.tertile_cutoffs,
            "calibration_status": art.calibration_status,
            "allow_missing_feature_values": self.allow_missing_feature_values,
            "artifact_paths": art.artifact_paths,
        }

    def predict(
        self, request: Union[AccidentRiskRequest, Mapping[str, Any]]
    ) -> AccidentRiskPrediction:
        """Validate a single scenario request and return structured relative risk output."""
        return self.predict_batch([request])[0]

    def predict_batch(
        self, requests: Sequence[Union[AccidentRiskRequest, Mapping[str, Any]]]
    ) -> List[AccidentRiskPrediction]:
        """Validate and run vectorized inference over a batch of scenario requests."""
        if not requests:
            raise RiskValidationError("requests batch must not be empty.")
        art = self.load()

        normalized_rows: List[Dict[str, Any]] = []
        row_warnings: List[Tuple[str, ...]] = []

        for idx, item in enumerate(requests):
            if isinstance(item, AccidentRiskRequest):
                req_dict = item.to_raw_dict()
            elif isinstance(item, Mapping):
                req_dict = AccidentRiskRequest.from_mapping(item).to_raw_dict()
            else:
                raise RiskValidationError(
                    f"Unsupported request type at index {idx}: {type(item).__name__}."
                )
            norm_row, warns = _validate_and_normalize_row(
                req_dict,
                art,
                self.risk_cfg,
                allow_missing_feature_values=self.allow_missing_feature_values,
            )
            normalized_rows.append(norm_row)
            row_warnings.append(tuple(warns))

        # Apply exact A25 feature engineering + frozen A5 normalization without refitting
        df_raw_batch = pd.DataFrame(normalized_rows)
        df_feat = _add_pre_prediction_features(df_raw_batch, self.risk_cfg)
        df_norm = art.transformer.transform(df_feat)

        try:
            x_mat = extract_feature_matrix(df_norm, art.feature_schema)
            scores = art.estimator.predict_proba(x_mat)[:, 1].astype(np.float64)
        except Exception as exc:
            raise RiskPredictionError(f"Model prediction execution failed: {exc}") from exc

        ts_utc = datetime.now(timezone.utc).isoformat()
        results: List[AccidentRiskPrediction] = []
        for score_val, warns in zip(scores, row_warnings):
            s_rounded = round(float(score_val), 6)
            pred_cls = int(s_rounded >= art.decision_threshold)
            tier = _score_to_relative_category(s_rounded, art.tertile_cutoffs)
            results.append(
                AccidentRiskPrediction(
                    prediction_id=str(uuid.uuid4()),
                    target_definition=(
                        "accident_risk_label (relative scenario risk score inside training distribution; "
                        "NOT calibrated real-world probability)"
                    ),
                    road_or_geographical_identifier=None,
                    prediction_timestamp=ts_utc,
                    prediction_horizon="condition_based_scenario_snapshot",
                    predicted_class=pred_cls,
                    relative_risk_score=s_rounded,
                    risk_category=tier,
                    decision_threshold=art.decision_threshold,
                    model_name=art.model_name,
                    model_version=art.model_version,
                    calibration_status=art.calibration_status,
                    warnings=warns,
                )
            )
        return results


def load_risk_inference_engine(
    models_dir: Path = DEFAULT_RISK_MODELS_DIR,
    processed_dir: Path = DEFAULT_ACCIDENT_RISK_DIR,
    allow_missing_feature_values: bool = False,
) -> AccidentRiskEngine:
    """Convenience factory preloading the selected accident-risk engine once."""
    engine = AccidentRiskEngine(
        models_dir=models_dir,
        processed_dir=processed_dir,
        allow_missing_feature_values=allow_missing_feature_values,
    )
    engine.load()
    return engine


def predict_accident_risk(
    request: Union[AccidentRiskRequest, Mapping[str, Any]],
    engine: Optional[AccidentRiskEngine] = None,
) -> AccidentRiskPrediction:
    """Module-level helper for single scenario risk prediction."""
    active_engine = engine or AccidentRiskEngine()
    return active_engine.predict(request)


def predict_accident_risk_batch(
    requests: Sequence[Union[AccidentRiskRequest, Mapping[str, Any]]],
    engine: Optional[AccidentRiskEngine] = None,
) -> List[AccidentRiskPrediction]:
    """Module-level helper for batch scenario risk prediction."""
    active_engine = engine or AccidentRiskEngine()
    return active_engine.predict_batch(requests)
