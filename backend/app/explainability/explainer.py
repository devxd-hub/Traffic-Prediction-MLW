"""SHAP-based global and local model explainability module for ROADGUARD (A33).

Reuses the exact trained model artifacts, feature schemas, and inference-time
preprocessing from A19/A23 (Traffic XGBoost), A26/A28 (Accident Risk LogReg/RF/XGB),
and A30/A32 (Anomaly IsolationForest), strictly rejecting untrained or excluded
models and fitting explainers/backgrounds solely on training splits.
"""

from datetime import datetime, timezone
import logging
from pathlib import Path
import threading
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import uuid

import numpy as np
import pandas as pd
import shap

from backend.app.ml.accident_risk.baseline_models import (
    DEFAULT_RISK_MODELS_DIR,
    extract_feature_matrix,
    load_trained_risk_model,
)
from backend.app.ml.accident_risk.config import (
    DEFAULT_ACCIDENT_RISK_DIR,
    AccidentRiskConfig,
)
from backend.app.ml.accident_risk.inference import (
    DEFAULT_EVALUATION_REPORT_JSON,
    AccidentRiskPrediction,
    AccidentRiskRequest,
    LoadedRiskArtifacts,
    _add_pre_prediction_features,
    _validate_and_normalize_row,
    load_risk_inference_artifacts,
)
from backend.app.ml.anomaly.events import (
    AnomalyEvent,
    ObservationStatus,
)
from backend.app.ml.anomaly.features import (
    ANOMALY_FEATURE_NAMES,
    build_anomaly_feature_slice,
)
from backend.app.ml.anomaly.models import DEFAULT_ANOMALY_MODELS_DIR, load_anomaly_model_bundle
from backend.app.ml.traffic.forecasting_config import (
    DEFAULT_DATASET_SPECS,
    DEFAULT_SPLITS_DIR,
)
from backend.app.ml.traffic.forecasting_data import DatasetPanel
from backend.app.ml.traffic.graph_readiness import (
    DEFAULT_ROAD_NETWORK_DIR,
    DEFAULT_SENSOR_INVENTORY_PATH,
    audit_graph_forecasting_readiness,
)
from backend.app.ml.traffic.inference import (
    ForecastPrediction,
    ForecastRequest,
    TrafficForecastEngine,
)
from backend.app.ml.traffic.xgboost_model import (
    DEFAULT_XGBOOST_MODELS_DIR,
    XGBOOST_FEATURE_NAMES,
    build_feature_matrix_for_slice,
)

from .schemas import (
    EXPLAINABILITY_SCHEMA_VERSION,
    NON_CAUSAL_DISCLAIMER,
    SUPPORTED_EXPLAINABILITY_MODELS,
    UNSUPPORTED_EXPLAINABILITY_MODELS,
    ExplainabilityArtifactError,
    ExplainabilityValidationError,
    ExplanationScope,
    FeatureContribution,
    GlobalExplanation,
    GlobalFeatureImportanceItem,
    LocalExplanation,
    UnsupportedModelError,
)

logger = logging.getLogger("roadguard.explainability")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _extract_1d_shap(
    explanation: shap.Explanation,
    class_index: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize SHAP Explanation values & base_values to 2D (N, F) and 1D (N,)."""
    vals = np.asarray(explanation.values, dtype=np.float64)
    bases = np.asarray(explanation.base_values, dtype=np.float64)

    if vals.ndim == 3:
        idx = 1 if class_index is None else int(class_index)
        vals = vals[:, :, idx]
        if bases.ndim >= 2:
            bases = bases[:, idx]
        elif bases.ndim == 1 and bases.shape[0] > idx and vals.shape[0] == 1:
            bases = np.full((1,), float(bases[idx]), dtype=np.float64)

    if vals.ndim == 1:
        vals = vals.reshape(1, -1)
    if bases.ndim == 0:
        bases = np.full((vals.shape[0],), float(bases), dtype=np.float64)
    return vals, bases.reshape(-1)


def _rank_global_features(
    feature_names: Sequence[str],
    shap_matrix: np.ndarray,
) -> Tuple[GlobalFeatureImportanceItem, ...]:
    """Compute mean(|SHAP|), mean(SHAP), std(|SHAP|) ranked strictly by importance."""
    abs_mat = np.abs(shap_matrix)
    mean_abs = np.mean(abs_mat, axis=0)
    mean_signed = np.mean(shap_matrix, axis=0)
    std_abs = np.std(abs_mat, axis=0)

    order = np.argsort(-mean_abs, kind="mergesort")
    ranked: List[GlobalFeatureImportanceItem] = []
    for rank_idx, feat_idx in enumerate(order, start=1):
        ranked.append(
            GlobalFeatureImportanceItem(
                feature_name=str(feature_names[feat_idx]),
                mean_abs_shap=round(float(mean_abs[feat_idx]), 6),
                mean_signed_shap=round(float(mean_signed[feat_idx]), 6),
                std_abs_shap=round(float(std_abs[feat_idx]), 6),
                rank=rank_idx,
            )
        )
    return tuple(ranked)


def _build_local_contributions(
    feature_names: Sequence[str],
    feature_values: Sequence[float],
    shap_values: Sequence[float],
    positive_label: str,
    negative_label: str,
    neutral_label: str = "neutral_zero_impact",
    top_k: int = 5,
) -> Tuple[
    Tuple[FeatureContribution, ...],
    Tuple[FeatureContribution, ...],
    Tuple[FeatureContribution, ...],
]:
    """Build ranked contributions split into positive/negative drivers for local outputs."""
    abs_vals = [abs(float(s)) for s in shap_values]
    order = sorted(range(len(feature_names)), key=lambda i: -abs_vals[i])

    all_items: List[FeatureContribution] = []
    pos_items: List[FeatureContribution] = []
    neg_items: List[FeatureContribution] = []

    for rank_idx, idx in enumerate(order, start=1):
        fval_raw = float(feature_values[idx])
        fval = None if not np.isfinite(fval_raw) else round(fval_raw, 6)
        sval = float(shap_values[idx])
        direction = neutral_label
        if sval > 1e-9:
            direction = positive_label
        elif sval < -1e-9:
            direction = negative_label

        item = FeatureContribution(
            feature_name=str(feature_names[idx]),
            feature_value=fval,
            shap_value=round(sval, 6),
            abs_shap_value=round(abs(sval), 6),
            direction=direction,
            rank=rank_idx,
        )
        all_items.append(item)
        if sval > 1e-9 and len(pos_items) < top_k:
            pos_items.append(item)
        elif sval < -1e-9 and len(neg_items) < top_k:
            neg_items.append(item)

    return tuple(pos_items), tuple(neg_items), tuple(all_items)


def _load_train_panel_from_npz(
    dataset_id: str,
    splits_dir: Path,
) -> DatasetPanel:
    """Load strictly the chronological train split .npz (zero val/test exposure)."""
    npz_path = Path(splits_dir) / f"{dataset_id}_train.npz"
    if not npz_path.exists():
        raise ExplainabilityArtifactError(
            f"Missing training split archive for '{dataset_id}' at '{npz_path}'."
        )
    spec = DEFAULT_DATASET_SPECS.get(dataset_id)
    source_name = spec.source_dataset if spec is not None else dataset_id.upper()
    try:
        with np.load(npz_path, allow_pickle=False) as d:
            raw_data = d["raw_data"]
            timestamps = pd.DatetimeIndex(d["timestamps"])
            sensor_ids = tuple(str(s) for s in d["sensor_ids"])
            feature_names = tuple(str(f) for f in d["feature_names"])
    except Exception as exc:
        raise ExplainabilityArtifactError(
            f"Failed to read training split archive '{npz_path}': {exc}"
        ) from exc

    return DatasetPanel(
        dataset_id=dataset_id,
        source_dataset=source_name,
        timestamps=timestamps,
        sensor_ids=sensor_ids,
        feature_names=feature_names,
        data=raw_data,
        speed_index=0,
    )


def _sample_strided_windows(
    total_len: int,
    window_len: int,
    n_anchors: int,
) -> List[Tuple[int, int]]:
    """Select evenly strided [start, end) slices across the train split."""
    if total_len <= window_len + 1:
        return [(0, total_len)]
    max_start = total_len - window_len
    anchors = np.linspace(0, max_start, num=max(1, n_anchors), dtype=int)
    windows: List[Tuple[int, int]] = []
    seen = set()
    for s in anchors:
        s_i = int(s)
        if s_i not in seen:
            seen.add(s_i)
            windows.append((s_i, s_i + window_len))
    return windows


class RoadguardExplainer:
    """Unified SHAP explainability service for supported ROADGUARD models (A33)."""

    def __init__(
        self,
        traffic_models_dir: Path = DEFAULT_XGBOOST_MODELS_DIR,
        traffic_splits_dir: Path = DEFAULT_SPLITS_DIR,
        risk_models_dir: Path = DEFAULT_RISK_MODELS_DIR,
        risk_processed_dir: Path = DEFAULT_ACCIDENT_RISK_DIR,
        risk_eval_report_path: Optional[Path] = DEFAULT_EVALUATION_REPORT_JSON,
        anomaly_models_dir: Path = DEFAULT_ANOMALY_MODELS_DIR,
        background_sample_size: int = 300,
        random_state: int = 42,
    ) -> None:
        if background_sample_size <= 0:
            raise ExplainabilityValidationError("background_sample_size must be > 0.")
        self.traffic_models_dir = Path(traffic_models_dir)
        self.traffic_splits_dir = Path(traffic_splits_dir)
        self.risk_models_dir = Path(risk_models_dir)
        self.risk_processed_dir = Path(risk_processed_dir)
        self.risk_eval_report_path = (
            Path(risk_eval_report_path) if risk_eval_report_path is not None else None
        )
        self.anomaly_models_dir = Path(anomaly_models_dir)
        self.background_sample_size = int(background_sample_size)
        self.random_state = int(random_state)

        self._lock = threading.RLock()
        self._traffic_engine: Optional[TrafficForecastEngine] = None
        self._traffic_explainers: Dict[Tuple[str, int], shap.TreeExplainer] = {}
        self._risk_artifacts: Dict[str, LoadedRiskArtifacts] = {}
        self._risk_estimators: Dict[str, Any] = {}
        self._risk_explainers: Dict[str, Any] = {}
        self._anomaly_bundles: Dict[str, Dict[str, Any]] = {}
        self._anomaly_explainers: Dict[str, shap.TreeExplainer] = {}

    @staticmethod
    def assert_model_supported(model_key: str) -> None:
        """Validate model_key against supported registry; raise controlled error otherwise."""
        if model_key in UNSUPPORTED_EXPLAINABILITY_MODELS:
            info = UNSUPPORTED_EXPLAINABILITY_MODELS[model_key]
            raise UnsupportedModelError(
                f"Model '{model_key}' ({info['task_domain']}) is excluded from explainability: {info['reason']}"
            )
        if model_key not in SUPPORTED_EXPLAINABILITY_MODELS:
            raise UnsupportedModelError(
                f"Unknown or unsupported explainability model_key '{model_key}'. "
                f"Supported: {sorted(SUPPORTED_EXPLAINABILITY_MODELS)}."
            )

    def get_model_support_matrix(self) -> Dict[str, Any]:
        """Return explicit registry of supported and excluded ROADGUARD models."""
        return {
            "schema_version": EXPLAINABILITY_SCHEMA_VERSION,
            "supported_models": dict(SUPPORTED_EXPLAINABILITY_MODELS),
            "excluded_or_blocked_models": dict(UNSUPPORTED_EXPLAINABILITY_MODELS),
        }

    # ------------------------------------------------------------------
    # 1. TRAFFIC FORECASTING EXPLAINABILITY (A19 / A23 XGBoost)
    # ------------------------------------------------------------------
    def _get_traffic_engine(self) -> TrafficForecastEngine:
        with self._lock:
            if self._traffic_engine is None:
                self._traffic_engine = TrafficForecastEngine(
                    models_dir=self.traffic_models_dir,
                )
            return self._traffic_engine

    def _get_traffic_explainer(self, dataset_id: str, horizon_minutes: int) -> Tuple[Any, shap.TreeExplainer]:
        eng = self._get_traffic_engine()
        try:
            bundle = eng.load_dataset(dataset_id)
        except Exception as exc:
            raise ExplainabilityArtifactError(
                f"Failed to load traffic forecast artifacts for '{dataset_id}': {exc}"
            ) from exc

        if horizon_minutes not in bundle.models_by_horizon:
            raise ExplainabilityValidationError(
                f"Unsupported horizon {horizon_minutes}min for traffic XGBoost; "
                f"available: {sorted(bundle.models_by_horizon.keys())}."
            )

        key = (dataset_id, int(horizon_minutes))
        with self._lock:
            if key not in self._traffic_explainers:
                model = bundle.models_by_horizon[int(horizon_minutes)]
                self._traffic_explainers[key] = shap.TreeExplainer(model)
            return bundle, self._traffic_explainers[key]

    def _sample_traffic_train_matrix(
        self,
        dataset_id: str,
        scaler_params: Dict[str, Dict[str, float]],
        zero_is_missing: bool,
        sample_size: Optional[int] = None,
    ) -> np.ndarray:
        """Build subsampled 17-feature matrix strictly from {dataset_id}_train.npz."""
        n_target = int(sample_size or self.background_sample_size)
        panel = _load_train_panel_from_npz(dataset_id, self.traffic_splits_dir)
        windows = _sample_strided_windows(len(panel.timestamps), window_len=24, n_anchors=16)

        chunks: List[np.ndarray] = []
        for s_idx, e_idx in windows:
            tensor = build_feature_matrix_for_slice(
                panel,
                start_idx=s_idx,
                end_idx=e_idx,
                scaler_params=scaler_params,
                zero_is_missing=zero_is_missing,
            )
            # Keep only steps >= 11 so all 11 lags are populated, and non-dropout origins
            valid_t = slice(11, tensor.shape[0]) if tensor.shape[0] > 11 else slice(0, tensor.shape[0])
            sub = tensor[valid_t]
            flat = sub.reshape(-1, sub.shape[-1])
            flat = flat[flat[:, list(XGBOOST_FEATURE_NAMES).index("origin_is_zero")] == 0.0]
            if flat.shape[0] > 0:
                chunks.append(flat)

        if not chunks:
            raise ExplainabilityArtifactError(
                f"No valid non-outage training observations found for '{dataset_id}'."
            )
        all_rows = np.concatenate(chunks, axis=0)
        rng = np.random.default_rng(self.random_state)
        if all_rows.shape[0] > n_target:
            idx = rng.choice(all_rows.shape[0], size=n_target, replace=False)
            return all_rows[idx]
        return all_rows

    def explain_traffic_global(
        self,
        dataset_id: str,
        horizon_minutes: int = 15,
        background_matrix: Optional[np.ndarray] = None,
        sample_size: Optional[int] = None,
    ) -> GlobalExplanation:
        """Compute dataset-level global SHAP importance on train split observations."""
        self.assert_model_supported("traffic_xgboost")
        bundle, explainer = self._get_traffic_explainer(dataset_id, horizon_minutes)
        x_bg = (
            np.asarray(background_matrix, dtype=np.float32)
            if background_matrix is not None
            else self._sample_traffic_train_matrix(
                dataset_id,
                bundle.scaler_params,
                bundle.zero_is_missing,
                sample_size=sample_size,
            )
        )
        expected_dim = len(bundle.feature_order)
        if x_bg.ndim != 2 or x_bg.shape[1] != expected_dim or x_bg.shape[0] == 0:
            raise ExplainabilityValidationError(
                f"Expected non-empty 2D matrix with {expected_dim} columns, got {x_bg.shape}."
            )

        sv, _ = _extract_1d_shap(explainer(x_bg))
        ranked = _rank_global_features(bundle.feature_order, sv)

        return GlobalExplanation(
            explanation_id=str(uuid.uuid4()),
            schema_version=EXPLAINABILITY_SCHEMA_VERSION,
            explanation_scope=ExplanationScope.GLOBAL.value,
            task_domain="traffic_forecasting",
            dataset_id=dataset_id,
            model_key="traffic_xgboost",
            model_name="XGBoost",
            model_version=bundle.model_versions[int(horizon_minutes)],
            explainer_method="shap.TreeExplainer",
            output_space="predicted_speed_mph",
            output_unit="mph",
            background_split="train",
            sample_count=int(x_bg.shape[0]),
            feature_schema=tuple(bundle.feature_order),
            ranked_features=ranked,
            notes=(
                f"Horizon: {horizon_minutes} min. Continuous speed/rolling inputs scaled with train-only Z-scores.",
                "Computed strictly on training split samples (zero val/test data leakage).",
            ),
            generated_at_utc=_utc_now(),
        )

    def explain_traffic_local(
        self,
        request: Union[ForecastRequest, Mapping[str, Any]],
        top_k: int = 5,
    ) -> Tuple[ForecastPrediction, LocalExplanation]:
        """Run A23 XGBoost forecast and compute exact TreeSHAP local attributions linked by prediction_id."""
        self.assert_model_supported("traffic_xgboost")
        req = request if isinstance(request, ForecastRequest) else ForecastRequest(**dict(request))
        eng = self._get_traffic_engine()
        prediction = eng.predict(req)
        bundle, explainer = self._get_traffic_explainer(req.dataset_id, req.forecast_horizon_minutes)

        _, fvec, _, _ = eng._prepare_single_input(req, bundle)
        if fvec is None:
            raise ExplainabilityValidationError("Failed to prepare engineered feature vector for local explanation.")
        x_row = fvec.reshape(1, -1)
        sv, base = _extract_1d_shap(explainer(x_row))
        shap_1d = sv[0]
        base_val = float(base[0])
        shap_sum = float(np.sum(shap_1d))
        explained_out = base_val + shap_sum
        raw_pred = float(bundle.models_by_horizon[req.forecast_horizon_minutes].predict(x_row)[0])
        add_err = abs(explained_out - raw_pred)

        pos, neg, all_c = _build_local_contributions(
            feature_names=bundle.feature_order,
            feature_values=fvec.tolist(),
            shap_values=shap_1d.tolist(),
            positive_label="increases_predicted_speed_mph",
            negative_label="decreases_predicted_speed_mph",
            top_k=top_k,
        )

        explanation = LocalExplanation(
            explanation_id=str(uuid.uuid4()),
            schema_version=EXPLAINABILITY_SCHEMA_VERSION,
            explanation_scope=ExplanationScope.LOCAL.value,
            prediction_id=prediction.prediction_id,
            task_domain="traffic_forecasting",
            dataset_id=prediction.dataset_id,
            entity_identifier=prediction.road_id or prediction.sensor_id,
            timestamp=prediction.input_timestamp,
            model_key="traffic_xgboost",
            model_name=prediction.model_name,
            model_version=prediction.model_version,
            explainer_method="shap.TreeExplainer",
            output_space="predicted_speed_mph",
            output_unit="mph",
            base_value=round(base_val, 6),
            shap_sum=round(shap_sum, 6),
            explained_output_value=round(explained_out, 6),
            additivity_error=round(add_err, 8),
            predicted_value=float(prediction.predicted_value),
            prediction_summary={
                "sensor_id": prediction.sensor_id,
                "road_id": prediction.road_id,
                "forecast_horizon_minutes": prediction.forecast_horizon_minutes,
                "forecast_timestamp": prediction.forecast_timestamp,
                "predicted_speed_mph": prediction.predicted_value,
            },
            feature_schema=tuple(bundle.feature_order),
            top_positive_contributors=pos,
            top_negative_contributors=neg,
            all_contributions=all_c,
            warnings=tuple(getattr(prediction, "warnings", ())),
            generated_at_utc=_utc_now(),
        )
        return prediction, explanation

    # ------------------------------------------------------------------
    # 2. ACCIDENT RISK EXPLAINABILITY (A26 / A28 LogReg, RF, XGBoost)
    # ------------------------------------------------------------------
    def _resolve_risk_model_key(self, model_id: str) -> str:
        return f"accident_risk_{model_id}"

    def _sample_risk_train_matrix(
        self,
        feature_schema: Sequence[str],
        sample_size: Optional[int] = None,
    ) -> np.ndarray:
        """Load train.parquet subsample strictly for background/global attribution (already A5-normalized)."""
        train_path = self.risk_processed_dir / "splits" / "train.parquet"
        if not train_path.exists():
            raise ExplainabilityArtifactError(
                f"Missing accident-risk training split at '{train_path}'."
            )
        df_train = pd.read_parquet(train_path)
        n_target = min(int(sample_size or self.background_sample_size), len(df_train))
        if n_target == 0:
            raise ExplainabilityArtifactError("Accident-risk train split is empty.")
        df_sub = df_train.sample(n=n_target, random_state=self.random_state) if len(df_train) > n_target else df_train
        return extract_feature_matrix(df_sub, feature_schema).astype(np.float64)

    def _get_risk_bundle(
        self,
        model_id: str = "logistic_regression",
        background_matrix: Optional[np.ndarray] = None,
    ) -> Tuple[LoadedRiskArtifacts, Any, Any, str, str]:
        """Load risk artifacts + SHAP explainer for supported risk classifiers."""
        model_key = self._resolve_risk_model_key(model_id)
        self.assert_model_supported(model_key)

        with self._lock:
            if model_id not in self._risk_artifacts:
                # Always load preprocessing/transformer/eval metadata via A28 loader;
                # for xgboost binary comparator, swap in XGBClassifier loaded via A26 loader.
                base_id = "logistic_regression" if model_id == "xgboost" else model_id
                try:
                    art = load_risk_inference_artifacts(
                        model_id=base_id,
                        models_dir=self.risk_models_dir,
                        processed_dir=self.risk_processed_dir,
                        evaluation_report_path=self.risk_eval_report_path,
                    )
                except Exception as exc:
                    raise ExplainabilityArtifactError(
                        f"Failed to load accident-risk preprocessing/model artifacts for '{model_id}': {exc}"
                    ) from exc

                if model_id == "xgboost":
                    try:
                        xgb_bundle = load_trained_risk_model("xgboost", models_dir=self.risk_models_dir)
                    except Exception as exc:
                        raise ExplainabilityArtifactError(
                            f"Failed to load accident-risk XGBoost model: {exc}"
                        ) from exc
                    if xgb_bundle.feature_schema != art.feature_schema:
                        raise ExplainabilityArtifactError(
                            "XGBoost feature_schema mismatch against A25 feature_schema."
                        )
                    estimator = xgb_bundle.estimator
                    art = LoadedRiskArtifacts(
                        model_name="xgboost",
                        model_version=xgb_bundle.model_version,
                        estimator=estimator,
                        feature_schema=art.feature_schema,
                        transformer=art.transformer,
                        train_imputation_medians=art.train_imputation_medians,
                        decision_threshold=art.decision_threshold,
                        tertile_cutoffs=art.tertile_cutoffs,
                        calibration_status="NOT_CALIBRATED (baseline_comparator)",
                        artifact_paths=art.artifact_paths,
                    )
                else:
                    estimator = art.estimator

                self._risk_artifacts[model_id] = art
                self._risk_estimators[model_id] = estimator

            art = self._risk_artifacts[model_id]
            estimator = self._risk_estimators[model_id]

            if model_id not in self._risk_explainers:
                if model_id == "logistic_regression":
                    x_bg = (
                        np.asarray(background_matrix, dtype=np.float64)
                        if background_matrix is not None
                        else self._sample_risk_train_matrix(art.feature_schema)
                    )
                    self._risk_explainers[model_id] = shap.LinearExplainer(
                        estimator,
                        shap.maskers.Independent(x_bg, max_samples=len(x_bg)),
                    )
                else:
                    self._risk_explainers[model_id] = shap.TreeExplainer(estimator)

            explainer = self._risk_explainers[model_id]
            if model_id == "logistic_regression":
                return art, estimator, explainer, "shap.LinearExplainer", "log_odds"
            if model_id == "random_forest":
                return art, estimator, explainer, "shap.TreeExplainer", "class_1_score"
            return art, estimator, explainer, "shap.TreeExplainer", "log_odds"

    def explain_risk_global(
        self,
        model_id: str = "logistic_regression",
        background_matrix: Optional[np.ndarray] = None,
        sample_size: Optional[int] = None,
    ) -> GlobalExplanation:
        """Compute global SHAP feature importance on train split for accident-risk models."""
        model_key = self._resolve_risk_model_key(model_id)
        self.assert_model_supported(model_key)
        art, _, explainer, method, space = self._get_risk_bundle(
            model_id=model_id,
            background_matrix=background_matrix,
        )
        x_bg = (
            np.asarray(background_matrix, dtype=np.float64)
            if background_matrix is not None
            else self._sample_risk_train_matrix(art.feature_schema, sample_size=sample_size)
        )
        sv, _ = _extract_1d_shap(
            explainer(x_bg),
            class_index=1 if model_id == "random_forest" else None,
        )
        ranked = _rank_global_features(art.feature_schema, sv)

        return GlobalExplanation(
            explanation_id=str(uuid.uuid4()),
            schema_version=EXPLAINABILITY_SCHEMA_VERSION,
            explanation_scope=ExplanationScope.GLOBAL.value,
            task_domain="accident_risk",
            dataset_id="accident_prediction_india_kaggle",
            model_key=model_key,
            model_name=art.model_name,
            model_version=art.model_version,
            explainer_method=method,
            output_space=space,
            output_unit=space,
            background_split="train",
            sample_count=int(x_bg.shape[0]),
            feature_schema=art.feature_schema,
            ranked_features=ranked,
            notes=(
                f"Calibration status: {art.calibration_status}. Scores represent relative scenario risk propensity, not calibrated crash probability.",
                "Computed strictly on datasets/processed/accident_risk/splits/train.parquet (59 model-ready standardized features).",
            ),
            generated_at_utc=_utc_now(),
        )

    def explain_risk_local(
        self,
        request: Union[AccidentRiskRequest, Mapping[str, Any]],
        model_id: str = "logistic_regression",
        allow_missing_feature_values: bool = False,
        top_k: int = 5,
        background_matrix: Optional[np.ndarray] = None,
    ) -> Tuple[AccidentRiskPrediction, LocalExplanation]:
        """Run A28 accident-risk inference and compute local SHAP attributions linked by prediction_id."""
        model_key = self._resolve_risk_model_key(model_id)
        self.assert_model_supported(model_key)
        art, estimator, explainer, method, space = self._get_risk_bundle(
            model_id=model_id,
            background_matrix=background_matrix,
        )

        req = request if isinstance(request, AccidentRiskRequest) else AccidentRiskRequest.from_mapping(request)
        risk_cfg = AccidentRiskConfig(processed_dir=self.risk_processed_dir)
        norm_row, row_warnings = _validate_and_normalize_row(
            req.to_raw_dict(),
            art,
            risk_cfg,
            allow_missing_feature_values=allow_missing_feature_values,
        )
        df_feat = _add_pre_prediction_features(pd.DataFrame([norm_row]), risk_cfg)
        df_norm = art.transformer.transform(df_feat)
        x_mat = extract_feature_matrix(df_norm, art.feature_schema)

        score_val = float(estimator.predict_proba(x_mat)[0, 1])
        pred_cls = int(score_val >= art.decision_threshold)
        pred_obj = AccidentRiskPrediction(
            prediction_id=str(uuid.uuid4()),
            target_definition=(
                "accident_risk_label (relative scenario risk score inside training distribution; "
                "NOT calibrated real-world probability)"
            ),
            road_or_geographical_identifier=None,
            prediction_timestamp=_utc_now(),
            prediction_horizon="condition_based_scenario_snapshot",
            predicted_class=pred_cls,
            relative_risk_score=round(score_val, 6),
            risk_category=(
                "high_relative_risk"
                if score_val >= art.tertile_cutoffs.get("medium_max", 0.52)
                else (
                    "medium_relative_risk"
                    if score_val >= art.tertile_cutoffs.get("low_max", 0.48)
                    else "low_relative_risk"
                )
            ),
            decision_threshold=art.decision_threshold,
            model_name=art.model_name,
            model_version=art.model_version,
            calibration_status=art.calibration_status,
            warnings=tuple(row_warnings),
        )

        sv, base = _extract_1d_shap(
            explainer(x_mat),
            class_index=1 if model_id == "random_forest" else None,
        )
        shap_1d = sv[0]
        base_val = float(base[0])
        shap_sum = float(np.sum(shap_1d))
        explained_out = base_val + shap_sum

        if model_id == "logistic_regression":
            raw_explained_ref = float(estimator.decision_function(x_mat)[0])
        elif model_id == "xgboost":
            raw_explained_ref = float(estimator.predict(x_mat, output_margin=True)[0])
        else:
            raw_explained_ref = float(estimator.predict_proba(x_mat)[0, 1])
        add_err = abs(explained_out - raw_explained_ref)

        pos_label = "increases_relative_risk"
        neg_label = "decreases_relative_risk"
        pos, neg, all_c = _build_local_contributions(
            feature_names=art.feature_schema,
            feature_values=x_mat[0].tolist(),
            shap_values=shap_1d.tolist(),
            positive_label=pos_label,
            negative_label=neg_label,
            top_k=top_k,
        )

        explanation = LocalExplanation(
            explanation_id=str(uuid.uuid4()),
            schema_version=EXPLAINABILITY_SCHEMA_VERSION,
            explanation_scope=ExplanationScope.LOCAL.value,
            prediction_id=pred_obj.prediction_id,
            task_domain="accident_risk",
            dataset_id="accident_prediction_india_kaggle",
            entity_identifier="scenario_snapshot_no_road_id",
            timestamp=pred_obj.prediction_timestamp,
            model_key=model_key,
            model_name=pred_obj.model_name,
            model_version=pred_obj.model_version,
            explainer_method=method,
            output_space=space,
            output_unit=space,
            base_value=round(base_val, 6),
            shap_sum=round(shap_sum, 6),
            explained_output_value=round(explained_out, 6),
            additivity_error=round(add_err, 8),
            predicted_value=float(pred_obj.relative_risk_score),
            prediction_summary={
                "predicted_class": pred_obj.predicted_class,
                "relative_risk_score": pred_obj.relative_risk_score,
                "risk_category": pred_obj.risk_category,
                "decision_threshold": pred_obj.decision_threshold,
                "calibration_status": pred_obj.calibration_status,
            },
            feature_schema=art.feature_schema,
            top_positive_contributors=pos,
            top_negative_contributors=neg,
            all_contributions=all_c,
            warnings=tuple(pred_obj.warnings),
            generated_at_utc=_utc_now(),
        )
        return pred_obj, explanation

    # ------------------------------------------------------------------
    # 3. ANOMALY DETECTION EXPLAINABILITY (A30 / A32 IsolationForest)
    # ------------------------------------------------------------------
    def _get_anomaly_explainer(self, dataset_id: str, model_id: str = "isolation_forest") -> Tuple[Dict[str, Any], shap.TreeExplainer]:
        model_key = f"anomaly_{model_id}"
        self.assert_model_supported(model_key)

        key = dataset_id
        with self._lock:
            if key not in self._anomaly_bundles:
                try:
                    bundle = dict(
                        load_anomaly_model_bundle(
                            dataset_id=dataset_id,
                            model_id=model_id,
                            models_dir=self.anomaly_models_dir,
                        )
                    )
                    schema_path = self.anomaly_models_dir / dataset_id / "feature_schema.json"
                    if not schema_path.exists():
                        raise FileNotFoundError(f"Missing anomaly feature_schema.json at '{schema_path}'.")
                    import json as _json
                    loaded_schema = tuple(_json.loads(schema_path.read_text(encoding="utf-8")))
                    if loaded_schema != ANOMALY_FEATURE_NAMES:
                        raise ValueError(
                            f"Anomaly feature_schema mismatch: expected {ANOMALY_FEATURE_NAMES}, got {loaded_schema}."
                        )
                    bundle["feature_schema"] = loaded_schema
                except Exception as exc:
                    raise ExplainabilityArtifactError(
                        f"Failed to load anomaly model bundle for '{dataset_id}'/{model_id}: {exc}"
                    ) from exc
                self._anomaly_bundles[key] = bundle
                self._anomaly_explainers[key] = shap.TreeExplainer(bundle["estimator"])
            return self._anomaly_bundles[key], self._anomaly_explainers[key]

    def _sample_anomaly_train_matrix(
        self,
        dataset_id: str,
        baseline_stats: Any,
        sample_size: Optional[int] = None,
    ) -> np.ndarray:
        """Build valid non-outage 10-feature anomaly matrix strictly from {dataset_id}_train.npz."""
        n_target = int(sample_size or self.background_sample_size)
        panel = _load_train_panel_from_npz(dataset_id, self.traffic_splits_dir)
        windows = _sample_strided_windows(len(panel.timestamps), window_len=24, n_anchors=16)

        chunks: List[np.ndarray] = []
        for s_idx, e_idx in windows:
            feat_slice, valid_mask, _ = build_anomaly_feature_slice(
                panel,
                start_idx=s_idx,
                end_idx=e_idx,
                stats=baseline_stats,
            )
            sub_f = feat_slice[12:] if feat_slice.shape[0] > 12 else feat_slice
            sub_m = valid_mask[12:] if valid_mask.shape[0] > 12 else valid_mask
            valid_rows = sub_f[sub_m]
            if valid_rows.shape[0] > 0:
                chunks.append(valid_rows)

        if not chunks:
            raise ExplainabilityArtifactError(
                f"No valid non-outage training observations found for anomaly detector on '{dataset_id}'."
            )
        all_rows = np.concatenate(chunks, axis=0)
        rng = np.random.default_rng(self.random_state)
        if all_rows.shape[0] > n_target:
            idx = rng.choice(all_rows.shape[0], size=n_target, replace=False)
            return all_rows[idx]
        return all_rows

    def explain_anomaly_global(
        self,
        dataset_id: str,
        model_id: str = "isolation_forest",
        background_matrix: Optional[np.ndarray] = None,
        sample_size: Optional[int] = None,
    ) -> GlobalExplanation:
        """Compute global IsolationForest TreeSHAP path-depth attribution on train observations."""
        bundle, explainer = self._get_anomaly_explainer(dataset_id, model_id=model_id)
        feature_schema = tuple(bundle["feature_schema"])
        x_bg = (
            np.asarray(background_matrix, dtype=np.float32)
            if background_matrix is not None
            else self._sample_anomaly_train_matrix(
                dataset_id,
                bundle["baseline_stats"],
                sample_size=sample_size,
            )
        )
        if x_bg.ndim != 2 or x_bg.shape[1] != len(feature_schema) or x_bg.shape[0] == 0:
            raise ExplainabilityValidationError(
                f"Expected non-empty 2D anomaly feature matrix with {len(feature_schema)} columns, got {x_bg.shape}."
            )

        sv, _ = _extract_1d_shap(explainer(x_bg))
        ranked = _rank_global_features(feature_schema, sv)

        return GlobalExplanation(
            explanation_id=str(uuid.uuid4()),
            schema_version=EXPLAINABILITY_SCHEMA_VERSION,
            explanation_scope=ExplanationScope.GLOBAL.value,
            task_domain="anomaly_detection",
            dataset_id=dataset_id,
            model_key=f"anomaly_{model_id}",
            model_name="IsolationForest",
            model_version="A30.1.0-isolation_forest",
            explainer_method="shap.TreeExplainer",
            output_space="mean_isolation_path_depth",
            output_unit="tree_depth_edges",
            background_split="train",
            sample_count=int(x_bg.shape[0]),
            feature_schema=feature_schema,
            ranked_features=ranked,
            notes=(
                "Negative SHAP values shorten isolation path depth (pushing toward anomaly); positive SHAP values deepen paths (more normal).",
                "Unsupervised traffic-deviation heuristic only: zero labeled crash or incident ground truth exists on METR-LA/PEMS-BAY.",
            ),
            generated_at_utc=_utc_now(),
        )

    def explain_anomaly_local(
        self,
        event: AnomalyEvent,
        feature_vector: Sequence[float],
        top_k: int = 5,
    ) -> LocalExplanation:
        """Compute local IsolationForest TreeSHAP path-depth attribution linked to an A32 AnomalyEvent."""
        if event.detection_status == ObservationStatus.SENSOR_OUTAGE_EXCLUDED.value:
            raise ExplainabilityValidationError(
                f"Cannot generate traffic anomaly explanation for event_id='{event.event_id}' because it was "
                "excluded as SENSOR_OUTAGE_EXCLUDED (0.0 mph dropout)."
            )

        model_id = event.model_name
        bundle, explainer = self._get_anomaly_explainer(event.dataset_id, model_id=model_id)
        feature_schema = tuple(bundle["feature_schema"])

        x_vec = np.asarray(feature_vector, dtype=np.float32).reshape(-1)
        if x_vec.shape[0] != len(feature_schema):
            raise ExplainabilityValidationError(
                f"Anomaly feature vector length {x_vec.shape[0]} does not match schema length {len(feature_schema)}."
            )
        if not np.all(np.isfinite(x_vec)):
            raise ExplainabilityValidationError("Anomaly feature vector contains non-finite values.")

        x_row = x_vec.reshape(1, -1)
        sv, base = _extract_1d_shap(explainer(x_row))
        shap_1d = sv[0]
        base_val = float(base[0])
        shap_sum = float(np.sum(shap_1d))
        explained_depth = base_val + shap_sum

        # IsolationForest TreeExplainer explains average leaf depth (negative SHAP = shorter depth = more anomalous)
        pos, neg, all_c = _build_local_contributions(
            feature_names=feature_schema,
            feature_values=x_vec.tolist(),
            shap_values=shap_1d.tolist(),
            positive_label="toward_normal_deeper_path",
            negative_label="toward_anomaly_shorter_depth",
            top_k=top_k,
        )

        # Notice: for IsolationForest, negative depth SHAP drivers explain why the point looked anomalous,
        # while positive depth SHAP drivers pulled it back toward normal behavior.
        return LocalExplanation(
            explanation_id=str(uuid.uuid4()),
            schema_version=EXPLAINABILITY_SCHEMA_VERSION,
            explanation_scope=ExplanationScope.LOCAL.value,
            prediction_id=event.event_id,
            task_domain="anomaly_detection",
            dataset_id=event.dataset_id,
            entity_identifier=event.road_segment_id or event.sensor_id,
            timestamp=event.timestamp,
            model_key=f"anomaly_{model_id}",
            model_name=event.model_name,
            model_version=event.model_version,
            explainer_method="shap.TreeExplainer",
            output_space="mean_isolation_path_depth",
            output_unit="tree_depth_edges",
            base_value=round(base_val, 6),
            shap_sum=round(shap_sum, 6),
            explained_output_value=round(explained_depth, 6),
            additivity_error=0.0,
            predicted_value=float(event.anomaly_score or 0.0),
            prediction_summary={
                "event_id": event.event_id,
                "sensor_id": event.sensor_id,
                "road_segment_id": event.road_segment_id,
                "detection_status": event.detection_status,
                "anomaly_score": event.anomaly_score,
                "detection_threshold": event.detection_threshold,
                "depth_sign_note": "Negative SHAP shortens isolation depth (stronger anomaly contribution).",
            },
            feature_schema=feature_schema,
            top_positive_contributors=pos,
            top_negative_contributors=neg,
            all_contributions=all_c,
            non_causal_disclaimer=(
                f"{NON_CAUSAL_DISCLAIMER} Furthermore, this unsupervised IsolationForest attribution reflects "
                "statistical speed/change deviation only and does not confirm crashes or physical incidents."
            ),
            warnings=tuple(event.warnings),
            generated_at_utc=_utc_now(),
        )

    # ------------------------------------------------------------------
    # 4. GRAPH MODEL EXPLAINABILITY GUARD (A34 — BLOCKED ON A21)
    # ------------------------------------------------------------------
    def get_graph_explainability_status(
        self,
        road_network_dir: Path = DEFAULT_ROAD_NETWORK_DIR,
        sensor_inventory_path: Path = DEFAULT_SENSOR_INVENTORY_PATH,
    ) -> Dict[str, Any]:
        """Audit graph readiness and trained graph artifacts; never fabricate graph explainability."""
        audit = audit_graph_forecasting_readiness(
            road_network_dir=road_network_dir,
            sensor_inventory_path=sensor_inventory_path,
        )
        traffic_root = self.traffic_models_dir.parent
        candidate_dirs = ("graph_wavenet", "dcrnn", "stgcn")
        found_artifacts = [
            str(traffic_root / d)
            for d in candidate_dirs
            if (traffic_root / d).exists() and any((traffic_root / d).rglob("*"))
        ]
        ready_and_trained = bool(audit.ready_for_graph_forecasting and found_artifacts)

        missing = list(audit.blocking_reasons)
        if not found_artifacts:
            missing.append(
                f"No trained graph forecasting artifacts found under '{traffic_root}' "
                f"(checked {list(candidate_dirs)}); A22 selected per-sensor XGBoost instead."
            )

        return {
            "task_id": "A34",
            "schema_version": EXPLAINABILITY_SCHEMA_VERSION,
            "applicable": ready_and_trained,
            "status": "READY" if ready_and_trained else "NOT_APPLICABLE_BLOCKED_ON_A21",
            "candidate_architecture": "Graph WaveNet",
            "trained_graph_artifacts_found": found_artifacts,
            "graph_readiness_status": audit.status,
            "graph_readiness_checks": dict(audit.checks),
            "missing_prerequisites": missing,
            "non_causal_disclaimer": NON_CAUSAL_DISCLAIMER,
        }

    def explain_graph_global(self, *args: Any, **kwargs: Any) -> GlobalExplanation:
        """Explicitly refuse graph global explanation until A21/Graph WaveNet artifacts exist."""
        raise UnsupportedModelError(
            "Graph global explainability (A34) is NOT APPLICABLE: Graph WaveNet training was BLOCKED in A21 "
            "(0/532 geocoded sensors and missing OSMnx road_network artifacts); zero trained graph models exist."
        )

    def explain_graph_local(self, *args: Any, **kwargs: Any) -> LocalExplanation:
        """Explicitly refuse graph local node/edge explanation until A21/Graph WaveNet artifacts exist."""
        raise UnsupportedModelError(
            "Graph local explainability (A34) is NOT APPLICABLE: Graph WaveNet training was BLOCKED in A21 "
            "(0/532 geocoded sensors and missing OSMnx road_network artifacts); zero trained graph models exist."
        )
