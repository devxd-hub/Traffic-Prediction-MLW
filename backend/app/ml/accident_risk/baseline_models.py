"""Baseline accident risk models, training, artifact persistence, and inference (A26).

Strictly separates model training/inference from evaluation logic, prevents data
leakage across splits, addresses class imbalance solely from training split counts,
and saves serialized artifacts outside source directories.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
import xgboost as xgb

from .config import (
    AccidentRiskConfig,
    EXCLUDED_LEAKAGE_COLUMNS,
    PROJECT_ROOT,
    TARGET_COLUMN,
)
from .prepare_risk_data import score_to_risk_tier

logger = logging.getLogger("roadguard.accident_risk.baseline_models")

DEFAULT_RISK_MODELS_DIR = PROJECT_ROOT / "models" / "accident_risk" / "baseline"
MODEL_ARTIFACT_VERSION = "A26.1.0"


@dataclass(frozen=True)
class AccidentRiskBaselineConfig:
    """Reproducible baseline hyperparameters (intentionally shallow / regularized)."""

    random_state: int = 42
    models_dir: Path = DEFAULT_RISK_MODELS_DIR
    logreg_c: float = 1.0
    logreg_max_iter: int = 1000
    rf_n_estimators: int = 200
    rf_max_depth: int = 6
    rf_min_samples_leaf: int = 5
    xgb_n_estimators: int = 100
    xgb_max_depth: int = 3
    xgb_learning_rate: float = 0.05
    xgb_subsample: float = 0.85
    xgb_colsample_bytree: float = 0.85
    xgb_reg_lambda: float = 2.0

    def __post_init__(self) -> None:
        if self.logreg_c <= 0.0 or self.logreg_max_iter <= 0:
            raise ValueError("logreg_c and logreg_max_iter must be > 0.")
        if self.rf_n_estimators <= 0 or self.rf_max_depth <= 0:
            raise ValueError("rf_n_estimators and rf_max_depth must be > 0.")
        if self.xgb_n_estimators <= 0 or self.xgb_max_depth <= 0 or self.xgb_learning_rate <= 0.0:
            raise ValueError("xgb hyperparameters must be positive.")
        object.__setattr__(self, "models_dir", Path(self.models_dir))


@dataclass(frozen=True)
class RiskModelPrediction:
    """Structured prediction contract emitted by every A26 baseline model."""

    record_id: Optional[str]
    predicted_class: int
    predicted_probability: float
    relative_risk_tier: str
    model_identifier: str
    model_version: str
    feature_schema: Tuple[str, ...]
    training_dataset_reference: str
    training_configuration: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TrainedRiskModelBundle:
    """Container holding a trained baseline estimator and its verified provenance."""

    model_identifier: str
    model_version: str
    estimator: Any
    feature_schema: Tuple[str, ...]
    target_column: str
    training_dataset_reference: str
    training_configuration: Dict[str, Any]
    artifact_path: Path
    trained_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


def load_validated_risk_splits(
    cfg: Optional[AccidentRiskConfig] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str], Dict[str, Any]]:
    """Load A25 prepared splits and enforce schema, leakage, null, and duplicate checks."""
    config = cfg or AccidentRiskConfig()
    splits_dir = config.processed_dir / "splits"
    feat_schema_path = config.processed_dir / "schemas" / "feature_schema.json"
    targ_schema_path = config.processed_dir / "schemas" / "target_schema.json"
    prep_meta_path = config.processed_dir / "preprocessing_metadata.json"

    for p in (
        splits_dir / "train.parquet",
        splits_dir / "val.parquet",
        splits_dir / "test.parquet",
        feat_schema_path,
        targ_schema_path,
        prep_meta_path,
    ):
        if not p.exists():
            raise FileNotFoundError(
                f"Required A25 prepared artifact missing at '{p}'. Run A25 prepare_data first."
            )

    feature_schema = json.loads(feat_schema_path.read_text(encoding="utf-8"))
    target_schema = json.loads(targ_schema_path.read_text(encoding="utf-8"))
    prep_meta = json.loads(prep_meta_path.read_text(encoding="utf-8"))

    feature_cols: List[str] = list(feature_schema["model_ready_feature_columns"])
    if not feature_cols:
        raise ValueError("feature_schema contains no model-ready feature columns.")

    leaked = [c for c in feature_cols if c in EXCLUDED_LEAKAGE_COLUMNS]
    if leaked:
        raise ValueError(f"Target leakage detected in feature schema: {leaked}")

    train_df = pd.read_parquet(splits_dir / "train.parquet")
    val_df = pd.read_parquet(splits_dir / "val.parquet")
    test_df = pd.read_parquet(splits_dir / "test.parquet")

    for name, df in (("train", train_df), ("val", val_df), ("test", test_df)):
        if TARGET_COLUMN not in df.columns:
            raise KeyError(f"Target column '{TARGET_COLUMN}' missing from '{name}' split.")
        missing_cols = [c for c in feature_cols if c not in df.columns]
        if missing_cols:
            raise KeyError(f"Missing required feature columns in '{name}' split: {missing_cols}")
        if int(df[feature_cols + [TARGET_COLUMN]].isna().sum().sum()) > 0:
            raise ValueError(f"Unexpected NaN values present in '{name}' split.")
        n_pos = int((df[TARGET_COLUMN] == 1).sum())
        n_neg = int((df[TARGET_COLUMN] == 0).sum())
        if n_pos == 0 or n_neg == 0:
            raise ValueError(f"Split '{name}' must contain both classes (pos={n_pos}, neg={n_neg}).")

    # Verify zero record overlap across splits
    if "record_id" in train_df.columns:
        tr_ids = set(train_df["record_id"])
        va_ids = set(val_df["record_id"])
        te_ids = set(test_df["record_id"])
        if not (tr_ids.isdisjoint(va_ids) and tr_ids.isdisjoint(te_ids) and va_ids.isdisjoint(te_ids)):
            raise ValueError("Data leakage detected: record_id overlap across splits.")

    data_audit = {
        "feature_count": len(feature_cols),
        "target_column": target_schema["target_column"],
        "preprocessing_version": prep_meta.get("version"),
        "splits": {
            s_name: {
                "rows": int(len(df)),
                "positive_1": int((df[TARGET_COLUMN] == 1).sum()),
                "negative_0": int((df[TARGET_COLUMN] == 0).sum()),
            }
            for s_name, df in (("train", train_df), ("val", val_df), ("test", test_df))
        },
    }
    return train_df, val_df, test_df, feature_cols, data_audit


def extract_feature_matrix(
    df: pd.DataFrame, feature_schema: Sequence[str]
) -> np.ndarray:
    """Validate exact feature presence and order, returning (N, F) float64 array."""
    expected = list(feature_schema)
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Input dataframe missing required features: {missing}")
    x = df[expected].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(x)):
        raise ValueError("Input feature matrix contains NaN or infinite values.")
    return x


def _save_bundle(bundle: TrainedRiskModelBundle) -> Path:
    model_dir = bundle.artifact_path.parent
    model_dir.mkdir(parents=True, exist_ok=True)

    if bundle.model_identifier == "xgboost":
        bundle.estimator.save_model(bundle.artifact_path)
    else:
        joblib.dump(bundle.estimator, bundle.artifact_path)

    meta_path = model_dir / "model_metadata.json"
    meta_payload = {
        "model_identifier": bundle.model_identifier,
        "model_version": bundle.model_version,
        "target_column": bundle.target_column,
        "training_dataset_reference": bundle.training_dataset_reference,
        "training_configuration": bundle.training_configuration,
        "feature_schema": list(bundle.feature_schema),
        "feature_count": len(bundle.feature_schema),
        "artifact_path": str(bundle.artifact_path),
        "trained_at_utc": bundle.trained_at_utc,
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
    return bundle.artifact_path


def load_trained_risk_model(
    model_identifier: str,
    models_dir: Path = DEFAULT_RISK_MODELS_DIR,
) -> TrainedRiskModelBundle:
    """Load a persisted A26 baseline model and its frozen feature/config metadata."""
    model_dir = Path(models_dir) / model_identifier
    meta_path = model_dir / "model_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found for model '{model_identifier}' at '{meta_path}'."
        )
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    art_path = Path(meta["artifact_path"])
    if not art_path.exists():
        art_path = model_dir / art_path.name
    if not art_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found for '{model_identifier}' at '{art_path}'."
        )

    if model_identifier == "xgboost":
        estimator = xgb.XGBClassifier()
        estimator.load_model(art_path)
    else:
        estimator = joblib.load(art_path)

    return TrainedRiskModelBundle(
        model_identifier=meta["model_identifier"],
        model_version=meta["model_version"],
        estimator=estimator,
        feature_schema=tuple(meta["feature_schema"]),
        target_column=meta["target_column"],
        training_dataset_reference=meta["training_dataset_reference"],
        training_configuration=meta["training_configuration"],
        artifact_path=art_path,
        trained_at_utc=meta.get("trained_at_utc", ""),
    )


def predict_risk_with_bundle(
    bundle: TrainedRiskModelBundle,
    features_df: pd.DataFrame,
    thresholds: Optional[Mapping[str, float]] = None,
) -> List[RiskModelPrediction]:
    """Run batch inference producing class, relative score in [0,1], and provenance."""
    x = extract_feature_matrix(features_df, bundle.feature_schema)
    probs = bundle.estimator.predict_proba(x)[:, 1].astype(np.float64)
    classes = (probs >= 0.5).astype(np.int64)

    record_ids = (
        features_df["record_id"].astype(str).tolist()
        if "record_id" in features_df.columns
        else [None] * len(features_df)
    )
    th_dict = dict(thresholds) if thresholds else None

    outputs: List[RiskModelPrediction] = []
    for rec_id, cls_val, prob_val in zip(record_ids, classes, probs):
        p_rounded = round(float(prob_val), 6)
        outputs.append(
            RiskModelPrediction(
                record_id=rec_id,
                predicted_class=int(cls_val),
                predicted_probability=p_rounded,
                relative_risk_tier=score_to_risk_tier(p_rounded, th_dict),
                model_identifier=bundle.model_identifier,
                model_version=bundle.model_version,
                feature_schema=bundle.feature_schema,
                training_dataset_reference=bundle.training_dataset_reference,
                training_configuration=bundle.training_configuration,
            )
        )
    return outputs


def train_baseline_models(
    risk_cfg: Optional[AccidentRiskConfig] = None,
    model_cfg: Optional[AccidentRiskBaselineConfig] = None,
    save_artifacts: bool = True,
) -> Tuple[Dict[str, TrainedRiskModelBundle], Dict[str, Any]]:
    """Train Logistic Regression, Random Forest, and constrained XGBoost baselines."""
    r_cfg = risk_cfg or AccidentRiskConfig()
    m_cfg = model_cfg or AccidentRiskBaselineConfig()

    train_df, _, _, feature_cols, data_audit = load_validated_risk_splits(r_cfg)
    x_train = extract_feature_matrix(train_df, feature_cols)
    y_train = train_df[TARGET_COLUMN].to_numpy(dtype=np.int64)

    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    scale_pos_weight = round(float(n_neg / n_pos), 4)
    train_ref = str(r_cfg.processed_dir / "splits" / "train.parquet")

    bundles: Dict[str, TrainedRiskModelBundle] = {}

    # 1. Logistic Regression (Primary interpretable linear baseline)
    logreg = LogisticRegression(
        C=m_cfg.logreg_c,
        max_iter=m_cfg.logreg_max_iter,
        class_weight="balanced",
        solver="lbfgs",
        random_state=m_cfg.random_state,
    )
    logreg.fit(x_train, y_train)
    bundles["logistic_regression"] = TrainedRiskModelBundle(
        model_identifier="logistic_regression",
        model_version=f"{MODEL_ARTIFACT_VERSION}-logreg",
        estimator=logreg,
        feature_schema=tuple(feature_cols),
        target_column=TARGET_COLUMN,
        training_dataset_reference=train_ref,
        training_configuration={
            "algorithm": "sklearn.linear_model.LogisticRegression",
            "C": m_cfg.logreg_c,
            "max_iter": m_cfg.logreg_max_iter,
            "class_weight": "balanced",
            "solver": "lbfgs",
            "random_state": m_cfg.random_state,
            "train_rows": int(len(y_train)),
        },
        artifact_path=m_cfg.models_dir / "logistic_regression" / "model.joblib",
    )

    # 2. Random Forest (Depth-regularized non-linear tree ensemble baseline)
    rf = RandomForestClassifier(
        n_estimators=m_cfg.rf_n_estimators,
        max_depth=m_cfg.rf_max_depth,
        min_samples_leaf=m_cfg.rf_min_samples_leaf,
        class_weight="balanced",
        random_state=m_cfg.random_state,
        n_jobs=-1,
    )
    rf.fit(x_train, y_train)
    bundles["random_forest"] = TrainedRiskModelBundle(
        model_identifier="random_forest",
        model_version=f"{MODEL_ARTIFACT_VERSION}-rf",
        estimator=rf,
        feature_schema=tuple(feature_cols),
        target_column=TARGET_COLUMN,
        training_dataset_reference=train_ref,
        training_configuration={
            "algorithm": "sklearn.ensemble.RandomForestClassifier",
            "n_estimators": m_cfg.rf_n_estimators,
            "max_depth": m_cfg.rf_max_depth,
            "min_samples_leaf": m_cfg.rf_min_samples_leaf,
            "class_weight": "balanced",
            "random_state": m_cfg.random_state,
            "train_rows": int(len(y_train)),
        },
        artifact_path=m_cfg.models_dir / "random_forest" / "model.joblib",
    )

    # 3. Constrained Shallow XGBoost (Gradient-boosted baseline using existing xgboost dep)
    xgb_clf = xgb.XGBClassifier(
        n_estimators=m_cfg.xgb_n_estimators,
        max_depth=m_cfg.xgb_max_depth,
        learning_rate=m_cfg.xgb_learning_rate,
        subsample=m_cfg.xgb_subsample,
        colsample_bytree=m_cfg.xgb_colsample_bytree,
        reg_lambda=m_cfg.xgb_reg_lambda,
        scale_pos_weight=scale_pos_weight,
        random_state=m_cfg.random_state,
        eval_metric="logloss",
        n_jobs=1,
    )
    xgb_clf.fit(x_train, y_train)
    bundles["xgboost"] = TrainedRiskModelBundle(
        model_identifier="xgboost",
        model_version=f"{MODEL_ARTIFACT_VERSION}-xgb",
        estimator=xgb_clf,
        feature_schema=tuple(feature_cols),
        target_column=TARGET_COLUMN,
        training_dataset_reference=train_ref,
        training_configuration={
            "algorithm": "xgboost.XGBClassifier",
            "xgboost_version": xgb.__version__,
            "n_estimators": m_cfg.xgb_n_estimators,
            "max_depth": m_cfg.xgb_max_depth,
            "learning_rate": m_cfg.xgb_learning_rate,
            "subsample": m_cfg.xgb_subsample,
            "colsample_bytree": m_cfg.xgb_colsample_bytree,
            "reg_lambda": m_cfg.xgb_reg_lambda,
            "scale_pos_weight": scale_pos_weight,
            "random_state": m_cfg.random_state,
            "train_rows": int(len(y_train)),
        },
        artifact_path=m_cfg.models_dir / "xgboost" / "model.ubj",
    )

    if save_artifacts:
        for bundle in bundles.values():
            _save_bundle(bundle)
        logger.info(
            "Saved %d A26 baseline model bundles to '%s'.",
            len(bundles),
            m_cfg.models_dir,
        )

    return bundles, data_audit


def extract_model_feature_importance(
    bundle: TrainedRiskModelBundle,
    val_df: pd.DataFrame,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Extract linear coefficients (LogReg) or tree + validation permutation importances."""
    features = list(bundle.feature_schema)
    x_val = extract_feature_matrix(val_df, features)
    y_val = val_df[bundle.target_column].to_numpy(dtype=np.int64)

    perm = permutation_importance(
        bundle.estimator,
        x_val,
        y_val,
        scoring="roc_auc",
        n_repeats=15,
        random_state=random_state,
        n_jobs=1,
    )
    perm_means = perm.importances_mean
    perm_stds = perm.importances_std

    if bundle.model_identifier == "logistic_regression":
        coefs = bundle.estimator.coef_.ravel()
        rows: List[Dict[str, Any]] = []
        for idx, fname in enumerate(features):
            c_val = float(coefs[idx])
            rows.append(
                {
                    "feature": fname,
                    "coefficient": round(c_val, 6),
                    "abs_coefficient": round(abs(c_val), 6),
                    "odds_ratio": round(float(np.exp(np.clip(c_val, -10.0, 10.0))), 6),
                    "direction": "higher_risk_association" if c_val > 0 else "lower_risk_association",
                    "val_perm_roc_auc_drop": round(float(perm_means[idx]), 6),
                    "val_perm_std": round(float(perm_stds[idx]), 6),
                }
            )
        rows.sort(key=lambda r: r["abs_coefficient"], reverse=True)
        return {
            "model_identifier": bundle.model_identifier,
            "method": "Standardized Log-Odds Coefficients (with L2 penalty & balanced class weights) + Validation Permutation ROC-AUC Importance",
            "intercept": round(float(bundle.estimator.intercept_[0]), 6),
            "interpretation_note": (
                "Positive coefficients indicate higher predicted log-odds relative to reference baseline "
                "within the training distribution conditioned on other covariates. Association only — NOT proof of causation."
            ),
            "top_features": rows[:15],
            "all_features": rows,
        }

    raw_imp = getattr(bundle.estimator, "feature_importances_", None)
    imp_arr = np.asarray(raw_imp, dtype=np.float64) if raw_imp is not None else np.zeros(len(features))
    rows = []
    for idx, fname in enumerate(features):
        rows.append(
            {
                "feature": fname,
                "intrinsic_importance": round(float(imp_arr[idx]), 6),
                "val_perm_roc_auc_drop": round(float(perm_means[idx]), 6),
                "val_perm_std": round(float(perm_stds[idx]), 6),
            }
        )
    rows.sort(key=lambda r: r["intrinsic_importance"], reverse=True)
    return {
        "model_identifier": bundle.model_identifier,
        "method": "Tree Impurity/Gain Importance + Validation Permutation ROC-AUC Importance",
        "interpretation_note": (
            "Measures predictive split reliance inside this tabular dataset. Does NOT establish causal accident mechanisms."
        ),
        "top_features": rows[:15],
        "all_features": rows,
    }
