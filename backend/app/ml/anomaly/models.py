"""Traffic anomaly detection models, thresholding, serialization, and evaluation helpers (A30)."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import json
import logging
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from backend.app.ml.traffic.forecasting_config import DatasetForecastSpec, ForecastingConfig, PROJECT_ROOT
from backend.app.ml.traffic.forecasting_data import DatasetPanel, SplitBoundaries
from .features import (
    ANOMALY_FEATURE_NAMES,
    AnomalyBaselineStats,
    apply_disruption_persistence,
    build_anomaly_feature_slice,
    fit_anomaly_baseline_stats,
)

logger = logging.getLogger("roadguard.anomaly.models")

DEFAULT_ANOMALY_MODELS_DIR = PROJECT_ROOT / "models" / "anomaly"


def _import_tf() -> Any:
    if "KERAS_HOME" not in os.environ:
        keras_dir = Path(tempfile.gettempdir()) / "roadguard_keras"
        keras_dir.mkdir(parents=True, exist_ok=True)
        os.environ["KERAS_HOME"] = str(keras_dir)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf  # type: ignore import-not-found

    return tf


@dataclass(frozen=True)
class AnomalyModelConfig:
    """Reproducible configurations for A30 traffic anomaly detectors."""

    random_state: int = 42
    threshold_quantile: float = 0.99  # 99th percentile on train valid observations
    max_train_samples: int = 150_000
    iso_n_estimators: int = 100
    iso_max_samples: int = 256
    lof_n_neighbors: int = 20
    lof_train_samples: int = 10_000
    lof_eval_max_samples: int = 100_000
    ae_hidden_dim: int = 16
    ae_bottleneck_dim: int = 4
    ae_epochs: int = 8
    ae_batch_size: int = 1024
    ae_learning_rate: float = 1e-3
    disruption_persistence_steps: int = 3
    models_dir: Path = DEFAULT_ANOMALY_MODELS_DIR

    def __post_init__(self) -> None:
        if not (0.50 < self.threshold_quantile < 1.0):
            raise ValueError("threshold_quantile must be in (0.50, 1.0).")
        if self.max_train_samples <= 0 or self.lof_train_samples <= 0:
            raise ValueError("Sample counts must be > 0.")
        object.__setattr__(self, "models_dir", Path(self.models_dir))


def _strided_subsample(arr: np.ndarray, max_samples: Optional[int]) -> np.ndarray:
    if max_samples is None or len(arr) <= max_samples:
        return arr
    idx = np.linspace(0, len(arr) - 1, num=max_samples, dtype=np.int64)
    return arr[idx]


def score_observations_with_model(
    model_id: str,
    estimator: Any,
    x_flat: np.ndarray,
    batch_size: int = 8192,
) -> np.ndarray:
    """Compute non-negative/monotonic anomaly score (higher = more anomalous)."""
    if model_id in ("isolation_forest", "local_outlier_factor"):
        out = np.empty(len(x_flat), dtype=np.float64)
        chunk = max(batch_size * 4, 32768)
        for i in range(0, len(x_flat), chunk):
            out[i : i + chunk] = -estimator.score_samples(x_flat[i : i + chunk])
        return out
    if model_id == "autoencoder":
        x_hat = estimator.predict(x_flat, batch_size=batch_size, verbose=0)
        return np.mean((x_flat.astype(np.float64) - x_hat.astype(np.float64)) ** 2, axis=1)
    if model_id == "conditional_z_baseline":
        # Feature indices 1 (clean_speed_change_z), 2 (local_rolling_zscore_z), 3 (conditional_hour_zscore_z)
        # Focus heavily on unusual slowdowns / abrupt negative changes
        neg_cond = np.maximum(0.0, -x_flat[:, 3].astype(np.float64))
        abs_drop = np.maximum(0.0, -x_flat[:, 1].astype(np.float64))
        neg_local = np.maximum(0.0, -x_flat[:, 2].astype(np.float64))
        return np.maximum.reduce([neg_cond, 0.8 * neg_local, 0.8 * abs_drop])
    raise ValueError(f"Unsupported anomaly model_id '{model_id}'.")


def _build_dense_autoencoder(num_features: int, cfg: AnomalyModelConfig) -> Any:
    tf = _import_tf()
    tf.keras.utils.set_random_seed(cfg.random_state)
    inp = tf.keras.Input(shape=(num_features,), name="anomaly_features")
    h1 = tf.keras.layers.Dense(cfg.ae_hidden_dim, activation="relu")(inp)
    btl = tf.keras.layers.Dense(cfg.ae_bottleneck_dim, activation="relu")(h1)
    h2 = tf.keras.layers.Dense(cfg.ae_hidden_dim, activation="relu")(btl)
    out = tf.keras.layers.Dense(num_features, activation="linear")(h2)
    model = tf.keras.Model(inputs=inp, outputs=out, name="dense_traffic_autoencoder")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.ae_learning_rate),
        loss="mse",
    )
    return model


def _summarize_behavior_on_regimes(
    raw_speed_flat: np.ndarray,
    clean_change_flat: np.ndarray,
    is_rush_flat: np.ndarray,
    cond_z_flat: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """Inspect anomaly flag rates across interpretable traffic regimes (unlabeled evaluation)."""
    flagged = scores >= threshold

    def _stats(mask: np.ndarray) -> Dict[str, Any]:
        cnt = int(mask.sum())
        if cnt == 0:
            return {"count": 0, "flagged_count": 0, "flag_rate_pct": None, "mean_score": None}
        return {
            "count": cnt,
            "flagged_count": int(flagged[mask].sum()),
            "flag_rate_pct": round(float(flagged[mask].mean() * 100.0), 3),
            "mean_score": round(float(np.mean(scores[mask])), 4),
            "p95_score": round(float(np.percentile(scores[mask], 95)), 4),
        }

    free_flow = (raw_speed_flat >= 55.0) & (np.abs(clean_change_flat) < 3.0)
    expected_rush = (is_rush_flat == 1) & (cond_z_flat > -1.0)
    abrupt_drop = (clean_change_flat <= -10.0) | (cond_z_flat <= -3.0)
    low_speed = raw_speed_flat < 25.0

    return {
        "overall": _stats(np.ones(len(scores), dtype=bool)),
        "free_flow_steady": _stats(free_flow),
        "expected_rush_hour": _stats(expected_rush),
        "abrupt_drop_or_3sigma_slowdown": _stats(abrupt_drop),
        "severe_low_speed_lt_25mph": _stats(low_speed),
    }


def load_anomaly_model_bundle(
    dataset_id: str,
    model_id: str,
    models_dir: Path = DEFAULT_ANOMALY_MODELS_DIR,
) -> Dict[str, Any]:
    """Load saved detector estimator, train threshold config, and baseline stats."""
    ds_dir = Path(models_dir) / dataset_id
    m_dir = ds_dir / model_id
    stats = AnomalyBaselineStats.from_npz(str(ds_dir / "baseline_stats.npz"))
    thresh_cfg = json.loads((m_dir / "threshold_config.json").read_text(encoding="utf-8"))
    model_cfg = json.loads((m_dir / "model_config.json").read_text(encoding="utf-8"))
    if model_id == "autoencoder":
        tf = _import_tf()
        estimator = tf.keras.models.load_model(m_dir / "model.keras")
    elif model_id in ("isolation_forest", "local_outlier_factor"):
        estimator = joblib.load(m_dir / "model.joblib")
    else:
        estimator = None

    return {
        "dataset_id": dataset_id,
        "model_id": model_id,
        "estimator": estimator,
        "baseline_stats": stats,
        "threshold_config": thresh_cfg,
        "model_config": model_cfg,
    }


def train_and_evaluate_anomaly_for_dataset(
    panel: DatasetPanel,
    splits: SplitBoundaries,
    spec: DatasetForecastSpec,
    anomaly_cfg: AnomalyModelConfig,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Fit statistical baseline, Isolation Forest, LOF (novelty), and Dense Autoencoder cleanly."""
    np.random.seed(anomaly_cfg.random_state)

    stats = fit_anomaly_baseline_stats(
        panel,
        train_end=splits.train_end,
        expected_interval_minutes=spec.sampling_interval_minutes,
        zero_is_outage=spec.zero_is_missing,
    )

    x_tr_3d, mask_tr, _ = build_anomaly_feature_slice(
        panel, 0, splits.train_end, stats, spec.sampling_interval_minutes, spec.zero_is_missing
    )
    x_va_3d, mask_va, _ = build_anomaly_feature_slice(
        panel, splits.train_end, splits.val_end, stats, spec.sampling_interval_minutes, spec.zero_is_missing
    )
    x_te_3d, mask_te, clean_trans_te = build_anomaly_feature_slice(
        panel, splits.val_end, splits.total_timestamps, stats, spec.sampling_interval_minutes, spec.zero_is_missing
    )

    # Extract clean valid non-outage vectors strictly preserving split isolation
    x_tr_all = x_tr_3d[mask_tr]
    x_va_all = x_va_3d[mask_va]
    x_te_all = x_te_3d[mask_te]

    x_tr_sub = _strided_subsample(x_tr_all, anomaly_cfg.max_train_samples)
    x_tr_lof = _strided_subsample(x_tr_all, anomaly_cfg.lof_train_samples)

    # Raw regime signals for test-set qualitative evaluation (non-outage observations only)
    speed_mat = panel.data[:, :, panel.speed_index]
    te_speed_raw = speed_mat[splits.val_end :][mask_te].astype(np.float64)
    # Unscaled clean_speed_change and conditional_hour_zscore from standardized slots 1 & 3
    te_clean_chg = (x_te_all[:, 1] * stats.raw_stds[1]) + stats.raw_means[1]
    te_cond_z = (x_te_all[:, 3] * stats.raw_stds[3]) + stats.raw_means[3]
    te_rush = x_te_all[:, 9]

    # Build LOF subsampled evaluation slice when test/val exceed lof_eval_max_samples
    te_lof_idx = np.linspace(
        0,
        len(x_te_all) - 1,
        num=min(len(x_te_all), anomaly_cfg.lof_eval_max_samples),
        dtype=np.int64,
    )

    ds_dir = anomaly_cfg.models_dir / panel.dataset_id
    if save_artifacts:
        ds_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ds_dir / "baseline_stats.npz", **stats.to_npz_dict())
        (ds_dir / "feature_schema.json").write_text(
            json.dumps(list(ANOMALY_FEATURE_NAMES), indent=2), encoding="utf-8"
        )

    models_out: Dict[str, Any] = {}
    summary_rows: List[Dict[str, Any]] = []
    score_samples_for_plot: Dict[str, np.ndarray] = {}

    # 1. Conditional Robust Z-Score Reference Baseline
    t0 = time.perf_counter()
    s_tr_base = score_observations_with_model("conditional_z_baseline", None, x_tr_sub)
    th_base = float(np.quantile(s_tr_base, anomaly_cfg.threshold_quantile))
    fit_sec_base = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    s_va_base = score_observations_with_model("conditional_z_baseline", None, x_va_all)
    s_te_base = score_observations_with_model("conditional_z_baseline", None, x_te_all)
    infer_sec_base = round(time.perf_counter() - t0, 4)

    base_2d = np.zeros_like(mask_te, dtype=bool)
    base_2d[mask_te] = s_te_base >= th_base
    disr_base, _ = apply_disruption_persistence(
        base_2d,
        mask_te,
        panel.timestamps[splits.val_end :],
        persistence_steps=anomaly_cfg.disruption_persistence_steps,
        expected_interval_minutes=spec.sampling_interval_minutes,
    )

    models_out["conditional_z_baseline"] = {
        "train_time_sec": fit_sec_base,
        "val_plus_test_infer_sec": infer_sec_base,
        "evaluated_test_samples": int(len(s_te_base)),
        "threshold": round(th_base, 6),
        "threshold_method": f"train_quantile_{anomaly_cfg.threshold_quantile}",
        "val_flag_rate_pct": round(float((s_va_base >= th_base).mean() * 100.0), 3),
        "test_disruption_flags": int(disr_base.sum()),
        "test_regimes": _summarize_behavior_on_regimes(
            te_speed_raw, te_clean_chg, te_rush, te_cond_z, s_te_base, th_base
        ),
    }
    score_samples_for_plot["conditional_z_baseline"] = s_te_base[te_lof_idx]

    # 2. Isolation Forest
    t0 = time.perf_counter()
    iso = IsolationForest(
        n_estimators=anomaly_cfg.iso_n_estimators,
        max_samples=anomaly_cfg.iso_max_samples,
        contamination=round(1.0 - anomaly_cfg.threshold_quantile, 4),
        random_state=anomaly_cfg.random_state,
        n_jobs=-1,
    )
    iso.fit(x_tr_sub)
    s_tr_iso = score_observations_with_model("isolation_forest", iso, x_tr_sub)
    th_iso = float(np.quantile(s_tr_iso, anomaly_cfg.threshold_quantile))
    fit_sec_iso = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    s_va_iso = score_observations_with_model("isolation_forest", iso, x_va_all)
    s_te_iso = score_observations_with_model("isolation_forest", iso, x_te_all)
    infer_sec_iso = round(time.perf_counter() - t0, 4)

    iso_2d = np.zeros_like(mask_te, dtype=bool)
    iso_2d[mask_te] = s_te_iso >= th_iso
    disr_iso, _ = apply_disruption_persistence(
        iso_2d,
        mask_te,
        panel.timestamps[splits.val_end :],
        persistence_steps=anomaly_cfg.disruption_persistence_steps,
        expected_interval_minutes=spec.sampling_interval_minutes,
    )

    iso_dir = ds_dir / "isolation_forest"
    if save_artifacts:
        iso_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(iso, iso_dir / "model.joblib")
        (iso_dir / "threshold_config.json").write_text(
            json.dumps(
                {
                    "score_definition": "Negated sklearn IsolationForest.score_samples (higher = shorter tree path = more anomalous)",
                    "threshold_method": f"Train score quantile {anomaly_cfg.threshold_quantile}",
                    "threshold_value": round(th_iso, 6),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (iso_dir / "model_config.json").write_text(
            json.dumps(
                {
                    "model_id": "isolation_forest",
                    "n_estimators": anomaly_cfg.iso_n_estimators,
                    "max_samples": anomaly_cfg.iso_max_samples,
                    "train_samples_used": int(len(x_tr_sub)),
                    "random_state": anomaly_cfg.random_state,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    models_out["isolation_forest"] = {
        "train_time_sec": fit_sec_iso,
        "val_plus_test_infer_sec": infer_sec_iso,
        "evaluated_test_samples": int(len(s_te_iso)),
        "threshold": round(th_iso, 6),
        "threshold_method": f"train_quantile_{anomaly_cfg.threshold_quantile}",
        "val_flag_rate_pct": round(float((s_va_iso >= th_iso).mean() * 100.0), 3),
        "test_disruption_flags": int(disr_iso.sum()),
        "artifact_mb": round((iso_dir / "model.joblib").stat().st_size / (1024 * 1024), 4)
        if save_artifacts
        else 0.0,
        "test_regimes": _summarize_behavior_on_regimes(
            te_speed_raw, te_clean_chg, te_rush, te_cond_z, s_te_iso, th_iso
        ),
    }
    score_samples_for_plot["isolation_forest"] = s_te_iso[te_lof_idx]

    # 3. Local Outlier Factor (novelty=True on strided core reference set)
    t0 = time.perf_counter()
    lof = LocalOutlierFactor(
        n_neighbors=anomaly_cfg.lof_n_neighbors,
        novelty=True,
        n_jobs=-1,
    )
    lof.fit(x_tr_lof)
    s_tr_lof = score_observations_with_model("local_outlier_factor", lof, x_tr_lof)
    th_lof = float(np.quantile(s_tr_lof, anomaly_cfg.threshold_quantile))
    fit_sec_lof = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    va_lof_sub = _strided_subsample(x_va_all, anomaly_cfg.lof_eval_max_samples)
    s_va_lof = score_observations_with_model("local_outlier_factor", lof, va_lof_sub)
    s_te_lof = score_observations_with_model("local_outlier_factor", lof, x_te_all[te_lof_idx])
    infer_sec_lof = round(time.perf_counter() - t0, 4)

    lof_dir = ds_dir / "local_outlier_factor"
    if save_artifacts:
        lof_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(lof, lof_dir / "model.joblib")
        (lof_dir / "threshold_config.json").write_text(
            json.dumps(
                {
                    "score_definition": "Negated LOF novelty score_samples (higher = sparser local k-NN density = more anomalous)",
                    "threshold_method": f"Train reference quantile {anomaly_cfg.threshold_quantile}",
                    "threshold_value": round(th_lof, 6),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (lof_dir / "model_config.json").write_text(
            json.dumps(
                {
                    "model_id": "local_outlier_factor",
                    "novelty": True,
                    "n_neighbors": anomaly_cfg.lof_n_neighbors,
                    "reference_train_samples": int(len(x_tr_lof)),
                    "eval_subsample_cap": anomaly_cfg.lof_eval_max_samples,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    models_out["local_outlier_factor"] = {
        "train_time_sec": fit_sec_lof,
        "val_plus_test_infer_sec": infer_sec_lof,
        "evaluated_test_samples": int(len(s_te_lof)),
        "eval_note": f"Subsampled strided eval ({len(s_te_lof):,} rows) due to O(N_ref * N_eval) k-NN cost.",
        "threshold": round(th_lof, 6),
        "threshold_method": f"train_ref_quantile_{anomaly_cfg.threshold_quantile}",
        "val_flag_rate_pct": round(float((s_va_lof >= th_lof).mean() * 100.0), 3),
        "artifact_mb": round((lof_dir / "model.joblib").stat().st_size / (1024 * 1024), 4)
        if save_artifacts
        else 0.0,
        "test_regimes": _summarize_behavior_on_regimes(
            te_speed_raw[te_lof_idx],
            te_clean_chg[te_lof_idx],
            te_rush[te_lof_idx],
            te_cond_z[te_lof_idx],
            s_te_lof,
            th_lof,
        ),
    }
    score_samples_for_plot["local_outlier_factor"] = s_te_lof

    # 4. Dense Autoencoder (MSE Reconstruction Error)
    tf = _import_tf()
    t0 = time.perf_counter()
    ae = _build_dense_autoencoder(len(ANOMALY_FEATURE_NAMES), anomaly_cfg)
    es = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=2, restore_best_weights=True
    )
    hist = ae.fit(
        x_tr_sub,
        x_tr_sub,
        validation_data=(_strided_subsample(x_va_all, 50_000), _strided_subsample(x_va_all, 50_000)),
        epochs=anomaly_cfg.ae_epochs,
        batch_size=anomaly_cfg.ae_batch_size,
        callbacks=[es],
        verbose=0,
    )
    s_tr_ae = score_observations_with_model("autoencoder", ae, x_tr_sub)
    th_ae = float(np.quantile(s_tr_ae, anomaly_cfg.threshold_quantile))
    fit_sec_ae = round(time.perf_counter() - t0, 4)

    t0 = time.perf_counter()
    s_va_ae = score_observations_with_model("autoencoder", ae, x_va_all)
    s_te_ae = score_observations_with_model("autoencoder", ae, x_te_all)
    infer_sec_ae = round(time.perf_counter() - t0, 4)

    ae_2d = np.zeros_like(mask_te, dtype=bool)
    ae_2d[mask_te] = s_te_ae >= th_ae
    disr_ae, _ = apply_disruption_persistence(
        ae_2d,
        mask_te,
        panel.timestamps[splits.val_end :],
        persistence_steps=anomaly_cfg.disruption_persistence_steps,
        expected_interval_minutes=spec.sampling_interval_minutes,
    )

    ae_dir = ds_dir / "autoencoder"
    if save_artifacts:
        ae_dir.mkdir(parents=True, exist_ok=True)
        ae.save(ae_dir / "model.keras")
        (ae_dir / "threshold_config.json").write_text(
            json.dumps(
                {
                    "score_definition": "Mean squared reconstruction error across 10 standardized features",
                    "threshold_method": f"Train reconstruction MSE quantile {anomaly_cfg.threshold_quantile}",
                    "threshold_value": round(th_ae, 6),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        (ae_dir / "model_config.json").write_text(
            json.dumps(
                {
                    "model_id": "autoencoder",
                    "architecture": [
                        len(ANOMALY_FEATURE_NAMES),
                        anomaly_cfg.ae_hidden_dim,
                        anomaly_cfg.ae_bottleneck_dim,
                        anomaly_cfg.ae_hidden_dim,
                        len(ANOMALY_FEATURE_NAMES),
                    ],
                    "epochs_run": len(hist.history.get("loss", [])),
                    "final_val_loss": round(float(min(hist.history.get("val_loss", [0.0]))), 6),
                    "train_samples_used": int(len(x_tr_sub)),
                    "random_state": anomaly_cfg.random_state,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    models_out["autoencoder"] = {
        "train_time_sec": fit_sec_ae,
        "val_plus_test_infer_sec": infer_sec_ae,
        "evaluated_test_samples": int(len(s_te_ae)),
        "threshold": round(th_ae, 6),
        "threshold_method": f"train_quantile_{anomaly_cfg.threshold_quantile}",
        "val_flag_rate_pct": round(float((s_va_ae >= th_ae).mean() * 100.0), 3),
        "test_disruption_flags": int(disr_ae.sum()),
        "artifact_mb": round((ae_dir / "model.keras").stat().st_size / (1024 * 1024), 4)
        if save_artifacts
        else 0.0,
        "test_regimes": _summarize_behavior_on_regimes(
            te_speed_raw, te_clean_chg, te_rush, te_cond_z, s_te_ae, th_ae
        ),
    }
    score_samples_for_plot["autoencoder"] = s_te_ae[te_lof_idx]

    del ae
    gc.collect()

    for m_id, m_info in models_out.items():
        tr_ovr = m_info["test_regimes"]["overall"]
        tr_abr = m_info["test_regimes"]["abrupt_drop_or_3sigma_slowdown"]
        tr_rush = m_info["test_regimes"]["expected_rush_hour"]
        summary_rows.append(
            {
                "Dataset": panel.source_dataset,
                "Dataset_ID": panel.dataset_id,
                "Model": m_id,
                "Train_Sec": m_info["train_time_sec"],
                "Infer_Sec": m_info["val_plus_test_infer_sec"],
                "Test_Samples": m_info["evaluated_test_samples"],
                "Threshold": m_info["threshold"],
                "Val_Flag_Pct": m_info["val_flag_rate_pct"],
                "Test_Flag_Pct": tr_ovr["flag_rate_pct"],
                "AbruptDrop_Flag_Pct": tr_abr["flag_rate_pct"],
                "ExpectedRush_Flag_Pct": tr_rush["flag_rate_pct"],
                "Artifact_MB": m_info.get("artifact_mb", 0.0),
            }
        )

    return {
        "dataset_id": panel.dataset_id,
        "source_dataset": panel.source_dataset,
        "num_sensors": len(panel.sensor_ids),
        "train_valid_observations": int(len(x_tr_all)),
        "val_valid_observations": int(len(x_va_all)),
        "test_valid_observations": int(len(x_te_all)),
        "test_outages_excluded": int((~mask_te).sum()),
        "clean_test_transitions": int(clean_trans_te.sum()),
        "summary_rows": summary_rows,
        "models": models_out,
        "score_samples_for_plot": score_samples_for_plot,
        "thresholds": {
            "conditional_z_baseline": th_base,
            "isolation_forest": th_iso,
            "local_outlier_factor": th_lof,
            "autoencoder": th_ae,
        },
    }
