"""Train and evaluate A20 multi-horizon LSTM traffic forecasting models."""

from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.app.ml.registry import ExperimentTracker
from backend.app.ml.traffic.forecasting_config import DEFAULT_REPORTS_DIR, ForecastingConfig
from backend.app.ml.traffic.forecasting_data import load_prepared_splits
from backend.app.ml.traffic.lstm_model import (
    LSTM_FEATURE_NAMES,
    LSTMForecastConfig,
    train_and_evaluate_lstm_for_dataset,
)
from training.tracking_hooks import log_traffic_lstm_runs, resolve_tracker

logger = logging.getLogger("roadguard.training.train_lstm")


def _load_json_if_exists(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_lstm_report(
    results: Dict[str, Any],
    baselines: Dict[str, Any],
    xgb_results: Dict[str, Any],
    lstm_cfg: LSTMForecastConfig,
    out_path: Path,
) -> Path:
    lines: List[str] = [
        "# ROADGUARD A20 — Sequential LSTM Traffic Forecasting Report",
        "",
        f"Generated At (UTC): `{results['generated_at_utc']}`",
        "",
        "## 1. Model Architecture & Sequence Design",
        "- **Framework:** TensorFlow / Keras (CPU execution)",
        "- **Multi-Horizon Strategy:** Single multi-output model predicting `[15min, 30min, 60min]` simultaneously.",
        f"- **Architecture:** `Input(shape=({lstm_cfg.history_window_steps}, {len(LSTM_FEATURE_NAMES)}))` -> `LSTM({lstm_cfg.lstm_units_1}, return_sequences=True)` -> `Dropout({lstm_cfg.dropout_rate})` -> `LSTM({lstm_cfg.lstm_units_2})` -> `Dropout({lstm_cfg.dropout_rate})` -> `Dense({lstm_cfg.dense_units}, relu)` -> `Dense(3, linear)`",
        f"- **Input Tensor Shape:** `(batch_size, {lstm_cfg.history_window_steps}, {len(LSTM_FEATURE_NAMES)})` | **Output Tensor Shape:** `(batch_size, 3)`",
        f"- **Input Features ({len(LSTM_FEATURE_NAMES)}, strictly `<= t`):** {', '.join(f'`{f}`' for f in LSTM_FEATURE_NAMES)}",
        f"- **Training Config:** `Adam(lr={lstm_cfg.learning_rate})`, `masked_mae_loss` (ignores `0.0`/NaN targets), `batch_size={lstm_cfg.batch_size}`, `epochs={lstm_cfg.epochs}`, `EarlyStopping(patience={lstm_cfg.early_stopping_patience})`, `random_state={lstm_cfg.random_state}`",
        f"- **Sequence Sampling:** `max_train_sequences={lstm_cfg.max_train_sequences}`, `max_val_sequences={lstm_cfg.max_val_sequences}` (deterministic chronological stride; inference evaluated across all valid test origins `[val_end + 11 .. T)`).",
        "",
        "## 2. Test Set Performance & Comparison (`y_true > 0.0` mph)",
        "",
        "| Dataset | Horizon | LSTM MAE | LSTM RMSE | LSTM MAPE (%) | LSTM sMAPE (%) | Persistence MAE | Hist Mean MAE | XGBoost MAE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    base_ds = baselines.get("datasets", {})
    xgb_ds = xgb_results.get("datasets", {})
    for ds_id, ds_res in results["datasets"].items():
        b_horizons = base_ds.get(ds_id, {}).get("test", {}).get("horizons", {})
        x_horizons = xgb_ds.get(ds_id, {}).get("horizons", {})
        for h_key, h_vals in ds_res["horizons"].items():
            m = h_vals["test"]
            p_mae = b_horizons.get(h_key, {}).get("persistence", {}).get("mae")
            hm_mae = b_horizons.get(h_key, {}).get("historical_mean", {}).get("mae")
            x_mae = x_horizons.get(h_key, {}).get("test", {}).get("mae")
            lines.append(
                f"| `{ds_id}` ({ds_res['source_dataset']}) | {h_key} | "
                f"{m['mae']:.4f} | {m['rmse']:.4f} | {m['mape_pct']:.4f} | {m['smape_pct']:.4f} | "
                f"{f'{p_mae:.4f}' if p_mae is not None else 'N/A'} | "
                f"{f'{hm_mae:.4f}' if hm_mae is not None else 'N/A'} | "
                f"{f'{x_mae:.4f}' if x_mae is not None else 'N/A'} |"
            )

    lines.extend(["", "## 3. Training & Inference Timing", ""])
    for ds_id, ds_res in results["datasets"].items():
        ts = ds_res["training_summary"]
        lines.append(
            f"- **`{ds_id}` ({ds_res['source_dataset']}):** "
            f"epochs={ts['epochs_ran']} (best_epoch={ts['best_epoch']}), "
            f"train_seqs={ts['train_sequences_used']:,}, val_seqs={ts['val_sequences_used']:,}, "
            f"train_time={ts['training_duration_sec']}s, "
            f"val_infer_time={ts['val_inference_duration_sec']}s, "
            f"test_infer_time={ts['test_inference_duration_sec']}s"
        )

    lines.extend(
        [
            "",
            "## 4. Limitations",
            "- Trained on CPU using deterministic strided training sequences (`150,000` per dataset) rather than every sliding window across 4.9M–11.8M windows.",
            "- Operates on isolated per-sensor sequences without road-graph spatial neighbor aggregation (sensor GPS coordinates are absent in the repository).",
            "- Evaluates test sequences starting at `val_end + 11` (first full 60-minute window strictly inside `test`) to prevent train/val data from entering test input windows.",
        ]
    )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def run_train_lstm(
    forecast_cfg: Optional[ForecastingConfig] = None,
    lstm_cfg: Optional[LSTMForecastConfig] = None,
    tracker: Optional[ExperimentTracker] = None,
) -> Dict[str, Any]:
    """Train and evaluate multi-horizon LSTM models for all configured datasets."""
    f_cfg = forecast_cfg or ForecastingConfig()
    l_cfg = lstm_cfg or LSTMForecastConfig()
    f_cfg.reports_dir.mkdir(parents=True, exist_ok=True)

    dataset_results: Dict[str, Any] = {}
    for dataset_id, spec in f_cfg.dataset_specs.items():
        panel, splits, scaler_params = load_prepared_splits(dataset_id, f_cfg)
        dataset_results[dataset_id] = train_and_evaluate_lstm_for_dataset(
            panel=panel,
            splits=splits,
            scaler_params=scaler_params,
            forecast_cfg=f_cfg,
            spec=spec,
            lstm_cfg=l_cfg,
            save_artifacts=True,
        )

    baselines = _load_json_if_exists(f_cfg.reports_dir / "baseline_results.json")
    xgb_results = _load_json_if_exists(f_cfg.reports_dir / "xgboost_results.json")

    results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_config": asdict(l_cfg),
        "datasets": dataset_results,
    }
    results_json_path = f_cfg.reports_dir / "lstm_results.json"
    results_json_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")

    report_md_path = _write_lstm_report(
        results=results,
        baselines=baselines,
        xgb_results=xgb_results,
        lstm_cfg=l_cfg,
        out_path=f_cfg.reports_dir / "lstm_report.md",
    )
    active_tracker = resolve_tracker(tracker, f_cfg.reports_dir == DEFAULT_REPORTS_DIR)
    tracked_run_ids: List[str] = []
    if active_tracker is not None:
        tracked_run_ids = log_traffic_lstm_runs(
            active_tracker,
            results,
            metadata_dir=f_cfg.metadata_dir,
            splits_dir=f_cfg.splits_dir,
            models_dir=l_cfg.models_dir,
            report_files=[results_json_path, report_md_path],
        )
    return {
        "lstm_results_json": str(results_json_path),
        "lstm_report_md": str(report_md_path),
        "tracked_run_ids": tracked_run_ids,
        "results": results,
    }


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    out = run_train_lstm()
    print(json.dumps(out["results"], indent=2, default=str))
