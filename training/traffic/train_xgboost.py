"""Train and evaluate A19 XGBoost traffic forecasting models against A18 baselines."""

from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.app.ml.registry import ExperimentTracker
from backend.app.ml.traffic.forecasting_config import DEFAULT_REPORTS_DIR, ForecastingConfig
from backend.app.ml.traffic.forecasting_data import load_prepared_splits
from backend.app.ml.traffic.xgboost_model import (
    XGBOOST_FEATURE_NAMES,
    XGBoostForecastConfig,
    train_and_evaluate_xgboost_for_dataset,
)
from training.tracking_hooks import log_traffic_xgboost_runs, resolve_tracker

logger = logging.getLogger("roadguard.training.train_xgboost")


def _load_baseline_results(reports_dir: Path) -> Dict[str, Any]:
    path = Path(reports_dir) / "baseline_results.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _write_xgboost_report(
    results: Dict[str, Any],
    baselines: Dict[str, Any],
    xgb_cfg: XGBoostForecastConfig,
    out_path: Path,
) -> Path:
    lines: List[str] = [
        "# ROADGUARD A19 — XGBoost Traffic Forecasting Report",
        "",
        f"Generated At (UTC): `{results['generated_at_utc']}`",
        "",
        "## 1. Model Design & Parameters",
        "- **Model:** `xgboost.XGBRegressor` (trained independently per dataset and forecast horizon)",
        f"- **Tree Method:** `{xgb_cfg.tree_method}` | **n_estimators:** `{xgb_cfg.n_estimators}` | **max_depth:** `{xgb_cfg.max_depth}` | **learning_rate:** `{xgb_cfg.learning_rate}`",
        f"- **subsample:** `{xgb_cfg.subsample}` | **colsample_bytree:** `{xgb_cfg.colsample_bytree}` | **min_child_weight:** `{xgb_cfg.min_child_weight}` | **early_stopping_rounds:** `{xgb_cfg.early_stopping_rounds}` | **random_state:** `{xgb_cfg.random_state}`",
        f"- **max_train_samples:** `{xgb_cfg.max_train_samples}` (uniform chronological stride over training split when exceeded; evaluation runs on 100% of validation and test observations)",
        f"- **Input Features ({len(XGBOOST_FEATURE_NAMES)}, strictly `<= t`):** {', '.join(f'`{f}`' for f in XGBOOST_FEATURE_NAMES)}",
        "- **Missing Input Policy:** `0.0` loop-detector dropouts masked to `NaN` in speed/lag inputs with `origin_is_zero` flag; train-only Z-score scaler applied consistently.",
        "",
        "## 2. Test Set Performance & Baseline Comparison (`y_true > 0.0` mph)",
        "",
        "| Dataset | Horizon | XGB MAE | XGB RMSE | XGB MAPE (%) | XGB sMAPE (%) | Best A18 Baseline MAE | MAE Improvement |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    baseline_datasets = baselines.get("datasets", {})
    for ds_id, ds_res in results["datasets"].items():
        base_test = baseline_datasets.get(ds_id, {}).get("test", {}).get("horizons", {})
        for h_key, h_vals in ds_res["horizons"].items():
            m = h_vals["test"]
            base_h = base_test.get(h_key, {})
            best_base_name = None
            best_base_mae = None
            for b_name in ("persistence", "historical_mean", "seasonal_naive_24h"):
                if b_name in base_h:
                    b_mae = float(base_h[b_name]["mae"])
                    if best_base_mae is None or b_mae < best_base_mae:
                        best_base_mae = b_mae
                        best_base_name = b_name
            if best_base_mae is not None:
                diff = best_base_mae - m["mae"]
                pct = (diff / best_base_mae * 100.0) if best_base_mae > 0 else 0.0
                imp_str = f"{diff:+.4f} mph ({pct:+.2f}% vs {best_base_name})"
                base_str = f"{best_base_mae:.4f} ({best_base_name})"
            else:
                imp_str = "N/A"
                base_str = "N/A"

            lines.append(
                f"| `{ds_id}` ({ds_res['source_dataset']}) | {h_key} | "
                f"{m['mae']:.4f} | {m['rmse']:.4f} | {m['mape_pct']:.4f} | {m['smape_pct']:.4f} | "
                f"{base_str} | {imp_str} |"
            )

    lines.extend(["", "## 3. Sensor-Wise Test MAE Distribution & Top Features", ""])
    for ds_id, ds_res in results["datasets"].items():
        lines.append(f"### `{ds_id}` ({ds_res['source_dataset']})")
        for h_key, h_vals in ds_res["horizons"].items():
            sw = h_vals["sensor_wise_test"]
            top5 = ", ".join(
                f"`{item['feature']}` ({item['importance']:.4f})"
                for item in h_vals["feature_importances"][:5]
            )
            run_info = ds_res["training_runs"][h_key]
            lines.append(
                f"- **{h_key}** (`best_iter={run_info['best_iteration']}`, "
                f"`train_samples={run_info['train_samples_used']:,}`): "
                f"sensor MAE min/median/p90/max = {sw.get('mae_min')}/{sw.get('mae_median')}/{sw.get('mae_p90')}/{sw.get('mae_max')} mph | "
                f"Top features: {top5}"
            )
        lines.append("")

    lines.extend(
        [
            "## 4. Limitations",
            "- Operates purely on per-sensor temporal/lag features without road-graph spatial neighbor features (sensor GPS coordinates are absent in the repository).",
            "- Sensor-level `sensor_index` is dataset-specific and not transferable across datasets.",
        ]
    )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def run_train_xgboost(
    forecast_cfg: Optional[ForecastingConfig] = None,
    xgb_cfg: Optional[XGBoostForecastConfig] = None,
    tracker: Optional[ExperimentTracker] = None,
) -> Dict[str, Any]:
    """Train and evaluate XGBoost models on all configured forecasting datasets."""
    f_cfg = forecast_cfg or ForecastingConfig()
    x_cfg = xgb_cfg or XGBoostForecastConfig()
    f_cfg.reports_dir.mkdir(parents=True, exist_ok=True)

    dataset_results: Dict[str, Any] = {}
    for dataset_id, spec in f_cfg.dataset_specs.items():
        panel, splits, scaler_params = load_prepared_splits(dataset_id, f_cfg)
        dataset_results[dataset_id] = train_and_evaluate_xgboost_for_dataset(
            panel=panel,
            splits=splits,
            scaler_params=scaler_params,
            forecast_cfg=f_cfg,
            spec=spec,
            xgb_cfg=x_cfg,
            save_artifacts=True,
        )

    baselines = _load_baseline_results(f_cfg.reports_dir)
    results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_config": asdict(x_cfg),
        "datasets": dataset_results,
    }

    results_json_path = f_cfg.reports_dir / "xgboost_results.json"
    results_json_path.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")

    report_md_path = _write_xgboost_report(
        results=results,
        baselines=baselines,
        xgb_cfg=x_cfg,
        out_path=f_cfg.reports_dir / "xgboost_report.md",
    )
    active_tracker = resolve_tracker(tracker, f_cfg.reports_dir == DEFAULT_REPORTS_DIR)
    tracked_run_ids: List[str] = []
    if active_tracker is not None:
        tracked_run_ids = log_traffic_xgboost_runs(
            active_tracker,
            results,
            metadata_dir=f_cfg.metadata_dir,
            splits_dir=f_cfg.splits_dir,
            models_dir=x_cfg.models_dir,
            report_files=[results_json_path, report_md_path],
        )
    return {
        "xgboost_results_json": str(results_json_path),
        "xgboost_report_md": str(report_md_path),
        "tracked_run_ids": tracked_run_ids,
        "results": results,
    }


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    out = run_train_xgboost()
    print(json.dumps(out["results"], indent=2, default=str))
