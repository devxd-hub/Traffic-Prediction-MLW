"""Evaluate A18 baseline traffic forecasting models across METR-LA and PEMS-BAY."""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from backend.app.ml.registry import ExperimentTracker
from backend.app.ml.traffic.baselines import evaluate_baselines_for_dataset
from backend.app.ml.traffic.forecasting_config import DEFAULT_REPORTS_DIR, ForecastingConfig
from backend.app.ml.traffic.forecasting_data import load_prepared_splits
from training.tracking_hooks import log_traffic_baselines_runs, resolve_tracker

logger = logging.getLogger("roadguard.training.train_baselines")


def _write_baseline_markdown(results: Dict[str, Any], out_path: Path) -> Path:
    lines: List[str] = [
        "# ROADGUARD A18 — Baseline Traffic Forecasting Report",
        "",
        f"Generated At (UTC): `{results['generated_at_utc']}`",
        "",
        "## Baselines Evaluated",
        "1. **Persistence:** Latest valid observed speed at or within 60-min window before origin `t`.",
        "2. **Historical Mean:** Per-sensor mean speed fitted strictly on `train` split (zero-dropouts masked).",
        "3. **Seasonal Naive (24h):** Observation at `target_ts - 24 hours` (strictly in past relative to origin `t`).",
        "",
        "## Test Set Performance (`y_true > 0.0` mph)",
        "",
        "| Dataset | Horizon | Model | MAE (mph) | RMSE (mph) | MAPE (%) | sMAPE (%) | Evaluated Samples |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]

    for ds_id, ds_res in results["datasets"].items():
        test_res = ds_res["test"]
        for h_key, h_vals in test_res["horizons"].items():
            for model_key, label in (
                ("persistence", "Persistence"),
                ("historical_mean", "Historical Mean"),
                ("seasonal_naive_24h", "Seasonal Naive (24h)"),
            ):
                m = h_vals[model_key]
                lines.append(
                    f"| `{ds_id}` ({test_res['source_dataset']}) | {h_key} | {label} | "
                    f"{m['mae']:.4f} | {m['rmse']:.4f} | {m['mape_pct']:.4f} | {m['smape_pct']:.4f} | "
                    f"{m['evaluated_count']:,} |"
                )

    lines.extend(
        [
            "",
            "## Validation Set Performance (`y_true > 0.0` mph)",
            "",
            "| Dataset | Horizon | Model | MAE (mph) | RMSE (mph) | MAPE (%) | sMAPE (%) | Evaluated Samples |",
            "|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for ds_id, ds_res in results["datasets"].items():
        val_res = ds_res["val"]
        for h_key, h_vals in val_res["horizons"].items():
            for model_key, label in (
                ("persistence", "Persistence"),
                ("historical_mean", "Historical Mean"),
                ("seasonal_naive_24h", "Seasonal Naive (24h)"),
            ):
                m = h_vals[model_key]
                lines.append(
                    f"| `{ds_id}` ({val_res['source_dataset']}) | {h_key} | {label} | "
                    f"{m['mae']:.4f} | {m['rmse']:.4f} | {m['mape_pct']:.4f} | {m['smape_pct']:.4f} | "
                    f"{m['evaluated_count']:,} |"
                )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def run_train_baselines(
    config: ForecastingConfig | None = None,
    tracker: ExperimentTracker | None = None,
) -> Dict[str, Any]:
    """Evaluate all baselines on prepared datasets and write JSON/Markdown reports."""
    cfg = config or ForecastingConfig()
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)

    dataset_results: Dict[str, Any] = {}
    for dataset_id, spec in cfg.dataset_specs.items():
        panel, splits, _ = load_prepared_splits(dataset_id, cfg)
        val_eval = evaluate_baselines_for_dataset(panel, splits, cfg, spec, eval_split="val")
        test_eval = evaluate_baselines_for_dataset(panel, splits, cfg, spec, eval_split="test")
        dataset_results[dataset_id] = {
            "val": val_eval,
            "test": test_eval,
        }
        logger.info("Evaluated baselines for '%s'", dataset_id)

    results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "target_column": cfg.target_column,
        "target_unit": cfg.target_unit,
        "horizons_minutes": list(cfg.horizons_minutes),
        "datasets": dataset_results,
    }

    json_path = cfg.reports_dir / "baseline_results.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    md_path = _write_baseline_markdown(results, cfg.reports_dir / "baseline_report.md")
    active_tracker = resolve_tracker(tracker, cfg.reports_dir == DEFAULT_REPORTS_DIR)
    tracked_run_ids: List[str] = []
    if active_tracker is not None:
        tracked_run_ids = log_traffic_baselines_runs(
            active_tracker,
            results,
            metadata_dir=cfg.metadata_dir,
            splits_dir=cfg.splits_dir,
            report_files=[json_path, md_path],
        )
    return {
        "baseline_results_json": str(json_path),
        "baseline_report_md": str(md_path),
        "tracked_run_ids": tracked_run_ids,
        "results": results,
    }


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    out = run_train_baselines()
    print(json.dumps(out["results"], indent=2))
