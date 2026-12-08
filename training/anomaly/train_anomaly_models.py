"""Train, threshold, and compare A30 Traffic Anomaly Detection Models."""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backend.app.ml.anomaly import (
    AnomalyModelConfig,
    DEFAULT_ANOMALY_REPORTS_DIR,
    train_and_evaluate_anomaly_for_dataset,
)
from backend.app.ml.registry import ExperimentTracker
from backend.app.ml.traffic import ForecastingConfig, load_prepared_splits
from training.tracking_hooks import log_anomaly_model_runs, resolve_tracker

logger = logging.getLogger("roadguard.training.anomaly_models")


def _plot_dataset_distributions(
    ds_res: Dict[str, Any], plots_dir: Path
) -> str:
    plots_dir.mkdir(parents=True, exist_ok=True)
    ds_id = ds_res["dataset_id"]
    scores_map = ds_res["score_samples_for_plot"]
    thresholds = ds_res["thresholds"]

    m_names = list(scores_map.keys())
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5))
    axes_flat = axes.ravel()
    for ax, m_id in zip(axes_flat, m_names):
        vals = scores_map[m_id]
        hi = float(np.percentile(vals, 99.8))
        clipped = vals[vals <= hi]
        ax.hist(clipped, bins=40, density=True, alpha=0.75, color="#2563eb")
        th = thresholds[m_id]
        ax.axvline(th, color="#dc2626", linestyle="--", linewidth=1.8, label=f"Train p99 Th={th:.4f}")
        ax.set_title(f"{ds_res['source_dataset']} — {m_id}")
        ax.set_xlabel("Anomaly Score (<= 99.8th pct)")
        ax.set_ylabel("Density")
        ax.legend()
        ax.grid(alpha=0.2)

    fig.suptitle(f"A30 Test Anomaly Score Distributions — {ds_res['source_dataset']}")
    fig.tight_layout()
    out_path = plots_dir / f"anomaly_scores_{ds_id}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def run_train_anomaly_models(
    forecast_cfg: Optional[ForecastingConfig] = None,
    anomaly_cfg: Optional[AnomalyModelConfig] = None,
    reports_dir: Path = DEFAULT_ANOMALY_REPORTS_DIR,
    tracker: Optional[ExperimentTracker] = None,
) -> Dict[str, Any]:
    """Train and compare Isolation Forest, LOF (novelty), Dense AE, and Z-baseline."""
    f_cfg = forecast_cfg or ForecastingConfig()
    a_cfg = anomaly_cfg or AnomalyModelConfig()
    rep_dir = Path(reports_dir)
    plots_dir = rep_dir / "plots"
    rep_dir.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict[str, Any]] = []
    datasets_out: Dict[str, Any] = {}
    plot_paths: Dict[str, str] = {}

    for dataset_id, spec in f_cfg.dataset_specs.items():
        panel, splits, _ = load_prepared_splits(dataset_id, f_cfg)
        ds_res = train_and_evaluate_anomaly_for_dataset(
            panel=panel,
            splits=splits,
            spec=spec,
            anomaly_cfg=a_cfg,
            save_artifacts=True,
        )
        plot_paths[dataset_id] = _plot_dataset_distributions(ds_res, plots_dir)
        # Drop large plot score arrays before serializing JSON summary
        ds_res_clean = {k: v for k, v in ds_res.items() if k != "score_samples_for_plot"}
        datasets_out[dataset_id] = ds_res_clean
        all_rows.extend(ds_res["summary_rows"])

    summary_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "excluded_model": {
            "LSTM_Autoencoder": (
                "Investigated and intentionally excluded: sliding 12-step 3D tensors (~24M windows across 532 sensors) "
                "require heavy CPU RNN unrolling and largely duplicate the backward lag/rolling context already captured "
                "in ANOMALY_FEATURE_NAMES and A23 XGBoost."
            )
        },
        "comparison_rows": all_rows,
        "datasets": datasets_out,
        "plots": plot_paths,
    }

    comp_json = rep_dir / "anomaly_models_comparison.json"
    comp_csv = rep_dir / "anomaly_models_comparison.csv"
    comp_md = rep_dir / "anomaly_models_comparison.md"

    comp_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    pd.DataFrame(all_rows).to_csv(comp_csv, index=False)
    comp_md.write_text(_format_markdown(summary_payload), encoding="utf-8")

    active_tracker = resolve_tracker(tracker, rep_dir == DEFAULT_ANOMALY_REPORTS_DIR)
    tracked_run_ids: List[str] = []
    if active_tracker is not None:
        tracked_run_ids = log_anomaly_model_runs(
            active_tracker,
            summary_payload,
            metadata_dir=f_cfg.metadata_dir,
            splits_dir=f_cfg.splits_dir,
            models_dir=a_cfg.models_dir,
            report_files=[comp_json, comp_csv, comp_md, *[Path(p) for p in plot_paths.values()]],
        )

    return {
        "comparison_json": str(comp_json),
        "comparison_csv": str(comp_csv),
        "comparison_md": str(comp_md),
        "plots": plot_paths,
        "tracked_run_ids": tracked_run_ids,
        "summary": summary_payload,
    }


def _format_markdown(payload: Dict[str, Any]) -> str:
    lines = [
        "# ROADGUARD A30 — Anomaly Detection Models Comparison",
        "",
        f"Generated At (UTC): `{payload['generated_at_utc']}`",
        "",
        "| Dataset | Model | Train (s) | Infer (s) | Test Samples | Train p99 Th | Val Flag (%) | Test Flag (%) | Abrupt Drop Flag (%) | Expected Rush Flag (%) | Artifact (MB) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in payload["comparison_rows"]:
        lines.append(
            f"| {r['Dataset']} | `{r['Model']}` | {r['Train_Sec']} | {r['Infer_Sec']} | "
            f"{r['Test_Samples']:,} | {r['Threshold']} | {r['Val_Flag_Pct']} | "
            f"{r['Test_Flag_Pct']} | {r['AbruptDrop_Flag_Pct']} | {r['ExpectedRush_Flag_Pct']} | "
            f"{r['Artifact_MB']:.4f} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    out = run_train_anomaly_models()
    print(json.dumps(out["summary"]["comparison_rows"], indent=2))
