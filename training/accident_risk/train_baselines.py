"""Train, evaluate, and document A26 Baseline Accident Risk Models."""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from backend.app.ml.accident_risk import (
    AccidentRiskBaselineConfig,
    AccidentRiskConfig,
    DEFAULT_ACCIDENT_REPORTS_DIR,
    evaluate_models_on_splits,
    extract_model_feature_importance,
    load_validated_risk_splits,
    train_baseline_models,
)
from backend.app.ml.registry import ExperimentTracker
from training.tracking_hooks import log_risk_baseline_runs, resolve_tracker

logger = logging.getLogger("roadguard.training.accident_risk_baselines")


def run_train_risk_baselines(
    risk_cfg: Optional[AccidentRiskConfig] = None,
    model_cfg: Optional[AccidentRiskBaselineConfig] = None,
    tracker: Optional[ExperimentTracker] = None,
) -> Dict[str, Any]:
    """Train Logistic Regression, Random Forest, and XGBoost baselines and export reports."""
    r_cfg = risk_cfg or AccidentRiskConfig()
    m_cfg = model_cfg or AccidentRiskBaselineConfig()
    r_cfg.reports_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df, feature_cols, data_audit = load_validated_risk_splits(r_cfg)
    bundles, _ = train_baseline_models(
        risk_cfg=r_cfg, model_cfg=m_cfg, save_artifacts=True
    )

    comparison_rows, eval_details = evaluate_models_on_splits(
        bundles=bundles,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        feature_schema=feature_cols,
    )

    feature_importances: Dict[str, Any] = {}
    for model_id, bundle in bundles.items():
        feature_importances[model_id] = extract_model_feature_importance(
            bundle=bundle, val_df=val_df, random_state=m_cfg.random_state
        )

    comp_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_audit": data_audit,
        "excluded_models": {
            "LightGBM": "Not installed in environment and redundant for n=549 training rows.",
            "CatBoost": "Not installed in environment and redundant for n=549 training rows.",
        },
        "comparison_rows": comparison_rows,
        "models": eval_details,
    }

    comp_json = r_cfg.reports_dir / "baseline_model_comparison.json"
    comp_csv = r_cfg.reports_dir / "baseline_model_comparison.csv"
    comp_md = r_cfg.reports_dir / "baseline_model_comparison.md"
    imp_json = r_cfg.reports_dir / "baseline_feature_importance.json"
    imp_md = r_cfg.reports_dir / "baseline_feature_importance.md"

    comp_json.write_text(json.dumps(comp_payload, indent=2), encoding="utf-8")
    pd.DataFrame(comparison_rows).to_csv(comp_csv, index=False)
    comp_md.write_text(_format_comparison_markdown(comp_payload), encoding="utf-8")

    imp_json.write_text(json.dumps(feature_importances, indent=2), encoding="utf-8")
    imp_md.write_text(_format_importance_markdown(feature_importances), encoding="utf-8")

    active_tracker = resolve_tracker(tracker, r_cfg.reports_dir == DEFAULT_ACCIDENT_REPORTS_DIR)
    tracked_run_ids: List[str] = []
    if active_tracker is not None:
        tracked_run_ids = log_risk_baseline_runs(
            active_tracker,
            comp_payload,
            processed_dir=r_cfg.processed_dir,
            models_dir=m_cfg.models_dir,
            report_files=[comp_json, comp_csv, comp_md, imp_json, imp_md],
        )

    return {
        "comparison_json": str(comp_json),
        "comparison_csv": str(comp_csv),
        "comparison_md": str(comp_md),
        "importance_json": str(imp_json),
        "importance_md": str(imp_md),
        "tracked_run_ids": tracked_run_ids,
        "comparison_rows": comparison_rows,
        "models": eval_details,
        "feature_importances": feature_importances,
    }


def _format_comparison_markdown(payload: Dict[str, Any]) -> str:
    lines = [
        "# ROADGUARD A26 — Baseline Accident Risk Model Comparison",
        "",
        f"Generated At (UTC): `{payload['generated_at_utc']}`",
        "",
        "| Model | Split | Samples | ROC-AUC | PR-AUC | Brier | Balanced Acc | F1 (Pos) | Precision / Recall (Pos) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in payload["comparison_rows"]:
        lines.append(
            f"| `{r['Model']}` | `{r['Split']}` | {r['samples']} | "
            f"{r['roc_auc']} | {r['pr_auc']} | {r['brier_score']:.4f} | "
            f"{r['balanced_accuracy']:.4f} | {r['f1_pos']:.4f} | "
            f"{r['precision_pos']:.4f} / {r['recall_pos']:.4f} |"
        )
    return "\n".join(lines) + "\n"


def _format_importance_markdown(importances: Dict[str, Any]) -> str:
    lines = [
        "# ROADGUARD A26 — Baseline Feature Importance & Coefficient Report",
        "",
        "> Note: Coefficients and split importances capture statistical association within this "
        "dataset conditioned on covariates and **never establish causal accident mechanisms**.",
        "",
    ]
    for model_id, info in importances.items():
        lines.append(f"## `{model_id}`")
        lines.append(f"- **Method:** {info['method']}")
        lines.append(f"- **Note:** {info['interpretation_note']}")
        lines.append("")
        if model_id == "logistic_regression":
            lines.append("| Rank | Feature | Coef (Log-Odds) | Odds Ratio | Direction | Val Perm ROC-AUC Drop |")
            lines.append("|---:|---|---:|---:|---|---:|")
            for rank, item in enumerate(info["top_features"], 1):
                lines.append(
                    f"| {rank} | `{item['feature']}` | {item['coefficient']:+.4f} | "
                    f"{item['odds_ratio']:.4f} | {item['direction']} | {item['val_perm_roc_auc_drop']:+.4f} |"
                )
        else:
            lines.append("| Rank | Feature | Intrinsic Importance | Val Perm ROC-AUC Drop |")
            lines.append("|---:|---|---:|---:|")
            for rank, item in enumerate(info["top_features"], 1):
                lines.append(
                    f"| {rank} | `{item['feature']}` | {item['intrinsic_importance']:.4f} | "
                    f"{item['val_perm_roc_auc_drop']:+.4f} |"
                )
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    out = run_train_risk_baselines()
    test_rows = [r for r in out["comparison_rows"] if r["Split"] == "test"]
    print(json.dumps(test_rows, indent=2))
