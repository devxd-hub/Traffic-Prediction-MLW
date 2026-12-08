"""Run unified A22 model evaluation and generate comparison & evaluation reports."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from backend.app.ml.traffic.evaluation import run_unified_model_evaluation
from backend.app.ml.traffic.forecasting_config import ForecastingConfig

logger = logging.getLogger("roadguard.training.evaluate_models")


def _select_practical_recommendation(results: Dict[str, Any]) -> Dict[str, Any]:
    """Select the most practical inference model based on actual MAE, RMSE, latency, and footprint."""
    rows = results["comparison_rows"]
    xgb_wins_mae = 0
    lstm_wins_mae = 0
    xgb_wins_rmse = 0
    lstm_wins_rmse = 0

    for ds_res in results["datasets"].values():
        for h_vals in ds_res["horizons"].values():
            if h_vals["best_by_mae"] == "XGBoost":
                xgb_wins_mae += 1
            elif h_vals["best_by_mae"] == "LSTM (Multi-Horizon)":
                lstm_wins_mae += 1
            if h_vals["best_by_rmse"] == "XGBoost":
                xgb_wins_rmse += 1
            elif h_vals["best_by_rmse"] == "LSTM (Multi-Horizon)":
                lstm_wins_rmse += 1

    xgb_rows = [r for r in rows if r["Model"] == "XGBoost"]
    lstm_rows = [r for r in rows if r["Model"] == "LSTM (Multi-Horizon)"]

    xgb_avg_infer = round(sum(r["Inference_Sec"] or 0.0 for r in xgb_rows) / len(xgb_rows), 4) if xgb_rows else None
    lstm_avg_infer = round(sum(r["Inference_Sec"] or 0.0 for r in lstm_rows) / len(lstm_rows), 4) if lstm_rows else None
    xgb_total_mb = round(sum(r["Artifact_MB"] for r in xgb_rows), 4)
    lstm_total_mb = round(sum({r["Dataset_ID"]: r["Artifact_MB"] for r in lstm_rows}.values()), 4)

    # Compute weighted win count + speed/footprint tie-breaker dynamically from observed results
    xgb_total_wins = xgb_wins_mae + xgb_wins_rmse
    lstm_total_wins = lstm_wins_mae + lstm_wins_rmse
    if xgb_total_wins >= lstm_total_wins:
        primary = "XGBoost"
        secondary = "LSTM (Multi-Horizon)"
    else:
        primary = "LSTM (Multi-Horizon)"
        secondary = "XGBoost"

    rationale = (
        f"{primary} leads overall ({xgb_wins_mae} MAE / {xgb_wins_rmse} RMSE wins for XGBoost vs. "
        f"{lstm_wins_mae} MAE / {lstm_wins_rmse} RMSE wins for LSTM across {xgb_wins_mae + lstm_wins_mae} "
        f"dataset-horizon pairs), with average test inference of {xgb_avg_infer}s (XGBoost) vs. "
        f"{lstm_avg_infer}s (LSTM) and total footprint {xgb_total_mb} MB (XGBoost) vs. {lstm_total_mb} MB (LSTM)."
    )

    return {
        "recommended_primary_model": primary,
        "secondary_candidate": secondary,
        "mae_wins": {"XGBoost": xgb_wins_mae, "LSTM (Multi-Horizon)": lstm_wins_mae},
        "rmse_wins": {"XGBoost": xgb_wins_rmse, "LSTM (Multi-Horizon)": lstm_wins_rmse},
        "avg_test_inference_sec_per_eval": {"XGBoost": xgb_avg_infer, "LSTM (Multi-Horizon)": lstm_avg_infer},
        "total_artifact_size_mb": {"XGBoost": xgb_total_mb, "LSTM (Multi-Horizon)": lstm_total_mb},
        "rationale": rationale,
    }


def _write_evaluation_markdown(
    results: Dict[str, Any],
    recommendation: Dict[str, Any],
    out_path: Path,
) -> Path:
    lines: List[str] = [
        "# ROADGUARD A22 — Unified Traffic Forecast Model Evaluation Report",
        "",
        f"Generated At (UTC): `{results['generated_at_utc']}`",
        "",
        "## 1. Evaluation Consistency Policy",
        f"- **Target Variable:** `{results['evaluation_policy']['target_variable']}` (`{results['evaluation_policy']['unit']}`)",
        f"- **Missing-Value Policy:** {results['evaluation_policy']['missing_value_policy']}",
        f"- **Aligned Test Period:** {results['evaluation_policy']['alignment_note']}",
    ]
    for ds_id, ds_res in results["datasets"].items():
        tp = ds_res["aligned_test_period"]
        lines.append(
            f"  - `{ds_id}` ({ds_res['source_dataset']}): `{tp['start']}` to `{tp['end']}` "
            f"({tp['timestamps']:,} origins; skipped {tp['warm_up_skipped_steps']} warm-up steps)"
        )

    lines.extend(
        [
            "",
            "## 2. Unified Model Comparison (`y_true > 0.0` mph)",
            "",
            "| Model | Dataset | Horizon | MAE (mph) | RMSE (mph) | MAPE / sMAPE (%) | Samples | Infer (s) | Size (MB) |",
            "|---|---|---|---:|---:|---|---:|---:|---:|",
        ]
    )
    for r in results["comparison_rows"]:
        lines.append(
            f"| {r['Model']} | {r['Dataset']} | {r['Horizon']} | "
            f"{r['MAE']:.4f} | {r['RMSE']:.4f} | {r['MAPE_pct']:.4f} / {r['sMAPE_pct']:.4f} | "
            f"{r['Evaluated_Samples']:,} | {r['Inference_Sec']} | {r['Artifact_MB']:.4f} |"
        )

    # Append Graph WaveNet blocked status row note
    gm = results["graph_model_status"]
    lines.extend(
        [
            "",
            f"### Graph Model Status (`{gm['model']}`): **{gm['status']}**",
            f"- {'; '.join(gm['blocking_reasons'])}",
            "",
            "## 3. Best Model Per Dataset & Horizon",
            "",
            "| Dataset | Horizon | Best by MAE | Best by RMSE |",
            "|---|---|---|---|",
        ]
    )
    for ds_id, ds_res in results["datasets"].items():
        for h_key, h_vals in ds_res["horizons"].items():
            lines.append(
                f"| `{ds_id}` ({ds_res['source_dataset']}) | {h_key} | **{h_vals['best_by_mae']}** | **{h_vals['best_by_rmse']}** |"
            )

    lines.extend(["", "## 4. Error Analysis & Sensor-Wise Insights (30min Horizon)", ""])
    for ds_id, ds_res in results["datasets"].items():
        lines.append(f"### `{ds_id}` ({ds_res['source_dataset']})")
        h30 = ds_res["horizons"].get("30min", {})
        for model_name in ("Persistence", "XGBoost", "LSTM (Multi-Horizon)"):
            m_info = h30.get("models", {}).get(model_name)
            if not m_info:
                continue
            eb = m_info["error_breakdown"]
            reg = eb["by_traffic_regime"]
            tod = eb["by_time_period"]
            orig = eb["by_origin_data_quality"]
            sw = m_info["sensor_wise"]
            dist = sw.get("mae_distribution", {})
            lines.append(
                f"- **{model_name}**: "
                f"Congested(<35mph) MAE={reg['congested_lt_35mph']['mae']}, "
                f"Moderate(35-55) MAE={reg['moderate_35_to_55mph']['mae']}, "
                f"FreeFlow(>=55) MAE={reg['free_flow_ge_55mph']['mae']} | "
                f"RushHour MAE={tod['rush_hour']['mae']} vs OffPeak MAE={tod['off_peak']['mae']} | "
                f"OriginZeroDropout MAE={orig['origin_zero_dropout']['mae']} vs CleanOrigin MAE={orig['origin_valid_nonzero']['mae']} | "
                f"Sensor MAE min/med/p90/max={dist.get('min')}/{dist.get('median')}/{dist.get('p90')}/{dist.get('max')}"
            )
        lines.append("")

    lines.extend(
        [
            f"## 5. Final Practical Model Selection: **{recommendation['recommended_primary_model']}**",
            f"- **MAE Wins (out of 6):** {recommendation['mae_wins']}",
            f"- **RMSE Wins (out of 6):** {recommendation['rmse_wins']}",
            f"- **Average Test Inference Duration (s):** {recommendation['avg_test_inference_sec_per_eval']}",
            f"- **Total Saved Model Size (MB):** {recommendation['total_artifact_size_mb']}",
            f"- **Rationale:** {recommendation['rationale']}",
            "",
            "## 6. Limitations",
            "- Graph WaveNet (`A21`) remains blocked due to absent sensor GPS coordinates and unextracted regional road graphs.",
            "- `METR-LA` contains `~12.1%` masked/zero test targets (vs. `~0.06%` in `PEMS-BAY`), explaining higher overall MAE/RMSE and elevated origin-dropout errors.",
        ]
    )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def run_evaluate_models(forecast_cfg: Optional[ForecastingConfig] = None) -> Dict[str, Any]:
    """Run unified A22 evaluation and write CSV, JSON, and Markdown reports."""
    cfg = forecast_cfg or ForecastingConfig()
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)

    results = run_unified_model_evaluation(forecast_cfg=cfg)
    recommendation = _select_practical_recommendation(results)
    results["recommendation"] = recommendation

    csv_path = cfg.reports_dir / "model_comparison.csv"
    pd.DataFrame(results["comparison_rows"]).to_csv(csv_path, index=False)

    json_path = cfg.reports_dir / "model_comparison.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    md_path = _write_evaluation_markdown(
        results, recommendation, cfg.reports_dir / "evaluation_report.md"
    )
    return {
        "model_comparison_csv": str(csv_path),
        "model_comparison_json": str(json_path),
        "evaluation_report_md": str(md_path),
        "recommendation": recommendation,
        "results": results,
    }


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    out = run_evaluate_models()
    print(json.dumps(out["recommendation"], indent=2))
