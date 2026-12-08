"""Generate ROADGUARD A33 SHAP global summaries, local examples, and plots cleanly."""

import json
from pathlib import Path
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.explainability import RoadguardExplainer  # noqa: E402
from backend.app.explainability.explainer import _extract_1d_shap  # noqa: E402
from backend.app.ml.accident_risk.inference import AccidentRiskRequest  # noqa: E402
from backend.app.ml.anomaly.events import AnomalyEventService  # noqa: E402
from backend.app.ml.anomaly.features import build_anomaly_feature_slice  # noqa: E402
from backend.app.ml.traffic.forecasting_data import DatasetPanel  # noqa: E402
from backend.app.ml.traffic.inference import ForecastRequest  # noqa: E402


REPORTS_DIR = PROJECT_ROOT / "reports" / "explainability"
PLOTS_DIR = REPORTS_DIR / "plots"


def _plot_global_bar_comparison(
    left_title: str,
    left_items: List,
    right_title: str,
    right_items: List,
    xlabel: str,
    suptitle: str,
    out_path: Path,
    top_k: int = 12,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5), dpi=160)
    for ax, title, items in (
        (axes[0], left_title, left_items[:top_k]),
        (axes[1], right_title, right_items[:top_k]),
    ):
        names = [x.feature_name for x in reversed(items)]
        vals = [x.mean_abs_shap for x in reversed(items)]
        colors = ["#1f77b4" if i < len(vals) - 3 else "#0d4f8b" for i in range(len(vals))]
        bars = ax.barh(names, vals, color=colors, edgecolor="#222222", linewidth=0.4)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.grid(axis="x", alpha=0.25, linestyle="--")
        ax.tick_params(axis="y", labelsize=8.5)
        for bar, v in zip(bars, vals):
            ax.text(v + (max(vals) * 0.015 if vals else 0.01), bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=8)
    fig.suptitle(suptitle, fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _plot_local_contributions(
    local_exp,
    title: str,
    subtitle: str,
    xlabel: str,
    out_path: Path,
    top_k: int = 12,
) -> None:
    items = list(local_exp.all_contributions[:top_k])
    items_rev = list(reversed(items))
    labels = [
        f"{c.feature_name} ({c.feature_value:.2f})" if c.feature_value is not None else c.feature_name
        for c in items_rev
    ]
    vals = [c.shap_value for c in items_rev]
    colors = ["#c0392b" if v < 0 else "#27ae60" for v in vals]

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=160)
    bars = ax.barh(labels, vals, color=colors, edgecolor="#222222", linewidth=0.4)
    ax.axvline(0.0, color="#111111", linewidth=1.0)
    ax.set_title(f"{title}\n{subtitle}", fontsize=10, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=9.5)
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    ax.tick_params(axis="y", labelsize=8.5)
    max_abs = max((abs(v) for v in vals), default=1.0)
    for bar, v in zip(bars, vals):
        offset = max_abs * 0.02 * (1 if v >= 0 else -1)
        ha = "left" if v >= 0 else "right"
        ax.text(v + offset, bar.get_y() + bar.get_height() / 2, f"{v:+.4f}", va="center", ha=ha, fontsize=8)
    ax.set_xlim(min(vals) - max_abs * 0.22, max(vals) + max_abs * 0.22)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    explainer = RoadguardExplainer(background_sample_size=400, random_state=42)

    summary_payload: Dict = {
        "schema_version": "A33.1.0",
        "model_support_matrix": explainer.get_model_support_matrix(),
        "traffic_forecasting": {},
        "accident_risk": {},
        "anomaly_detection": {},
        "plots": [],
    }

    # ------------------------------------------------------------------
    # 1. Traffic Forecasting XGBoost (METR-LA & PEMS-BAY across 15/30/60m)
    # ------------------------------------------------------------------
    for ds_id in ("metr_la", "pems_bay"):
        summary_payload["traffic_forecasting"][ds_id] = {}
        for horizon in (15, 30, 60):
            g_exp = explainer.explain_traffic_global(ds_id, horizon_minutes=horizon, sample_size=400)
            summary_payload["traffic_forecasting"][ds_id][f"{horizon}min"] = g_exp.to_dict()

    g_metr_15 = explainer.explain_traffic_global("metr_la", 15, sample_size=400)
    g_pems_15 = explainer.explain_traffic_global("pems_bay", 15, sample_size=400)
    p_traffic_global = PLOTS_DIR / "traffic_xgboost_global_shap.png"
    _plot_global_bar_comparison(
        "METR-LA XGBoost (15m Horizon)",
        list(g_metr_15.ranked_features),
        "PEMS-BAY XGBoost (15m Horizon)",
        list(g_pems_15.ranked_features),
        xlabel="mean(|SHAP value|) [mph]",
        suptitle="Traffic Speed Forecasting (A19/A23): Global TreeSHAP Importance (Train Sample, n=400)",
        out_path=p_traffic_global,
        top_k=12,
    )
    summary_payload["plots"].append(str(p_traffic_global.relative_to(PROJECT_ROOT)))

    # Beeswarm plot for METR-LA 15m
    bundle_m, exp_m = explainer._get_traffic_explainer("metr_la", 15)
    x_m_bg = explainer._sample_traffic_train_matrix("metr_la", bundle_m.scaler_params, bundle_m.zero_is_missing, sample_size=400)
    sv_m = exp_m(x_m_bg)
    plt.figure(figsize=(9.5, 5.5), dpi=160)
    shap.summary_plot(sv_m.values, x_m_bg, feature_names=list(bundle_m.feature_order), max_display=12, show=False)
    plt.title("METR-LA XGBoost (15m): TreeSHAP Summary Beeswarm (Scaled Inputs)", fontsize=10.5, fontweight="bold")
    p_traffic_bee = PLOTS_DIR / "traffic_xgboost_shap_beeswarm.png"
    plt.tight_layout()
    plt.savefig(p_traffic_bee, bbox_inches="tight")
    plt.close("all")
    summary_payload["plots"].append(str(p_traffic_bee.relative_to(PROJECT_ROOT)))

    # Local traffic example (first valid train/val morning segment from metr_la)
    with np.load(PROJECT_ROOT / "datasets/processed/traffic_forecasting/splits/metr_la_val.npz", allow_pickle=False) as d_val:
        sid = str(d_val["sensor_ids"][0])
        ts_list = [str(t) for t in d_val["timestamps"][20:35]]
        sp_list = [float(v) for v in d_val["raw_data"][20:35, 0, 0]]
    req_t = ForecastRequest(
        dataset_id="metr_la",
        sensor_id=sid,
        forecast_horizon_minutes=15,
        historical_observations=[{"timestamp": t, "traffic_speed": v} for t, v in zip(ts_list, sp_list)],
    )
    pred_t, loc_t = explainer.explain_traffic_local(req_t)
    summary_payload["traffic_forecasting"]["local_example"] = {
        "prediction": pred_t.to_dict(),
        "local_explanation": loc_t.to_dict(),
    }
    p_traffic_local = PLOTS_DIR / "traffic_xgboost_local_example.png"
    _plot_local_contributions(
        loc_t,
        title=f"Local Traffic Forecast Explanation: METR-LA Sensor {sid} (+15m)",
        subtitle=(
            f"Base E[f(x)]={loc_t.base_value:.2f} mph | Predicted={pred_t.predicted_value:.2f} mph | "
            f"ID={pred_t.prediction_id[:8]}"
        ),
        xlabel="SHAP contribution to predicted speed [mph] (scaled feature value shown)",
        out_path=p_traffic_local,
        top_k=10,
    )
    summary_payload["plots"].append(str(p_traffic_local.relative_to(PROJECT_ROOT)))

    # ------------------------------------------------------------------
    # 2. Accident Risk Classification (LogReg Selected + RF / XGBoost)
    # ------------------------------------------------------------------
    for m_id in ("logistic_regression", "random_forest", "xgboost"):
        g_r = explainer.explain_risk_global(model_id=m_id, sample_size=400)
        summary_payload["accident_risk"][m_id] = g_r.to_dict()

    g_lr = explainer.explain_risk_global("logistic_regression", sample_size=400)
    g_xgb = explainer.explain_risk_global("xgboost", sample_size=400)
    p_risk_global = PLOTS_DIR / "risk_global_shap.png"
    _plot_global_bar_comparison(
        "LogisticRegression (A27 Selected Primary, LinearSHAP)",
        list(g_lr.ranked_features),
        "XGBoost Comparator (TreeSHAP)",
        list(g_xgb.ranked_features),
        xlabel="mean(|SHAP value|) [log-odds]",
        suptitle="Accident Risk Baseline Models (A26–A28): Global SHAP Feature Importance (n=400)",
        out_path=p_risk_global,
        top_k=12,
    )
    summary_payload["plots"].append(str(p_risk_global.relative_to(PROJECT_ROOT)))

    # Risk beeswarm for selected LogisticRegression
    art_r, _, exp_lr, _, _ = explainer._get_risk_bundle("logistic_regression")
    x_r_bg = explainer._sample_risk_train_matrix(art_r.feature_schema, sample_size=400)
    sv_lr, _ = _extract_1d_shap(exp_lr(x_r_bg))
    plt.figure(figsize=(9.8, 5.5), dpi=160)
    shap.summary_plot(sv_lr, x_r_bg, feature_names=list(art_r.feature_schema), max_display=12, show=False)
    plt.title("Accident Risk LogisticRegression: LinearSHAP Beeswarm (Log-Odds, Uncalibrated)", fontsize=10, fontweight="bold")
    p_risk_bee = PLOTS_DIR / "risk_logreg_shap_beeswarm.png"
    plt.tight_layout()
    plt.savefig(p_risk_bee, bbox_inches="tight")
    plt.close("all")
    summary_payload["plots"].append(str(p_risk_bee.relative_to(PROJECT_ROOT)))

    # Local Risk scenario example
    req_r = AccidentRiskRequest(
        Weather="Foggy",
        Road_Type="Highway",
        Time_of_Day="Night",
        Traffic_Density=2.0,
        Speed_Limit=100.0,
        Number_of_Vehicles=4.0,
        Driver_Alcohol=1.0,
        Road_Condition="Wet",
        Vehicle_Type="Car",
        Driver_Age=24.0,
        Driver_Experience=2.0,
        Road_Light_Condition="No Light",
    )
    pred_r, loc_r = explainer.explain_risk_local(req_r, model_id="logistic_regression")
    summary_payload["accident_risk"]["local_example"] = {
        "prediction": pred_r.to_dict(),
        "local_explanation": loc_r.to_dict(),
    }
    p_risk_local = PLOTS_DIR / "risk_logreg_local_example.png"
    _plot_local_contributions(
        loc_r,
        title="Local Accident Risk Explanation: Selected LogisticRegression Scenario",
        subtitle=(
            f"Base log-odds={loc_r.base_value:+.3f} -> Output={loc_r.explained_output_value:+.3f} | "
            f"Score={pred_r.relative_risk_score:.3f} (NOT CALIBRATED)"
        ),
        xlabel="LinearSHAP contribution [log-odds relative risk propensity]",
        out_path=p_risk_local,
        top_k=10,
    )
    summary_payload["plots"].append(str(p_risk_local.relative_to(PROJECT_ROOT)))

    # ------------------------------------------------------------------
    # 3. Anomaly Detection IsolationForest (METR-LA & PEMS-BAY)
    # ------------------------------------------------------------------
    for ds_id in ("metr_la", "pems_bay"):
        g_a = explainer.explain_anomaly_global(dataset_id=ds_id, model_id="isolation_forest", sample_size=400)
        summary_payload["anomaly_detection"][ds_id] = g_a.to_dict()

    g_a_m = explainer.explain_anomaly_global("metr_la", sample_size=400)
    g_a_p = explainer.explain_anomaly_global("pems_bay", sample_size=400)
    p_anom_global = PLOTS_DIR / "anomaly_isoforest_global_shap.png"
    _plot_global_bar_comparison(
        "METR-LA IsolationForest (TreeSHAP Depth)",
        list(g_a_m.ranked_features),
        "PEMS-BAY IsolationForest (TreeSHAP Depth)",
        list(g_a_p.ranked_features),
        xlabel="mean(|SHAP depth contribution|) [tree edges]",
        suptitle="Traffic Anomaly Detection (A30/A32): IsolationForest Global TreeSHAP (n=400)",
        out_path=p_anom_global,
        top_k=10,
    )
    summary_payload["plots"].append(str(p_anom_global.relative_to(PROJECT_ROOT)))

    # Pick a genuine high-anomaly event from validation slice on METR-LA
    svc = AnomalyEventService("metr_la", "isolation_forest")
    b_iso = svc.load()
    with np.load(PROJECT_ROOT / "datasets/processed/traffic_forecasting/splits/metr_la_val.npz", allow_pickle=False) as d_val:
        panel_val = DatasetPanel(
            "metr_la",
            "METR-LA",
            pd.DatetimeIndex(d_val["timestamps"][:240]),
            tuple(str(s) for s in d_val["sensor_ids"]),
            tuple(str(f) for f in d_val["feature_names"]),
            d_val["raw_data"][:240],
            0,
        )
    feat_sl, valid_m, _ = build_anomaly_feature_slice(panel_val, 0, 240, b_iso["baseline_stats"])
    sub_f = feat_sl[15:]
    sub_m = valid_m[15:]
    scores_mat = np.full(sub_m.shape, -1.0, dtype=np.float64)
    scores_mat[sub_m] = -b_iso["estimator"].score_samples(sub_f[sub_m])
    t_rel, s_idx = np.unravel_index(int(np.argmax(scores_mat)), scores_mat.shape)
    t_abs = int(t_rel) + 15
    fvec_anom = feat_sl[t_abs, s_idx]
    ev_anom = svc.score_and_format_events(
        feature_matrix=fvec_anom.reshape(1, -1),
        sensor_ids=[panel_val.sensor_ids[s_idx]],
        timestamps=[panel_val.timestamps[t_abs]],
        observed_speeds_mph=[float(panel_val.data[t_abs, s_idx, 0])],
        consecutive_steps=[3],
    )[0]
    loc_a = explainer.explain_anomaly_local(ev_anom, fvec_anom)
    summary_payload["anomaly_detection"]["local_example"] = {
        "event": ev_anom.to_dict(),
        "local_explanation": loc_a.to_dict(),
    }
    p_anom_local = PLOTS_DIR / "anomaly_isoforest_local_example.png"
    _plot_local_contributions(
        loc_a,
        title=f"Local Anomaly Depth Explanation: METR-LA Sensor {ev_anom.sensor_id}",
        subtitle=(
            f"Base depth={loc_a.base_value:.2f} -> Expl depth={loc_a.explained_output_value:.2f} | "
            f"Score={ev_anom.anomaly_score:.3f} (Negative = shorter path = stronger anomaly)"
        ),
        xlabel="TreeSHAP contribution to leaf isolation depth [edges]",
        out_path=p_anom_local,
        top_k=10,
    )
    summary_payload["plots"].append(str(p_anom_local.relative_to(PROJECT_ROOT)))

    out_json = REPORTS_DIR / "global_explainability_summary.json"
    out_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"Saved explainability JSON to: {out_json}")
    print(f"Generated {len(summary_payload['plots'])} plots in {PLOTS_DIR}")


if __name__ == "__main__":
    main()
