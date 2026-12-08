"""ROADGUARD — Local ML Demonstration Dashboard (Streamlit).

Lightweight independent UI over ROADGUARD's real trained models, inference engines,
and Group A held-out evaluation reports (no FastAPI/DB/RAG/Next.js required).

Run locally:
    streamlit run dashboard/ml_dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

import altair as alt
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.dashboard_service import (  # noqa: E402
    DEFAULT_EVALUATION_REPORTS_DIR,
    DashboardDataError,
    get_risk_schema_metadata,
    get_risk_test_split_count,
    get_traffic_eval_metrics,
    get_traffic_split_info,
    load_evaluation_report_safe,
    load_overview_summary,
    run_accident_risk_demo,
    run_anomaly_detection_demo,
    run_traffic_forecast_demo,
)
from training.ml_runner import _sample_anomaly_payload, _sample_traffic_payload  # noqa: E402

st.set_page_config(
    page_title="ROADGUARD ML Demonstration Dashboard",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean technical typography & spacing without unnecessary decorative chrome
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background-color: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 6px;
        padding: 0.75rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _provenance_banner(source_tag: str) -> None:
    if "HELD_OUT_TEST" in source_tag:
        st.info(
            "**Source: `HELD_OUT_TEST_SAMPLE`** — Real observations sliced from held-out chronological/stratified test splits with genuine saved-model inference."
        )
    elif "DEMONSTRATION_INPUT" in source_tag:
        st.warning(
            "**Source: `DEMONSTRATION_INPUT (REAL MODEL)`** — Documented demonstration payload scored by the real trained model (not a held-out test dataset score)."
        )
    else:
        st.success(
            "**Source: `NEW_USER_PREDICTION (REAL MODEL)`** — Newly generated prediction from custom user-supplied inputs (kept strictly separate from historical test evaluation metrics)."
        )


def _render_image_if_present(path_str: Optional[str], caption: str) -> None:
    if path_str and Path(path_str).exists():
        st.image(path_str, caption=caption, use_container_width=True)
    else:
        st.caption(f"Plot unavailable: `{path_str}`")


# ==============================================================================
# PAGE 1 — ML OVERVIEW
# ==============================================================================


def render_page_overview() -> None:
    st.title("ROADGUARD ML System Overview")
    st.caption(
        "Live inspection of ROADGUARD model registry (`MODEL_CARD_ENTRIES`, `ArtifactManager`), "
        "dataset splits, blocked candidates, and Group A evaluation status."
    )

    try:
        overview = load_overview_summary()
    except Exception as exc:
        st.error(f"Failed to inspect repository model inventory: {exc}")
        return

    counts = overview["counts"]
    if not overview["evaluation_report_available"]:
        st.warning(overview["evaluation_report_error"])

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Models Implemented", counts["total_implemented"], help="Entries in MODEL_CARD_ENTRIES")
    c2.metric("Trained Binary Models", f"{counts['total_trained']} ({counts['valid_artifact_bundles']}/{counts['total_artifact_bundles']} bundles)")
    c3.metric("Inference-Ready (Primary)", counts["total_primary_inference"], help=f"{counts['total_callable_in_dashboard']} callable in Dashboard/CLI including comparators")
    c4.metric("Models Evaluated", counts["total_evaluated"])
    c5.metric("Blocked / Excluded", counts["total_blocked_or_excluded"], delta="Graph & non-selected", delta_color="off")

    st.markdown(f"**Last Evaluation Recorded (UTC):** `{overview['last_evaluation_utc'] or 'Not available'}`")

    st.subheader("Model Inventory")
    inv_df = pd.DataFrame(overview["inventory_rows"])[
        ["Model", "Task", "Status", "Evaluation", "Inference", "Artifacts"]
    ]
    st.dataframe(inv_df, use_container_width=True, hide_index=True)

    st.subheader("Blocked / Excluded Candidate Models")
    st.dataframe(pd.DataFrame(overview["blocked_rows"]), use_container_width=True, hide_index=True)

    st.subheader("Available Datasets & Split Status")
    ds_df = pd.DataFrame(overview["dataset_status"])
    st.dataframe(ds_df, use_container_width=True, hide_index=True)


# ==============================================================================
# PAGE 2 — TRAFFIC FORECASTING
# ==============================================================================


def render_page_traffic() -> None:
    st.title("Traffic Speed Forecasting")
    st.caption(
        "Short-term multi-horizon speed prediction (`15m`, `30m`, `60m`) via saved XGBoost, LSTM, and Persistence modules. "
        "Sensors carry verified IDs without road-segment geocoding (`0/532`)."
    )

    eval_report = load_evaluation_report_safe()

    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    with col_cfg1:
        model_id = st.selectbox(
            "Forecasting Model",
            ["xgboost", "lstm", "persistence", "graph_wavenet"],
            index=0,
            format_func=lambda x: {
                "xgboost": "XGBoost (Primary Inference)",
                "lstm": "LSTM Multi-Horizon (Research Comparator)",
                "persistence": "Persistence (Analytical Baseline)",
                "graph_wavenet": "Graph WaveNet (BLOCKED in A21)",
            }[x],
        )
    with col_cfg2:
        dataset_id = st.selectbox("Dataset", ["metr_la", "pems_bay"], index=0)
    with col_cfg3:
        horizon = st.selectbox("Forecast Horizon (minutes)", [15, 30, 60], index=0)

    if model_id == "graph_wavenet":
        st.error(
            "Graph WaveNet (A21) is **BLOCKED / NOT IMPLEMENTED**: 0/532 sensor GPS coordinates exist, "
            "OSMnx `road_network` extraction is missing, and zero trained checkpoints exist. "
            "Please select `XGBoost`, `LSTM`, or `Persistence`."
        )
        return

    # Show reported held-out evaluation metrics for selection
    rep_m = get_traffic_eval_metrics(eval_report, dataset_id, model_id, int(horizon))
    st.subheader("Held-Out Test Evaluation Metrics (Group A Final Report)")
    if rep_m:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Test MAE", f"{rep_m['mae']:.4f} mph")
        m2.metric("Test RMSE", f"{rep_m['rmse']:.4f} mph")
        m3.metric("Test R²", f"{rep_m['r2']:.4f}")
        m4.metric("Test MAPE", f"{rep_m['mape_pct']:.2f}%" if rep_m.get("mape_pct") is not None else "N/A")
    else:
        st.warning("Evaluation report metrics unavailable for this selection.")

    st.divider()
    st.subheader("Run Local Traffic Inference")

    input_mode = st.radio(
        "Observation Source",
        ["Held-Out Test Sequence (Real Telemetry)", "Documented Demo / Custom JSON Sequence"],
        horizontal=True,
    )

    result: Optional[Dict[str, Any]] = None
    if input_mode.startswith("Held-Out"):
        try:
            bounds = get_traffic_split_info(dataset_id)
        except DashboardDataError as exc:
            st.error(str(exc))
            return

        c1, c2, c3 = st.columns(3)
        t_idx = c1.number_input("Test Origin Offset", min_value=0, max_value=bounds["max_origins"] - 1, value=0, step=1)
        s_idx = c2.number_input("Sensor Index", min_value=0, max_value=bounds["num_sensors"] - 1, value=0, step=1)
        w_len = c3.slider("Sequence Length (5-min steps)", min_value=1, max_value=48, value=16)

        if st.button("Run Forecasting Inference", type="primary") or "traffic_last_result" not in st.session_state:
            with st.spinner(f"Running {model_id} inference on {dataset_id}..."):
                try:
                    result = run_traffic_forecast_demo(
                        dataset_id=dataset_id,
                        model_id=model_id,
                        horizon_minutes=int(horizon),
                        mode="held_out_test",
                        test_index=int(t_idx),
                        sensor_index=int(s_idx),
                        window_len=int(w_len),
                    )
                    st.session_state["traffic_last_result"] = result
                except DashboardDataError as exc:
                    st.error(str(exc))
                    return
        else:
            result = st.session_state.get("traffic_last_result")
    else:
        sample = _sample_traffic_payload(dataset_id)
        use_demo_or_custom = st.checkbox("Use Documented Demonstration Sequence (`DEMONSTRATION_INPUT`)", value=True)
        raw_text = st.text_area(
            "Input JSON (`ForecastRequest`: 12 continuous 5-min steps required)",
            value=json.dumps(sample, indent=2),
            height=240,
            disabled=use_demo_or_custom,
        )
        if st.button("Run Custom Sequence Prediction", type="primary"):
            with st.spinner(f"Running {model_id} on user sequence..."):
                try:
                    payload = sample if use_demo_or_custom else json.loads(raw_text)
                    result = run_traffic_forecast_demo(
                        dataset_id=dataset_id,
                        model_id=model_id,
                        horizon_minutes=int(horizon),
                        mode="demo_sample" if use_demo_or_custom else "user_input",
                        user_payload=payload,
                    )
                    st.session_state["traffic_last_result"] = result
                except json.JSONDecodeError as exc:
                    st.error(f"Invalid JSON input: {exc}")
                    return
                except DashboardDataError as exc:
                    st.error(str(exc))
                    return
        else:
            cached = st.session_state.get("traffic_last_result")
            if cached and cached.get("dataset_id") == dataset_id:
                result = cached

    if result:
        _provenance_banner(result["data_source"])
        recs = result["records"]
        latest = recs[-1]
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Model", f"{result['model_name']}", help=result["model_version"])
        k2.metric("Sensor / Horizon", f"{result['sensor_id']} (+{result['horizon_minutes']}m)")
        k3.metric("Predicted Speed", f"{latest['predicted_speed_mph']:.2f} mph")
        k4.metric("Actual Target", f"{latest['actual_target_speed_mph']:.2f} mph" if latest.get("actual_target_speed_mph") is not None else "N/A (Live Input)")
        k5.metric("Abs Error (Latest)", f"{latest['abs_error_mph']:.2f} mph" if latest.get("abs_error_mph") is not None else "N/A")

        df_recs = pd.DataFrame(recs)
        if result["slice_metrics"]:
            sm = result["slice_metrics"]
            st.caption(
                f"Live Held-Out Slice Summary (`n_valid={sm['evaluated_count']}`): "
                f"MAE=`{sm['mae']:.4f}` mph | RMSE=`{sm['rmse']:.4f}` mph | MAPE=`{sm.get('mape_pct', 'N/A')}%`"
            )

        if result["history_df"] is not None and not result["history_df"].empty:
            hist_plot = result["history_df"].assign(Series="Input History Speed (mph)").rename(columns={"observed_speed_mph": "Speed (mph)"})
            fut_plot = pd.DataFrame([{
                "timestamp": pd.Timestamp(latest["forecast_timestamp"]),
                "Speed (mph)": latest["predicted_speed_mph"],
                "Series": f"Predicted (+{horizon}m)",
            }])
            chart_df = pd.concat([hist_plot[["timestamp", "Speed (mph)", "Series"]], fut_plot], ignore_index=True)
            chart = (
                alt.Chart(chart_df)
                .mark_line(point=True)
                .encode(
                    x=alt.X("timestamp:T", title="Timestamp"),
                    y=alt.Y("Speed (mph):Q", title="Speed (mph)"),
                    color="Series:N",
                    tooltip=["timestamp:T", "Series:N", "Speed (mph):Q"],
                )
                .properties(title="Input Observation Window & Generated Forecast Point", height=320)
                .interactive()
            )
            st.altair_chart(chart, use_container_width=True)
        elif "actual_target_speed_mph" in df_recs.columns:
            long_df = df_recs.melt(
                id_vars=["forecast_timestamp"],
                value_vars=["actual_target_speed_mph", "predicted_speed_mph"],
                var_name="Series",
                value_name="Speed (mph)",
            ).dropna()
            chart_ap = (
                alt.Chart(long_df)
                .mark_line(point=True)
                .encode(
                    x=alt.X("forecast_timestamp:T", title="Target Timestamp"),
                    y=alt.Y("Speed (mph):Q", title="Speed (mph)"),
                    color="Series:N",
                    tooltip=["forecast_timestamp:T", "Series:N", "Speed (mph):Q"],
                )
                .properties(title="Held-Out Actual vs. Predicted Traffic Speed", height=320)
                .interactive()
            )
            st.altair_chart(chart_ap, use_container_width=True)

            err_df = df_recs.dropna(subset=["signed_error_mph"])
            if not err_df.empty:
                chart_err = (
                    alt.Chart(err_df)
                    .mark_bar()
                    .encode(
                        x=alt.X("forecast_timestamp:T", title="Target Timestamp"),
                        y=alt.Y("signed_error_mph:Q", title="Prediction Error (Pred - Actual, mph)"),
                        color=alt.condition(alt.datum.signed_error_mph >= 0, alt.value("#2563eb"), alt.value("#dc2626")),
                        tooltip=["forecast_timestamp:T", "predicted_speed_mph:Q", "actual_target_speed_mph:Q", "signed_error_mph:Q"],
                    )
                    .properties(title="Stepwise Prediction Error (Residuals)", height=260)
                    .interactive()
                )
                st.altair_chart(chart_err, use_container_width=True)

        with st.expander("Inspect Prediction Table & Evaluation Plots"):
            st.dataframe(df_recs, use_container_width=True, hide_index=True)
            plots = eval_report.get("plots", {})
            _render_image_if_present(plots.get("traffic_actual_vs_predicted"), "Report Plot: Actual vs Predicted (Full Test Split)")
            _render_image_if_present(plots.get("traffic_residual_error_distribution"), "Report Plot: Residual Error Distribution")


# ==============================================================================
# PAGE 3 — ACCIDENT RISK
# ==============================================================================


def render_page_accident_risk() -> None:
    st.title("Scenario-Based Accident Risk Prediction")
    st.warning(
        "**Statistical Estimate Disclaimer (`NOT_CALIBRATED`):** These models output uncalibrated relative propensity "
        "scores within a clean Kaggle road-scenario distribution (`n=118` held-out test rows). "
        "They are **NOT calibrated crash probabilities** and **NOT definitive safety assessments**."
    )

    eval_report = load_evaluation_report_safe()
    schema_meta = get_risk_schema_metadata()

    c1, c2 = st.columns([2, 1])
    model_id = c1.selectbox(
        "Accident Risk Model",
        ["logistic_regression", "random_forest", "xgboost"],
        index=0,
        format_func=lambda x: {
            "logistic_regression": "logistic_regression (Primary A27 Selected — A26.1.0-logreg)",
            "random_forest": "random_forest (Comparator — A26.1.0-rf)",
            "xgboost": "xgboost (Comparator — A26.1.0-xgb)",
        }[x],
    )
    threshold = c2.slider("Decision Threshold", min_value=0.10, max_value=0.90, value=0.40 if model_id == "logistic_regression" else 0.50, step=0.05)

    # Display held-out test metrics cleanly
    matched_eval = None
    for rec in eval_report.get("accident_risk", []):
        if rec.get("model_name") == model_id:
            matched_eval = rec
            break

    st.subheader("Held-Out Test Evaluation Metrics (`n=118`, `35+ / 83-`)")
    if matched_eval:
        m = matched_eval["metrics"]
        r1, r2, r3, r4, r5, r6, r7 = st.columns(7)
        r1.metric("Accuracy", f"{m['accuracy']:.4f}")
        r2.metric("Bal. Accuracy", f"{m['balanced_accuracy']:.4f}")
        r3.metric("Precision", f"{m['precision']:.4f}")
        r4.metric("Recall", f"{m['recall']:.4f}")
        r5.metric("F1-Score", f"{m['f1_score']:.4f}")
        r6.metric("ROC-AUC", f"{m['roc_auc']:.4f}")
        r7.metric("PR-AUC", f"{m['pr_auc']:.4f}")
    else:
        st.warning("Accident risk evaluation metrics unavailable.")

    st.divider()
    st.subheader("Run Scenario Risk Inference")
    mode = st.radio(
        "Input Source",
        ["Interactive Scenario Form / Demo Input", "Held-Out Test Row (test.parquet)"],
        horizontal=True,
    )

    pred_out: Optional[Dict[str, Any]] = None
    if mode.startswith("Interactive"):
        cats = schema_meta["categorical_options"]
        demo = schema_meta["demo_sample"]
        with st.form("risk_scenario_form"):
            f1, f2, f3 = st.columns(3)
            weather = f1.selectbox("Weather", cats["Weather"], index=cats["Weather"].index(demo["Weather"]))
            road_type = f2.selectbox("Road_Type", cats["Road_Type"], index=cats["Road_Type"].index(demo["Road_Type"]))
            time_of_day = f3.selectbox("Time_of_Day", cats["Time_of_Day"], index=cats["Time_of_Day"].index(demo["Time_of_Day"]))

            f4, f5, f6 = st.columns(3)
            road_cond = f4.selectbox("Road_Condition", cats["Road_Condition"], index=cats["Road_Condition"].index(demo["Road_Condition"]))
            veh_type = f5.selectbox("Vehicle_Type", cats["Vehicle_Type"], index=cats["Vehicle_Type"].index(demo["Vehicle_Type"]))
            light_cond = f6.selectbox("Road_Light_Condition", cats["Road_Light_Condition"], index=cats["Road_Light_Condition"].index(demo["Road_Light_Condition"]))

            f7, f8, f9 = st.columns(3)
            density = f7.number_input("Traffic_Density (0-3)", min_value=0.0, max_value=3.0, value=float(demo["Traffic_Density"]), step=1.0)
            speed_lim = f8.number_input("Speed_Limit (10-250)", min_value=10.0, max_value=250.0, value=float(demo["Speed_Limit"]), step=5.0)
            num_veh = f9.number_input("Number_of_Vehicles (1-50)", min_value=1.0, max_value=50.0, value=float(demo["Number_of_Vehicles"]), step=1.0)

            f10, f11, f12 = st.columns(3)
            alcohol = f10.selectbox("Driver_Alcohol (0 or 1)", [0.0, 1.0], index=0)
            age = f11.number_input("Driver_Age (16-100)", min_value=16.0, max_value=100.0, value=float(demo["Driver_Age"]), step=1.0)
            exp = f12.number_input("Driver_Experience (0-80)", min_value=0.0, max_value=80.0, value=float(demo["Driver_Experience"]), step=1.0)

            submitted = st.form_submit_button("Run Risk Inference", type="primary")

        if submitted or "risk_last_result" not in st.session_state:
            scenario = {
                "Weather": weather,
                "Road_Type": road_type,
                "Time_of_Day": time_of_day,
                "Traffic_Density": float(density),
                "Speed_Limit": float(speed_lim),
                "Number_of_Vehicles": float(num_veh),
                "Driver_Alcohol": float(alcohol),
                "Road_Condition": road_cond,
                "Vehicle_Type": veh_type,
                "Driver_Age": float(age),
                "Driver_Experience": float(exp),
                "Road_Light_Condition": light_cond,
            }
            with st.spinner(f"Scoring scenario with {model_id}..."):
                try:
                    pred_out = run_accident_risk_demo(
                        model_id=model_id,
                        threshold=float(threshold),
                        mode="demo_sample" if not submitted else "user_input",
                        scenario_payload=scenario,
                    )
                    st.session_state["risk_last_result"] = pred_out
                except DashboardDataError as exc:
                    st.error(str(exc))
                    return
        else:
            pred_out = st.session_state.get("risk_last_result")
    else:
        try:
            n_test = get_risk_test_split_count()
        except Exception as exc:
            st.error(f"Failed to load risk test split: {exc}")
            return
        row_idx = st.number_input("Test Split Row Index", min_value=0, max_value=n_test - 1, value=0, step=1)
        if st.button("Run Held-Out Test Row Inference", type="primary") or "risk_last_result" not in st.session_state:
            with st.spinner(f"Evaluating row {row_idx} with {model_id}..."):
                try:
                    pred_out = run_accident_risk_demo(
                        model_id=model_id,
                        threshold=float(threshold),
                        mode="held_out_test",
                        test_index=int(row_idx),
                    )
                    st.session_state["risk_last_result"] = pred_out
                except DashboardDataError as exc:
                    st.error(str(exc))
                    return
        else:
            pred_out = st.session_state.get("risk_last_result")

    if pred_out:
        _provenance_banner(pred_out["data_source"])
        p1, p2, p3, p4, p5 = st.columns(5)
        p1.metric("Predicted Class", str(pred_out["predicted_class"]), help=f"Threshold={pred_out['decision_threshold']:.2f}")
        p2.metric("Relative Risk Score", f"{pred_out['relative_risk_score']:.4f}", delta="Uncalibrated", delta_color="off")
        p3.metric("Risk Category", pred_out["risk_category"])
        p4.metric("Model Version", pred_out["model_version"])
        p5.metric("Actual Test Label", str(pred_out["actual_label"]) if pred_out.get("actual_label") is not None else "N/A")

        with st.expander("Prediction Metadata & Calibration Warnings"):
            st.json({
                "model_name": pred_out["model_name"],
                "model_version": pred_out["model_version"],
                "calibration_status": pred_out["calibration_status"],
                "target_definition": pred_out["target_definition"],
                "warnings": pred_out["warnings"],
            })

    st.subheader("Confusion Matrix & Evaluation Diagnostics")
    if matched_eval:
        cm = matched_eval["metrics"]["confusion_matrix"]
        cm_df = pd.DataFrame(
            [
                {"Actual": "Negative (0)", "Predicted": "Negative (0)", "Count": cm[0][0]},
                {"Actual": "Negative (0)", "Predicted": "Positive (1)", "Count": cm[0][1]},
                {"Actual": "Positive (1)", "Predicted": "Negative (0)", "Count": cm[1][0]},
                {"Actual": "Positive (1)", "Predicted": "Positive (1)", "Count": cm[1][1]},
            ]
        )
        col_cm, col_plots = st.columns([1, 2])
        with col_cm:
            cm_chart = (
                alt.Chart(cm_df)
                .mark_rect()
                .encode(
                    x=alt.X("Predicted:N"),
                    y=alt.Y("Actual:N"),
                    color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues")),
                    tooltip=["Actual", "Predicted", "Count"],
                )
                .properties(title=f"Confusion Matrix ({model_id} @ th={matched_eval['metrics']['threshold']:.2f})", height=260)
            )
            cm_text = cm_chart.mark_text(baseline="middle", fontSize=16).encode(
                text="Count:Q",
                color=alt.value("black"),
            )
            st.altair_chart(cm_chart + cm_text, use_container_width=True)
        with col_plots:
            plots = eval_report.get("plots", {})
            c_p1, c_p2 = st.columns(2)
            with c_p1:
                _render_image_if_present(plots.get("accident_risk_roc_curves"), "ROC Curves (Held-Out Test)")
            with c_p2:
                _render_image_if_present(plots.get("accident_risk_pr_curves"), "Precision-Recall Curves")


# ==============================================================================
# PAGE 4 — ANOMALY DETECTION
# ==============================================================================


def render_page_anomaly() -> None:
    st.title("Traffic Anomaly Detection")
    st.warning(
        "**Unsupervised Deviation Monitoring (`0` Verified Crash Labels):** Flagged anomalies represent unusual "
        "speed drops relative to trained sensor-hour baselines (`STATISTICAL_ANOMALY` / `POSSIBLE_TRAFFIC_DISRUPTION`). "
        "They are **NOT confirmed incidents or accidents**. Zero-speed dropouts are excluded as `SENSOR_OUTAGE_EXCLUDED`."
    )

    eval_report = load_evaluation_report_safe()

    c1, c2 = st.columns(2)
    model_id = c1.selectbox(
        "Anomaly Detector",
        ["isolation_forest", "conditional_z_baseline", "autoencoder", "local_outlier_factor"],
        index=0,
        format_func=lambda x: {
            "isolation_forest": "isolation_forest (Primary A30/A31 Selected)",
            "conditional_z_baseline": "conditional_z_baseline (Train-Calibrated Reference)",
            "autoencoder": "autoencoder (Dense AE Comparator)",
            "local_outlier_factor": "local_outlier_factor (Novelty Comparator)",
        }[x],
    )
    dataset_id = c2.selectbox("Telemetry Dataset", ["metr_la", "pems_bay"], index=0)

    input_mode = st.radio(
        "Telemetry Source",
        ["Held-Out Test Telemetry Window", "Documented Abrupt-Drop Demo / Custom JSON"],
        horizontal=True,
    )

    anom_res: Optional[Dict[str, Any]] = None
    if input_mode.startswith("Held-Out"):
        try:
            bounds = get_traffic_split_info(dataset_id)
        except DashboardDataError as exc:
            st.error(str(exc))
            return

        p1, p2, p3 = st.columns(3)
        t_idx = p1.number_input("Test Start Offset", min_value=0, max_value=bounds["test_total_steps"] - 1, value=0, step=1)
        s_idx = p2.number_input("Sensor Index", min_value=0, max_value=bounds["num_sensors"] - 1, value=0, step=1)
        w_steps = p3.slider("Window Steps (5-min)", min_value=12, max_value=144, value=48, step=12)

        if st.button("Run Anomaly Detection", type="primary") or "anom_last_result" not in st.session_state:
            with st.spinner(f"Scoring {w_steps} steps with {model_id} on {dataset_id}..."):
                try:
                    anom_res = run_anomaly_detection_demo(
                        dataset_id=dataset_id,
                        model_id=model_id,
                        mode="held_out_test",
                        test_index=int(t_idx),
                        sensor_index=int(s_idx),
                        window_steps=int(w_steps),
                    )
                    st.session_state["anom_last_result"] = anom_res
                except DashboardDataError as exc:
                    st.error(str(exc))
                    return
        else:
            anom_res = st.session_state.get("anom_last_result")
    else:
        sample = _sample_anomaly_payload(dataset_id)
        use_demo = st.checkbox("Use Documented `-25 mph` Shock Sequence (`DEMONSTRATION_INPUT`)", value=True)
        raw_txt = st.text_area(
            "Input JSON (`observations` array with >= 3 sequential steps)",
            value=json.dumps(sample, indent=2),
            height=220,
            disabled=use_demo,
        )
        if st.button("Run Custom Anomaly Detection", type="primary"):
            with st.spinner(f"Scoring sequence with {model_id}..."):
                try:
                    payload = sample if use_demo else json.loads(raw_txt)
                    anom_res = run_anomaly_detection_demo(
                        dataset_id=dataset_id,
                        model_id=model_id,
                        mode="demo_sample" if use_demo else "user_input",
                        user_payload=payload,
                    )
                    st.session_state["anom_last_result"] = anom_res
                except json.JSONDecodeError as exc:
                    st.error(f"Invalid JSON input: {exc}")
                    return
                except DashboardDataError as exc:
                    st.error(str(exc))
                    return
        else:
            cached = st.session_state.get("anom_last_result")
            if cached and cached.get("dataset_id") == dataset_id:
                anom_res = cached

    if anom_res:
        _provenance_banner(anom_res["data_source"])
        latest = anom_res["latest_event"]
        obs = latest.get("traffic_observation", {})
        sc_val = latest.get("anomaly_score")
        th_val = anom_res.get("threshold")

        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Latest Score", f"{sc_val:.4f}" if sc_val is not None else "None (outage)")
        k2.metric("Train p99 Threshold", f"{th_val:.4f}" if th_val is not None else "N/A")
        k3.metric("Latest Status", latest.get("detection_status", "N/A"))
        k4.metric("Sensor ID", f"{anom_res['sensor_id']}")
        k5.metric("Latest Speed", f"{obs.get('traffic_speed_mph')} mph")
        k6.metric("Flagged in Window", f"{anom_res['anomaly_count']}/{anom_res['valid_steps']} ({anom_res['anomaly_proportion_pct']:.1f}%)")
        st.caption(f"Latest Observation Timestamp: `{latest.get('timestamp')}` | Model Version: `{anom_res['model_version']}`")

        tl_df = anom_res["timeline_df"]
        score_df = tl_df.dropna(subset=["anomaly_score"])

        col_tl, col_dist = st.columns([2, 1])
        with col_tl:
            if not score_df.empty:
                base = alt.Chart(score_df).encode(x=alt.X("timestamp:T", title="Timestamp"))
                score_line = base.mark_line(color="#2563eb").encode(
                    y=alt.Y("anomaly_score:Q", title="Anomaly Score"),
                    tooltip=["timestamp:T", "speed_mph:Q", "anomaly_score:Q", "status:N"],
                )
                flag_pts = base.mark_circle(size=70).encode(
                    y="anomaly_score:Q",
                    color=alt.condition(alt.datum.is_flagged, alt.value("#dc2626"), alt.value("#2563eb")),
                    tooltip=["timestamp:T", "speed_mph:Q", "anomaly_score:Q", "status:N"],
                )
                th_rule = alt.Chart(pd.DataFrame({"th": [th_val]})).mark_rule(color="#dc2626", strokeDash=[5, 4]).encode(y="th:Q")
                st.altair_chart((score_line + flag_pts + th_rule).properties(title="Detected Observation Score Timeline vs Threshold", height=300).interactive(), use_container_width=True)
            else:
                st.info("All steps in window were telemetry outages (`SENSOR_OUTAGE_EXCLUDED`).")

        with col_dist:
            if not score_df.empty:
                hist = (
                    alt.Chart(score_df)
                    .mark_bar(opacity=0.8)
                    .encode(
                        x=alt.X("anomaly_score:Q", bin=alt.Bin(maxbins=20), title="Anomaly Score"),
                        y=alt.Y("count()", title="Step Count"),
                    )
                    .properties(title="Window Score Distribution", height=300)
                )
                rule = alt.Chart(pd.DataFrame({"th": [th_val]})).mark_rule(color="#dc2626", strokeDash=[5, 4], size=2).encode(x="th:Q")
                st.altair_chart(hist + rule, use_container_width=True)

        spd_chart = (
            alt.Chart(tl_df)
            .mark_line(point=True, color="#0f766e")
            .encode(
                x=alt.X("timestamp:T", title="Timestamp"),
                y=alt.Y("speed_mph:Q", title="Observed Speed (mph)"),
                tooltip=["timestamp:T", "speed_mph:Q", "status:N"],
            )
            .properties(title="Observed Sensor Speed Timeline", height=230)
            .interactive()
        )
        st.altair_chart(spd_chart, use_container_width=True)

        with st.expander("Test-Split Distribution Plot & Raw Observation Events"):
            _render_image_if_present(eval_report.get("plots", {}).get("anomaly_score_distributions"), "Full Test Split Score Distributions & Train p99 Thresholds")
            st.dataframe(tl_df, use_container_width=True, hide_index=True)


# ==============================================================================
# PAGE 5 — MODEL PERFORMANCE
# ==============================================================================


def render_page_performance() -> None:
    st.title("Consolidated Model Performance (Held-Out Test Splits)")
    st.caption(
        "Cross-model evaluation metrics grouped strictly by task family (`backend/app/ml/evaluation/`). "
        "Regression, classification, and unsupervised anomaly metrics are never combined into a single composite score."
    )

    eval_report = load_evaluation_report_safe()
    if not eval_report.get("available"):
        st.error(eval_report.get("error", "Evaluation report unavailable."))
        return

    st.markdown(f"**Report Timestamp (UTC):** `{eval_report.get('generated_at_utc')}` | **Command:** `{eval_report.get('reproducibility_command')}`")

    # 1. Traffic Forecasting Section
    st.header("1. Traffic Forecasting Comparison (Regression)")
    t_recs = eval_report.get("traffic_forecasting", [])
    t_rows = []
    for r in t_recs:
        m = r["metrics"]
        t_rows.append({
            "Dataset": r["dataset_reference"],
            "Horizon (min)": r["horizon_minutes"],
            "Model": r["model_name"],
            "Version": r["model_version"],
            "MAE (mph)": m["mae"],
            "MSE": m["mse"],
            "RMSE (mph)": m["rmse"],
            "R2": m["r2"],
            "Explained Variance": m["explained_variance"],
            "MAPE (%)": m["mape_pct"],
        })
    t_df = pd.DataFrame(t_rows)
    if not t_df.empty:
        ds_filt = st.selectbox("Filter Traffic Dataset", ["All", "metr_la", "pems_bay"], index=0)
        view_t = t_df if ds_filt == "All" else t_df[t_df["Dataset"] == ds_filt]
        st.dataframe(view_t, use_container_width=True, hide_index=True)

        bar_t = (
            alt.Chart(view_t)
            .mark_bar()
            .encode(
                x=alt.X("Model:N", title="Model"),
                y=alt.Y("RMSE (mph):Q", title="Held-Out RMSE (mph)"),
                color="Model:N",
                column="Horizon (min):O",
                row="Dataset:N",
                tooltip=["Dataset", "Horizon (min)", "Model", "MAE (mph)", "RMSE (mph)", "R2", "MAPE (%)"],
            )
            .properties(title="Traffic Forecasting RMSE by Dataset & Horizon", height=180)
        )
        st.altair_chart(bar_t, use_container_width=False)
    st.info("**Blocked / Excluded:** `Graph WaveNet (A21)` was not evaluated (`0/532` GPS coordinates, missing `road_network/`).")

    # 2. Accident Risk Section
    st.header("2. Accident Risk Comparison (Classification, n=118 Test)")
    r_rows = []
    for r in eval_report.get("accident_risk", []):
        m = r["metrics"]
        r_rows.append({
            "Model": r["model_name"],
            "Version": r["model_version"],
            "Threshold": m["threshold"],
            "Accuracy": m["accuracy"],
            "Balanced Accuracy": m["balanced_accuracy"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "F1-Score": m["f1_score"],
            "ROC-AUC": m["roc_auc"],
            "PR-AUC": m["pr_auc"],
            "Brier Score": m["brier_score"],
        })
    r_df = pd.DataFrame(r_rows)
    if not r_df.empty:
        st.dataframe(r_df, use_container_width=True, hide_index=True)
        r_melt = r_df.melt(id_vars=["Model"], value_vars=["Accuracy", "F1-Score", "ROC-AUC", "PR-AUC"], var_name="Metric", value_name="Score")
        bar_r = (
            alt.Chart(r_melt)
            .mark_bar()
            .encode(
                x=alt.X("Model:N"),
                y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
                color="Model:N",
                column="Metric:N",
                tooltip=["Model", "Metric", "Score"],
            )
            .properties(title="Accident Risk Classification Metrics (Uncalibrated Models)", height=220)
        )
        st.altair_chart(bar_r, use_container_width=False)

    # 3. Anomaly Detection Section
    st.header("3. Anomaly Detection Comparison (Unsupervised Telemetry + Synthetic Benchmark)")
    st.caption(
        "Real `METR-LA` and `PEMS-BAY` telemetry contain zero incident/crash labels; "
        "accuracy/precision/recall/F1 are intentionally omitted rather than fabricated."
    )
    a_rows = []
    for r in eval_report.get("anomaly_detection_unsupervised", []):
        m = r["metrics"]
        d = m["score_distribution"]
        a_rows.append({
            "Dataset": r["dataset_reference"],
            "Model": r["model_name"],
            "Split": r["evaluation_split"],
            "Valid Obs": m["evaluated_count"],
            "Train p99 Threshold": m["selected_threshold"],
            "Flag Rate (%)": m["detection_flag_rate_pct"],
            "Benign >=55mph FP (%)": m["benign_false_positive_rate_pct"],
            "Abrupt-Drop Flag (%)": m["abrupt_drop_flag_rate_pct"],
            "Score p50": d["p50"],
            "Score p95": d["p95"],
            "Score p99": d["p99"],
        })
    if a_rows:
        st.dataframe(pd.DataFrame(a_rows), use_container_width=True, hide_index=True)

    syn_rows = []
    for ds_id, syn_block in eval_report.get("anomaly_controlled_synthetic_benchmark", {}).items():
        for m_id, vals in syn_block.get("models", {}).items():
            syn_rows.append({
                "Dataset": ds_id,
                "Model": m_id,
                "Control Mean": vals["control_mean_score"],
                "Control False Alarms (/5)": vals["control_false_alarms_5steps"],
                "-25mph Drop Score": vals["abrupt_drop_25mph_score"],
                "-25mph Detected": vals["abrupt_drop_detected"],
                "Sustained Ramp Flags (/6)": vals["sustained_ramp_flag_count_of_6"],
                "0.0mph Outage False Alarms": vals["outage_0mph_false_alarms"],
            })
    if syn_rows:
        with st.expander("Controlled Synthetic Perturbation Benchmark (Strictly Separated)"):
            st.dataframe(pd.DataFrame(syn_rows), use_container_width=True, hide_index=True)

    # 4. Plots & Report Artifact Links
    st.header("4. Generated Evaluation Plots & Reports")
    plots = eval_report.get("plots", {})
    p_col1, p_col2 = st.columns(2)
    with p_col1:
        _render_image_if_present(plots.get("traffic_model_comparison"), "Traffic Model Comparison")
        _render_image_if_present(plots.get("accident_risk_confusion_matrices"), "Accident Risk Confusion Matrices")
    with p_col2:
        _render_image_if_present(plots.get("anomaly_score_distributions"), "Anomaly Score Distributions")
        _render_image_if_present(plots.get("accident_risk_calibration_curves"), "Accident Risk Calibration Curves")

    st.subheader("Evaluation Report Artifacts (`reports/ml/evaluation/`)")
    report_files = [
        DEFAULT_EVALUATION_REPORTS_DIR / "FINAL_ML_PERFORMANCE_REPORT.md",
        DEFAULT_EVALUATION_REPORTS_DIR / "final_evaluation_results.json",
        DEFAULT_EVALUATION_REPORTS_DIR / "traffic_forecasting_metrics.csv",
        DEFAULT_EVALUATION_REPORTS_DIR / "accident_risk_metrics.csv",
        DEFAULT_EVALUATION_REPORTS_DIR / "anomaly_metrics.csv",
        DEFAULT_EVALUATION_REPORTS_DIR / "overall_model_comparison.csv",
    ]
    st.dataframe(
        pd.DataFrame([
            {"Artifact": p.name, "Present": p.exists(), "Local Path": str(p)}
            for p in report_files
        ]),
        use_container_width=True,
        hide_index=True,
    )


# ==============================================================================
# NAVIGATION SHELL
# ==============================================================================


PAGES = {
    "1. ML Overview": render_page_overview,
    "2. Traffic Forecasting": render_page_traffic,
    "3. Accident Risk": render_page_accident_risk,
    "4. Anomaly Detection": render_page_anomaly,
    "5. Model Performance": render_page_performance,
}


def main() -> None:
    st.sidebar.title("ROADGUARD ML")
    st.sidebar.caption("Local Demonstration Dashboard (HTTP/DB-Independent)")
    selected = st.sidebar.radio("Navigation", list(PAGES.keys()), index=0)
    st.sidebar.divider()
    st.sidebar.markdown(
        "**Runtime Notes**\n"
        "- Direct Python calls to `backend/app/ml/`\n"
        "- No backend API or database needed\n"
        "- `Graph WaveNet`: Blocked (`A21`)\n"
        "- `Accident Risk`: Uncalibrated scores"
    )
    PAGES[selected]()


if __name__ == "__main__":
    main()
