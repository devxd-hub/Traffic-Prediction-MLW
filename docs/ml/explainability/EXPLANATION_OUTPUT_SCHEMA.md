# ROADGUARD — Standardized Explanation Output Schema (A36)

**Task:** Master Taskbook **A36 — Standardized Explanation Output**  
**Module:** `backend/app/explainability/output.py` (`StandardizedExplanation`, `StandardizedFeatureContribution`, `standardize_explanation`, `standardize_explanations`)  
**Schema Version:** `A36.1.0`  
**Status:** **IMPLEMENTED, TESTED & VERIFIED**

---

## 1. Purpose & Eligible Models

`StandardizedExplanation` wraps model-specific A33 explanations (`GlobalExplanation`, `LocalExplanation`) into one HTTP-independent, JSON-serializable contract for Group B RAG/AI orchestration, Group C FastAPI routes, and frontend charts—without duplicating SHAP execution logic.

- **Supported Models & Methods:**
  - `traffic_xgboost` (`metr_la`, `pems_bay`; `15m`, `30m`, `60m`) $\to$ `"shap.TreeExplainer"`
  - `accident_risk_logistic_regression` (A27 primary), `accident_risk_random_forest`, `accident_risk_xgboost` $\to$ `"shap.LinearExplainer"` / `"shap.TreeExplainer"`
  - `anomaly_isolation_forest` (`metr_la`, `pems_bay`) $\to$ `"shap.TreeExplainer"`
- **Strictly Rejected (`UnsupportedModelError`):** `traffic_graph_wavenet` (A21/A34 `BLOCKED`), `traffic_lstm`, `anomaly_autoencoder`, `anomaly_local_outlier_factor`, and unsupported methods (`"GNNExplainer"`, `"KernelExplainer"`, `"GradientExplainer"`).
- **Graph Attribution Fields:** Omitted completely because **A34** is `NOT APPLICABLE (BLOCKED ON A21)`. Availability state is explicitly recorded via `explanation_metadata["graph_explainability_status"] = "NOT_APPLICABLE_BLOCKED_ON_A21"`.

---

## 2. Semantic Separation of Concepts

Consumers (APIs, UI widgets, Group B prompts) must keep four concepts strictly separate:

| Concept | Field / Identifier | Semantics | Non-Causality Guardrail |
| :--- | :--- | :--- | :--- |
| **Global Feature Importance** | `explanation_scope = "global"`, `attribution_role = "global_feature_importance"` | Average `mean(|SHAP|)` sensitivity measured across training background rows (`n=300+`). Has `prediction_id = null`. | Summarizes overall model behavior, not why one prediction happened or causal physical importance. |
| **Local Feature Contribution** | `explanation_scope = "local"`, `attribution_role = "local_feature_contribution"` | Signed additive contribution of each feature shifting one specific prediction from `base_value` toward `explained_output_value`. Tied to exact `prediction_id`. | Shows statistical sensitivity of that model's score; never proves real-world crash or congestion causality. |
| **Graph-Level Attribution** | *Not exposed* (`graph_explainability_status = "NOT_APPLICABLE_BLOCKED_ON_A21"`) | Blocked because no GNN/Graph WaveNet model or sensor-mapped road graph exists (`0/532` GPS coordinates). | Never fabricated. |
| **Prediction Output Reference** | `prediction_output_reference` | Exact downstream output from inference (`predicted_value`, `relative_risk_score`, `anomaly_score`, `detection_status`, thresholds). | Subject to domain caveats (`NOT_CALIBRATED` risk, zero-incident-label anomaly heuristic). |

---

## 3. Field Reference Specification (`StandardizedExplanation`)

| Field Name | Type | Required / Optional | Meaning | Valid Values | Null Handling | Example |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `explanation_id` | `str` | Required | Unique identifier for this explanation payload. | Non-empty UUID4 string | Not nullable | `"e47a2e4b-7d45-454a-bc94-0f529d950842"` |
| `schema_version` | `str` | Required | Standardized output contract version. | `"A36.1.0"` | Not nullable | `"A36.1.0"` |
| `explanation_scope` | `str` | Required | Global model summary vs per-prediction explanation. | `"global"` \| `"local"` | Not nullable | `"local"` |
| `prediction_id` | `Optional[str]` | Conditionally required | Links local explanation to exact inference output ID (`ForecastPrediction.prediction_id`, `AccidentRiskPrediction.prediction_id`, `AnomalyEvent.event_id`). | Non-empty UUID/ID when `"local"`; `None` when `"global"` | `null` iff `"global"` | `"08ff4745-84db-4d5a-92b3-6fcb301fd87e"` |
| `task_domain` | `str` | Required | ROADGUARD ML problem domain. | `"traffic_forecasting"` \| `"accident_risk"` \| `"anomaly_detection"` | Not nullable | `"traffic_forecasting"` |
| `dataset_id` | `str` | Required | Source dataset identifier. | `"metr_la"`, `"pems_bay"`, `"accident_prediction_india_kaggle"` | Not nullable | `"metr_la"` |
| `entity_identifier` | `Optional[str]` | Optional | Sensor ID / road segment ID when spatially/sensor-indexed. | Non-empty string or `None` | `null` for global or non-spatial risk scenarios | `"773869"` |
| `model_name` | `str` | Required | Explaining estimator identifier. | `"XGBoost"`, `"logistic_regression"`, `"random_forest"`, `"xgboost"`, `"isolation_forest"` | Not nullable | `"XGBoost"` |
| `model_version` | `str` | Required | Immutable trained artifact version tag. | Exact saved version string | Not nullable | `"xgboost-3.4.1-metr_la-15min"` |
| `explanation_method` | `str` | Required | Attribution algorithm applied. | `"shap.TreeExplainer"` \| `"shap.LinearExplainer"` | Not nullable | `"shap.TreeExplainer"` |
| `target_variable` | `str` | Required | Target variable modeled by the underlying estimator. | `"traffic_speed"`, `"accident_risk_label"`, `"traffic_anomaly_score"` | Not nullable | `"traffic_speed"` |
| `prediction_output_reference` | `Optional[Dict[str, Any]]` | Conditionally required | Linked prediction numbers (`predicted_value`, horizon, threshold, calibration, status). | Non-empty dict when `"local"`; `None` when `"global"` | `null` iff `"global"` | `{"predicted_value": 63.6264, "output_unit": "mph"}` |
| `important_features` | `List[StandardizedFeatureContribution]` | Required | Top-`k` features ordered by descending `abs_contribution_value`. | Non-empty list (`len <= F`) | Not nullable | Top-5 drivers list |
| `feature_contributions` | `List[StandardizedFeatureContribution]` | Required | Complete ordered feature schema (`17`, `59`, or `10` entries). | Non-empty list matching model schema 1:1 | Not nullable | Full `17` traffic features |
| `contribution_direction_semantics` | `str` | Required | Explains how signs/magnitudes map to target output space. | Non-empty text | Not nullable | `"Additive TreeSHAP contribution in mph..."` |
| `timestamp` | `str` | Required | Normalized UTC ISO-8601 observation (`local`) or generation (`global`) time. | Strict UTC `+00:00` ISO-8601 | Not nullable | `"2012-05-23T10:00:00+00:00"` |
| `explanation_metadata` | `Dict[str, Any]` | Required | `output_space`, `output_unit`, `base_value`, `shap_sum`, `additivity_error`, `feature_count`, `graph_explainability_status`. | JSON-safe dict | Empty dict not expected | `{"output_unit": "mph", "additivity_error": 1.001e-05}` |
| `warnings_and_limitations` | `List[str]` | Required | Non-causality disclaimer + domain caveats (`NOT_CALIBRATED`, outages, zero-incident scope). | Non-empty list | Not nullable | `[NON_CAUSAL_DISCLAIMER, ...]` |

### Per-Feature Item (`StandardizedFeatureContribution`)

| Field Name | Type | Required / Optional | Meaning | Valid Values | Null Handling | Example |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `feature_name` | `str` | Required | Exact feature column name from frozen model schema. | Non-empty schema key | Not nullable | `"traffic_speed"` |
| `rank` | `int` | Required | Importance/magnitude rank starting at 1. | `int >= 1` | Not nullable | `1` |
| `attribution_role` | `str` | Required | Distinguishes global importance from local instance credit. | `"global_feature_importance"` \| `"local_feature_contribution"` | Not nullable | `"local_feature_contribution"` |
| `contribution_value` | `float` | Required | Signed SHAP (`local`) or `mean(|SHAP|)` (`global`). | Finite `float` | Not nullable | `2.926073` |
| `abs_contribution_value` | `float` | Required | Magnitude used for ranking. | Finite `float >= 0.0` | Not nullable | `2.926073` |
| `contribution_direction` | `str` | Required | Normalized directional token. | `"increases_target"`, `"decreases_target"`, `"toward_anomaly"`, `"toward_normal"`, `"neutral"`, `"unsigned_global_importance"` | Not nullable | `"increases_target"` |
| `feature_value` | `Optional[float]` | Optional | Standardized/model input feature value on local instance. | Finite `float` or `None` (`NaN` dropout masked to `None`) | `null` on global explanations or masked `NaN` | `0.370359` |
| `reference_stats` | `Optional[Dict[str, float]]` | Optional | Training distribution stats (`mean_signed_shap`, `std_abs_shap`). | Dict on `"global"` | `null` on `"local"` | `{"mean_signed_shap": 0.361142, "std_abs_shap": 4.775182}` |

---

## 4. Real Verified Output Examples

### 4.1 Standardized Global Example (`traffic_xgboost`, `metr_la`, `15 min`, truncated to Top 3)

```json
{
  "explanation_id": "d2629edd-a745-441c-b467-b6fb1e01a4c0",
  "schema_version": "A36.1.0",
  "explanation_scope": "global",
  "prediction_id": null,
  "task_domain": "traffic_forecasting",
  "dataset_id": "metr_la",
  "entity_identifier": null,
  "model_name": "XGBoost",
  "model_version": "xgboost-3.4.1-metr_la-15min",
  "explanation_method": "shap.TreeExplainer",
  "target_variable": "traffic_speed",
  "prediction_output_reference": null,
  "important_features": [
    {
      "feature_name": "traffic_speed",
      "rank": 1,
      "attribution_role": "global_feature_importance",
      "contribution_value": 4.535064,
      "abs_contribution_value": 4.535064,
      "contribution_direction": "unsigned_global_importance",
      "feature_value": null,
      "reference_stats": { "mean_signed_shap": 0.361142, "std_abs_shap": 4.775182 }
    }
  ],
  "timestamp": "2026-12-07T16:47:05.960597+00:00",
  "explanation_metadata": {
    "source_schema_version": "A33.1.0",
    "model_key": "traffic_xgboost",
    "output_space": "predicted_speed_mph",
    "output_unit": "mph",
    "background_split": "train",
    "sample_count": 200,
    "feature_count": 17,
    "graph_explainability_status": "NOT_APPLICABLE_BLOCKED_ON_A21"
  },
  "warnings_and_limitations": [
    "Model feature attributions explain statistical sensitivity of the trained model's numerical output relative to its training background; they do not establish real-world causality or confirm incident root causes."
  ]
}
```

### 4.2 Standardized Local Example (`traffic_xgboost`, `metr_la` sensor `773869`, `+15 min`, truncated)

```json
{
  "explanation_id": "e47a2e4b-7d45-454a-bc94-0f529d950842",
  "schema_version": "A36.1.0",
  "explanation_scope": "local",
  "prediction_id": "08ff4745-84db-4d5a-92b3-6fcb301fd87e",
  "task_domain": "traffic_forecasting",
  "dataset_id": "metr_la",
  "entity_identifier": "773869",
  "model_name": "XGBoost",
  "model_version": "xgboost-3.4.1-metr_la-15min",
  "explanation_method": "shap.TreeExplainer",
  "target_variable": "traffic_speed",
  "prediction_output_reference": {
    "prediction_id": "08ff4745-84db-4d5a-92b3-6fcb301fd87e",
    "predicted_value": 63.6264,
    "output_unit": "mph",
    "sensor_id": "773869",
    "road_id": null,
    "forecast_horizon_minutes": 15,
    "forecast_timestamp": "2012-05-23T10:15:00",
    "predicted_speed_mph": 63.6264
  },
  "important_features": [
    {
      "feature_name": "traffic_speed",
      "rank": 1,
      "attribution_role": "local_feature_contribution",
      "contribution_value": 2.926073,
      "abs_contribution_value": 2.926073,
      "contribution_direction": "increases_target",
      "feature_value": 0.370359,
      "reference_stats": null
    }
  ],
  "timestamp": "2012-05-23T10:00:00+00:00",
  "explanation_metadata": {
    "source_schema_version": "A33.1.0",
    "model_key": "traffic_xgboost",
    "output_space": "predicted_speed_mph",
    "output_unit": "mph",
    "base_value": 58.58057,
    "shap_sum": 5.045813,
    "explained_output_value": 63.626383,
    "additivity_error": 1.001e-05,
    "feature_count": 17,
    "generated_at_utc": "2026-12-07T16:47:07.820950+00:00",
    "graph_explainability_status": "NOT_APPLICABLE_BLOCKED_ON_A21"
  },
  "warnings_and_limitations": [
    "Model feature attributions explain statistical sensitivity of the trained model's numerical output relative to its training background; they do not establish real-world causality or confirm incident root causes."
  ]
}
```

---

## 5. Validation Rules, Model Versions & Downstream Integration

1. **Structural Validation Rules (`__post_init__` + A35 Contracts):**
   - Rejects unsupported methods/models (`UnsupportedModelError`), `NaN`/`Inf`/`bool` values, invalid direction strings, empty `prediction_id` or `prediction_output_reference` on local payloads, non-null `prediction_id` on global payloads, or missing warnings.
   - Normalizes all `timestamp` fields strictly to UTC `+00:00`.
2. **Model-Version Handling:**
   - Exact trained version strings (`xgboost-3.4.1-{ds}-{H}min`, `A26.1.0-{logreg|rf|xgb}`, `A30.1.0-isolation_forest`) are preserved unchanged across standardization so Group B/C logs remain auditable across horizon or model upgrades.
3. **Group C Backend API Integration:**
   - Services call `standardize_explanation(result)` and return `.to_dict()` / `.to_json()` directly inside FastAPI JSON responses without model-specific adapters.
4. **Group B RAG & AI Orchestration Integration:**
   - Call `.to_rag_summary()` to retrieve a compact dictionary (`prediction_id`, `top_drivers`, `warnings_and_limitations`) ready for prompt grounding and citation. Prompts must echo `warnings_and_limitations` verbatim when summarizing risk or anomaly drivers.
5. **Frontend Charts:**
   - Render `important_features` uniformly using `contribution_direction` (`increases_target`/`toward_normal` vs `decreases_target`/`toward_anomaly`) and display `contribution_direction_semantics` + `warnings_and_limitations` captions.
6. **Limitations:** Risk feature values are standardized z-scores/indicators (not raw km/h or ages), collinear one-hot + missing-indicator splits apply on imputed rows, and zero graph attributions exist until A21/A34 unblocks.
