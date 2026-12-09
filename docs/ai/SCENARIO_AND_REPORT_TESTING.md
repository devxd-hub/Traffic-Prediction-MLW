# ROADGUARD — Group B Scenario Analysis & Reporting Testing (`B33–B40`)

**Report Date:** 2026-12-08  
**Test Packages:**
- [`backend/tests/scenarios/test_scenario_analysis.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/tests/scenarios/test_scenario_analysis.py) (`B33–B37`)
- [`backend/tests/reports/test_report_generation_validation.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/tests/reports/test_report_generation_validation.py) (`B38–B39`)

**Structured JSON Artifacts:**
- [`reports/ai/scenario_test_results.json`](file:///e:/PROJECTS/ROADGUARD-1/reports/ai/scenario_test_results.json)
- [`reports/ai/report_test_results.json`](file:///e:/PROJECTS/ROADGUARD-1/reports/ai/report_test_results.json)

---

## 1. Execution Summary

| Test Suite | Total | Passed | Failed | Skipped | Duration |
|---|---:|---:|---:|---:|---:|
| Scenario Engine (`backend/tests/scenarios/`) | 5 | **4** | **1** | 0 | `10.53 s` |
| Report Generation & Validation (`backend/tests/reports/`) | 4 | **2** | **2** | 0 | `11.74 s` |
| **Combined `B33–B39` Verification** | **9** | **6** | **3** | **0** | **`22.27 s`** |

All failures represent **authentic code/validator gaps surfaced during testing** rather than test environment flaws; no assertions were relaxed to mask defects.

---

## 2. Scenario Analysis Testing Results (`B33–B37`) — `4 Passed, 1 Failed`

### Verified Capabilities
- **Supported & Unsupported Matrix (`B33`):** Verified `increased_rainfall` & `increased_traffic_volume` run strictly on `accident_risk` (rejected cleanly via `ScenarioUnsupportedError` on `traffic_forecasting`), `reduced_road_speed` & `temporary_road_disruption` run on both `accident_risk` and `traffic_forecasting` (`XGBoost` only), and blocked `graph_wavenet` / unknown scenarios raise `ScenarioUnsupportedError`.
- **Non-Mutation, Range Clamping & Hypothetical Flag (`B34`):** Deep-copy snapshots confirmed zero mutation of baseline payloads across all scenario types; `Traffic_Density` and `Number_of_Vehicles` clamp inside `ACCIDENT_PREDICTION_SCHEMA.numerical_ranges` (`<= 3.0`, `<= 50.0`); missing required fields (`Speed_Limit`), short observation sequences (`< 12` steps), and invalid multipliers (`>= 1.0`) raise `ScenarioValidationError`. `is_hypothetical_simulation: True` is recorded on every run.
- **Group A Inference Reuse, Comparison & Explanation (`B35–B37`):**
  - **Successful Real Scenario Example (`metr_la`, sensor `773869`, `15m`, `reduced_road_speed`, `0.80x`):**
    - Baseline Prediction: **`61.6563 mph`** (`XGBoost xgboost-3.4.1-metr_la-15min`)
    - Counterfactual Prediction: **`50.7439 mph`** (`prediction_id` distinct from baseline)
    - Delta: **`-10.9124 mph`** (`-17.6988%`)
    - Explanation & Knowledge: Non-causal TreeSHAP `baseline_explanation` + `scenario_explanation` (`top_drivers`), `2` WHO `Save LIVES` citations, and explicit `HYPOTHETICAL SIMULATION` & `Graph WaveNet BLOCKED` limitations.
  - **Rejected Scenario Example:** `ScenarioDefinition(scenario_type="increased_rainfall", domain="traffic_forecasting")` raised `ScenarioUnsupportedError: Traffic XGBoost/LSTM use historical speed & time features only (no Weather feature).`

### Failed Scenario Test & Concrete Defects Found
1. **`FAILED` — `test_invalid_categorical_weather_perturbation_rejected` (`modifier.py` / `AccidentRiskRequest`):** Passing `parameters={"weather": "CycloneX"}` did **not** raise `ScenarioValidationError`, because `AccidentRiskRequest.from_mapping` validates key presence only and downstream scikit-learn one-hot encoding ignores unknown string categories silently.
2. **Additional Observation — Idempotent Baseline Replacement:** Passing an already adverse baseline (`Weather="Rainy"`, `Road_Condition="Wet"`) to `increased_rainfall` yields `changes = []` (no-op diff) rather than raising a warning/error.
3. **Additional Observation — Late Horizon Validation:** Unsupported traffic horizon (`45m`) passes `apply_scenario_modifications` and only fails inside Group A `TrafficForecastEngine.predict` (`ForecastValidationError`).

---

## 3. Report Generation & Validation Results (`B38–B39`) — `2 Passed, 2 Failed`

### Verified Capabilities
- **All `5` Report Builders (`B38`):** Verified valid JSON + Markdown export across real `traffic_forecasting` (`XGBoost`), `accident_risk` (with `NOT_CALIBRATED`), `anomaly_detection`, `scenario_comparison`, and `general_road_safety` (with real Qdrant `backing_chunks` & citations). Missing optional sections (e.g., `explanation=None`) emit explicit `` `UNAVAILABLE` `` placeholders without inventing data.
- **Core Rejection Checks (`B39`):** Empty prediction (`generate_traffic_forecast_report({})`) sets `model_version=None` & `prediction_identifier=None` and is rejected cleanly (`missing_model_version`, `missing_prediction_id`); `general_road_safety` without citations fails (`missing_citations_for_knowledge_report`); missing section keys, malformed citation objects, wrong `report_type`, and dangling `[9]` references are rejected cleanly.

### Failed Report Tests & Concrete Validator Defects Found
1. **`FAILED` — `test_invalid_timestamp_and_empty_section_values_strictly_rejected` (`validator.py`):**
   - Passing `generated_at_utc="NOT_A_VALID_ISO_TIMESTAMP"` and empty section values (`overview=""`, `supporting_knowledge=""`, `limitations=[]`) returned **`valid=True, issues=[]`**. `validator.py` checks only string emptiness for `generated_at_utc` (no `datetime.fromisoformat` check) and key presence for `sections` (no emptiness check).
2. **`FAILED` — `test_invalid_road_identifier_and_unsupported_claims_strictly_rejected` (`validator.py`):**
   - Passing `road_segment_id="FAKE_NH44"`, `detection_status="CONFIRMED_INCIDENT"`, and `"Graph WaveNet predicts 62 mph and confirms a crash causality proof"` returned **`valid=True, issues=[]`**. `validator.py` warns only on `prediction_results["road_id"]` (ignoring `road_segment_id`) and lacks unsupported `Graph WaveNet` / `CONFIRMED_INCIDENT` / causal-proof checks.

---

## 4. Honest `B33–B40` Status Summary & Fixes Needed Before Production Relying on Report Validation
- **Exercised & Working (`B33`, `B35`, `B36`, `B37`, `B38`):** Scenario schemas, domain guards, non-mutating perturbation, Group A inference/SHAP/RAG integration, delta math, and 5-type JSON/Markdown report builders work reliably on valid inputs.
- **Partial / Needs Tightening (`B34`, `B39`):**
  1. Add strict categorical domain checking (`Weather`, `Road_Condition`, `Road_Type`, etc.) in `modifier.py` / `AccidentRiskRequest`, plus early `forecast_horizon_minutes` check and no-op detection on `increased_rainfall`.
  2. Strengthen `validate_generated_report` in [`validator.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/intelligence/report_generator/validator.py) to parse ISO-8601 `generated_at_utc`, reject empty critical section values (`overview`, `limitations`), enforce `road_id`/`road_segment_id` null guard as `ERROR`, and add unsupported-claim guards (`Graph WaveNet`, `CONFIRMED_INCIDENT`, causal claims).
