# ROADGUARD A28 — Accident Risk Inference Module Documentation

**Status:** Completed (Implemented, Real-Artifact Verified & Tested)
**Module:** `backend/app/ml/accident_risk/inference.py`
**Backend Compatibility:** Pure Python / NumPy / Pandas / scikit-learn interface — zero FastAPI coupling, zero training-notebook dependencies.

---

## 1. Selected Model & Required Artifacts

Per **A27**, the selected production risk model is **`logistic_regression`** (`A26.1.0-logreg`). `AccidentRiskEngine` loads and caches all artifacts in memory once (`~5.53 ms` cold preload):

| Artifact Role | Exact Path |
|---|---|
| Trained Estimator Binary | `models/accident_risk/baseline/logistic_regression/model.joblib` (`1,343` B) |
| Model Provenance & Schema | `models/accident_risk/baseline/logistic_regression/model_metadata.json` (`2,459` B) |
| Frozen A25 Scalers & One-Hot Encoders | `datasets/processed/accident_risk/preprocessing_metadata.json` (`3,628` B) |
| Train-Only Imputation Medians (Opt-In Only) | `datasets/processed/accident_risk/imputation_medians_train_only.json` (`344` B) |
| Canonical 59-Feature Ordering | `datasets/processed/accident_risk/schemas/feature_schema.json` (`3,194` B) |
| Validation Threshold & Tertiles | `reports/accident_risk/evaluation/evaluation_report.json` (`threshold = 0.40`, `tertiles = 0.4183 / 0.5104`, `calibration_status = NOT_CALIBRATED`) |

---

## 2. How to Load & Call the Inference Module

```python
from backend.app.ml.accident_risk import (
    AccidentRiskRequest,
    load_risk_inference_engine,
)

# Initialize once at backend service startup (singleton / lifespan state)
engine = load_risk_inference_engine()

# Single prediction (accepts typed AccidentRiskRequest or validated Mapping)
result = engine.predict(
    AccidentRiskRequest(
        Weather="Rainy",
        Road_Type="Highway",
        Time_of_Day="Evening",
        Traffic_Density=2.0,
        Speed_Limit=100.0,
        Number_of_Vehicles=3.0,
        Driver_Alcohol=0.0,
        Road_Condition="Wet",
        Vehicle_Type="Car",
        Driver_Age=38.0,
        Driver_Experience=12.0,
        Road_Light_Condition="Artificial Light",
    )
)
payload = result.to_dict()

# Vectorized batch inference
batch_results = engine.predict_batch([payload_1, payload_2])
```

---

## 3. Input Contract (`AccidentRiskRequest`)

Every request must supply **all 12 required raw fields** (`REQUIRED_RAW_INPUT_FIELDS`). Unexpected feature names (including outcome fields such as `Accident_Severity` or `Accident`) or omitted keys raise `RiskValidationError`.

| Field Name | Type | Allowed Values / Bounds (`ACCIDENT_PREDICTION_SCHEMA`) |
|---|---|---|
| `Weather` | `str` | `"Clear"`, `"Rainy"`, `"Foggy"`, `"Stormy"`, `"Snowy"` |
| `Road_Type` | `str` | `"City Road"`, `"Rural Road"`, `"Highway"`, `"Mountain Road"` |
| `Time_of_Day` | `str` | `"Morning"`, `"Afternoon"`, `"Evening"`, `"Night"` |
| `Traffic_Density` | `float` | Finite numeric in `[0.0, 3.0]` |
| `Speed_Limit` | `float` | Finite numeric in `[10.0, 250.0]` (`> 140.0` sets `flag_speed_outlier=1` + warning) |
| `Number_of_Vehicles` | `float` | Finite numeric in `[1.0, 50.0]` |
| `Driver_Alcohol` | `float` | Binary `0` or `1` |
| `Road_Condition` | `str` | `"Dry"`, `"Wet"`, `"Icy"`, `"Under Construction"` |
| `Vehicle_Type` | `str` | `"Car"`, `"Truck"`, `"Bus"`, `"Motorcycle"` |
| `Driver_Age` | `float` | Finite numeric in `[16.0, 100.0]` (`Driver_Experience <= Driver_Age` enforced) |
| `Driver_Experience` | `float` | Finite numeric in `[0.0, 80.0]` |
| `Road_Light_Condition` | `str` | `"Daylight"`, `"Artificial Light"`, `"No Light"` |

### Missing Value Policy
- **Default (`allow_missing_feature_values=False`):** `None` / `NaN` values raise `RiskValidationError` (no silent substitution).
- **Opt-In (`allow_missing_feature_values=True`):** Explicit `None` / `NaN` cells mirror A25 training handling (`<col>_was_missing = 1` + frozen `imputation_medians_train_only.json` / `"Unknown"`), adding an explicit warning in `AccidentRiskPrediction.warnings`.

---

## 4. Standardized Output Schema (`AccidentRiskPrediction`)

| Field | Value / Semantics |
|---|---|
| `prediction_id` | UUID4 identifier string |
| `target_definition` | `"accident_risk_label (relative scenario risk score inside training distribution; NOT calibrated real-world probability)"` |
| `road_or_geographical_identifier` | `None` (no verified coordinates or road segment mapping exist; never fabricated) |
| `prediction_timestamp` | UTC ISO-8601 execution timestamp |
| `prediction_horizon` | `"condition_based_scenario_snapshot"` (matches A24 definition) |
| `predicted_class` | `1` if `relative_risk_score >= decision_threshold` else `0` |
| `relative_risk_score` | `float` in `[0.0, 1.0]` (`predict_proba[:, 1]`; never labeled a calibrated probability) |
| `risk_category` | Validation-tertile band: `LOW_RELATIVE_RISK` (`< 0.4183`), `MODERATE_RELATIVE_RISK` (`[0.4183, 0.5104)`), `ELEVATED_RELATIVE_RISK` (`>= 0.5104`) |
| `decision_threshold` | `0.40` (from A27 validation selection; overridable at initialization) |
| `model_name` | `"logistic_regression"` |
| `model_version` | `"A26.1.0-logreg"` |
| `calibration_status` | `"NOT_CALIBRATED (NOT_APPLIED_INSUFFICIENT_VALIDATION_DATA)"` |
| `warnings` | Tuple/list of explicit disclaimers and input/outlier advisories |

---

## 5. Preprocessing Consistency
- Zero preprocessing logic is duplicated: `AccidentRiskEngine` directly calls `_add_pre_prediction_features()` (from `backend.app.ml.accident_risk.prepare_risk_data`) and `RoadguardA5Transformer` loaded via `NormalizationPipelineMetadata.load()` (`backend.app.data.preprocessing.a5_normalization`), enforcing exact `59`-feature column order (`extract_feature_matrix()`).
- Parity verified on held-out `test.parquet` rows against A26 predictions (`abs < 1e-5`).

---

## 6. Controlled Exceptions & Error Handling
- `RiskArtifactNotFoundError`: Missing `model.joblib`, `model_metadata.json`, `preprocessing_metadata.json`, `imputation_medians_train_only.json`, or `feature_schema.json`.
- `RiskArtifactCompatibilityError`: Corrupt binary/JSON files, feature-schema mismatch, or wrong `model_identifier`.
- `RiskValidationError`: Missing/unexpected keys, invalid categories, booleans as numbers, out-of-range numeric bounds, `Driver_Experience > Driver_Age`, or disallowed `None`/`NaN` cells.
- `RiskPredictionError`: Runtime prediction failure inside estimator.

---

## 7. Backend Service Integration Requirements (Group C)
- `backend/app/` currently contains only `data/` and `ml/` packages (no FastAPI routes yet).
- Group C backend endpoints should instantiate `load_risk_inference_engine()` once during app startup / dependency injection (`app.state.risk_engine`) and wrap `RiskValidationError` $\to$ HTTP `422`, `RiskArtifactNotFoundError` / `RiskArtifactCompatibilityError` $\to$ HTTP `503`.

## 8. Limitations
- Model outputs are uncalibrated relative propensity scores learned from `784` tabular records (`29.85%` base prevalence) with synthetic-like driver/experience margins and `24` high-speed flags.
- `road_or_geographical_identifier` remains `None` until geocoded crash records and A14–A16 road mapping are supplied.
