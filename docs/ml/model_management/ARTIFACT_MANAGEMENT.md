# ROADGUARD — Model Artifact Management Specification (A38)

**Task:** Master Taskbook **A38 — Model Artifact Management**  
**Module:** `backend/app/ml/registry/artifacts.py` (`ArtifactManager`, `ArtifactBundleRecord`, `ArtifactValidationReport`, `register_existing_roadguard_artifacts`)  
**Unified Registry Storage:** Shares SQLite DB (`experiments/roadguard_experiments.db`, table `model_artifacts`) with A37 `ExperimentTracker`, plus lightweight bundle manifests under `experiments/artifacts/<model_family>/<model_name>/<scope>/<model_version>/artifact_bundle.json`  
**Schema Version:** `A38.1.0`

---

## 1. Artifact Organization & Directory Convention

Physical binaries stay in their existing domain directories under `models/`, `datasets/processed/`, and `reports/` (`16.33 MB` across `56` files) so existing **A23**, **A28**, and **A32** inference modules load seamlessly without broken paths or duplicate binary copies. Logical versioning and metadata indexing live in `ArtifactManager`:

- **Physical Binary Locations (Untracked in Git):**
  - `models/traffic/xgboost/{metr_la,pems_bay}/` (`xgb_horizon_{15,30,60}min.ubj` + JSON configs/scalers/metrics)
  - `models/traffic/lstm/{metr_la,pems_bay}/` (`lstm_multihorizon.keras` + JSON configs/scalers/metrics)
  - `models/accident_risk/baseline/{logistic_regression,random_forest,xgboost}/` (`model.joblib` / `model.ubj` + `model_metadata.json`, paired with `datasets/processed/accident_risk/` preprocessing & `reports/accident_risk/evaluation/evaluation_report.json`)
  - `models/anomaly/{metr_la,pems_bay}/` (`baseline_stats.npz`, `feature_schema.json`) + `{isolation_forest,autoencoder,local_outlier_factor}/` (`model.joblib` / `model.keras`, `model_config.json`, `threshold_config.json`)
- **Logical Versioned Bundle Convention (`bundle_id`):**
  ```text
  <model_family>/<model_name>/<scope>/<model_version>
  ```
  Example: `traffic_forecasting/xgboost/metr_la/xgboost-3.4.1-metr_la`
  Manifest path: `experiments/artifacts/traffic_forecasting/xgboost/metr_la/xgboost-3.4.1-metr_la/artifact_bundle.json` (cross-linked via `run_id` to A37's `runs` table).

---

## 2. Registered Models & Required Supporting Files (`13` Validated Bundles)

| Model Family | Registered Models (`scope`) | Version Format | Required Supporting Files | Unregistered / Blocked |
| :--- | :--- | :--- | :--- | :--- |
| `traffic_forecasting` | `xgboost` (`metr_la`, `pems_bay`) — **A22 Primary** | `xgboost-3.4.1-<ds>` | `xgb_horizon_{15,30,60}min.ubj`, `preprocessing_metadata.json`, `feature_list.json`, `model_config.json`, `training_metadata.json`, `evaluation_metrics.json` | `graph_wavenet` (**BLOCKED in A21**, zero weights) |
| `traffic_forecasting` | `lstm` (`metr_la`, `pems_bay`) | `keras-lstm-<ds>-a20` | `lstm_multihorizon.keras`, `scaling_parameters.json`, `feature_order.json`, `model_config.json`, `training_metadata.json`, `evaluation_metrics.json` | — |
| `accident_risk` | `logistic_regression` (**A27 Primary**), `random_forest`, `xgboost` (`default`) | `A26.1.0-{logreg\|rf\|xgb}` | `model.{joblib\|ubj}`, `model_metadata.json`, `preprocessing_metadata.json`, `imputation_medians_train_only.json`, `schemas/feature_schema.json` (+ optional `evaluation_report.json`) | Calibration rejected (`NOT_CALIBRATED`) |
| `anomaly_detection` | `isolation_forest` (**A31 Primary**), `autoencoder`, `local_outlier_factor` (`metr_la`, `pems_bay`) | `A30.1.0-<model>` | `model.{joblib\|keras}`, `baseline_stats.npz`, `feature_schema.json`, `model_config.json`, `threshold_config.json` | `conditional_z_baseline` (heuristic only, no model file) |

---

## 3. Registration, Retrieval & Loader Compatibility

```python
from backend.app.ml.registry import ArtifactManager

mgr = ArtifactManager()
bundle = mgr.resolve_bundle("traffic_forecasting", "xgboost", "metr_la")
report = mgr.validate_bundle("traffic_forecasting", "xgboost", "metr_la")
assert report.valid
```

- **Strict Resolution (`resolve_bundle`):** Resolves exact `model_version` or latest registered version for exact `(model_family, model_name, scope)`. Missing bundles raise `ArtifactMissingError`—never silently falling back to a different model.
- **Zero-Retraining Compatibility:** Verified across `TrafficForecastEngine`, `AccidentRiskEngine`, and `AnomalyEventService` by deriving `models_dir` / `processed_dir` directly from registered `bundle.get_path(...)` outputs without modifying or breaking A23/A28/A32 modules.

---

## 4. Integrity Validation Strategy

`ArtifactManager.validate_bundle()` never accepts an artifact merely because a filename exists:
1. **Existence & Non-Zero Size:** Every `required=True` file must exist on disk with `size_bytes > 0` matching its recorded byte size.
2. **SHA-256 Checksum:** Recomputes chunked SHA-256 digests and flags any mismatch (`ArtifactValidationReport.checksum_mismatches`).
3. **Model-to-Preprocessing Schema & Version Parity:**
   - **Traffic XGBoost / LSTM:** Validates `feature_list.json` (`17` features) / `feature_order.json` (`11` features) and required `scaler_params` keys (`traffic_speed`, `speed_rolling_mean`, `speed_rolling_std`, `speed_change`).
   - **Accident Risk:** Verifies `model_metadata.json["model_version"] == bundle.model_version`, matches `feature_schema.json` (`59` features), checks `scalers` and `imputation_medians_train_only.json`, and attaches `NOT_CALIBRATED` warning when uncalibrated.
   - **Anomaly Detection:** Verifies `feature_schema.json` (`10` features), positive `threshold_value`, and `baseline_stats.npz["dataset_id"] == bundle.scope`.

---

## 5. Git Storage Policy & Backup Considerations

| Storage Tier | Included Files | Git Status | Recovery / Reproducibility |
| :--- | :--- | :--- | :--- |
| **Source Code & Configs** | `backend/`, `training/`, `docs/` | **Version-controlled** | Git repository |
| **Structured JSON Metadata & Manifests** | `models/**/*.json`, `experiments/runs/**/run_manifest.json`, `experiments/artifacts/**/artifact_bundle.json`, `reports/**/*.json` | **Version-controlled** (lightweight text) | Enables SHA-256 auditing & exact config replay |
| **Mutable SQLite DB** | `experiments/*.db`, `*-wal`, `*-journal` | **Git-ignored** (regenerable) | Rebuilt deterministically via `backfill_experiment_tracking.py` + `register_existing_roadguard_artifacts()` |
| **Model & Stats Binaries (`16.33 MB`)** | `models/**/*.{ubj,pkl,joblib,keras,h5,npz}` | **Git-ignored** (`local artifacts`) | Regenerated via training scripts (`train_xgboost`, `train_lstm`, `train_risk_baselines`, `train_anomaly_models`) using prepared `datasets/processed/` + backup snapshot storage (`models/`, `datasets/processed/`) |

**Known Limitations:** Large binary checkpoints and preprocessed `.npz`/`.parquet` splits must be backed up externally outside Git; no automated cloud object-store push (S3/GCS) is configured in local A38 mode; SQLite serves local/single-writer workflows cleanly.
