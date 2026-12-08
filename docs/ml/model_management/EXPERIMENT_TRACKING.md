# ROADGUARD — Model Experiment Tracking Architecture & Usage (A37)

**Task:** Master Taskbook **A37 — Model Experiment Tracking**  
**Module:** `backend/app/ml/registry/` (`schemas.py`, `tracker.py`, `__init__.py`)  
**Integration Hooks:** `training/tracking_hooks.py` & `training/backfill_experiment_tracking.py`  
**Local Tracking Store:** `experiments/roadguard_experiments.db` + `experiments/runs/<experiment>/<run_id>/run_manifest.json`  
**Schema Version:** `A37.1.0`

---

## 1. Selected Tracking Solution & Justification (Why Not MLflow Here)

After auditing `pyproject.toml` and installed packages in the active Python `3.13` environment:
- **`mlflow` is not installed** and is not declared in `pyproject.toml`. Installing MLflow solely for tracking pulls heavy transitive server/UI/ORM dependencies (`Flask`, `alembic`, `docker`, `gunicorn`, `gitpython`, `pyarrow`/protobuf bounds) and introduces a local daemon dependency incompatible with ROADGUARD's zero-infrastructure offline design.
- **Selected Solution:** **`ExperimentTracker`** (`backend/app/ml/registry/tracker.py`) — a **lightweight, stdlib-only local SQLite + JSON manifest tracker** requiring zero extra packages, zero background servers, and zero cloud accounts:
  - Queryable relational index: `experiments/roadguard_experiments.db` (`experiments`, `runs`, `metrics`, `params` tables).
  - Self-contained run manifests: `experiments/runs/<experiment_slug>/<run_id>/run_manifest.json`.
  - Artifact integrity without duplication: model binaries (`.ubj`, `.joblib`, `.keras`), preprocessing metadata, configs, reports, and plots remain in `models/`, `datasets/`, and `reports/` and are tracked by relative path, byte size, `exists_on_disk`, and **SHA-256 checksum**.

---

## 2. Experiment Naming Convention

All experiments follow one canonical naming pattern generated via `format_experiment_name(task_domain, pipeline_name)`:

```text
roadguard/<task_domain>/<pipeline_name>
```

| Task Domain | Registered Experiments | Task IDs | Tracked Runs |
| :--- | :--- | :--- |---:|
| `traffic_forecasting` | `roadguard/traffic_forecasting/baselines` | A18 | 6 |
| `traffic_forecasting` | `roadguard/traffic_forecasting/xgboost` | A19 | 6 |
| `traffic_forecasting` | `roadguard/traffic_forecasting/lstm` | A20 | 2 |
| `traffic_forecasting` | `roadguard/traffic_forecasting/graph_wavenet` | A21 (`BLOCKED`) | 1 |
| `traffic_forecasting` | `roadguard/traffic_forecasting/evaluation` | A22 | 1 |
| `accident_risk` | `roadguard/accident_risk/baselines` | A26 | 3 |
| `accident_risk` | `roadguard/accident_risk/evaluation` | A27 | 1 |
| `anomaly_detection` | `roadguard/anomaly_detection/models` | A30 | 8 |
| `anomaly_detection` | `roadguard/anomaly_detection/evaluation` | A31 | 1 |
| **Total** | **`9` Experiments** | **A18–A31** | **`29` Runs** |

---

## 3. Tracked Metadata Schema (`A37.1.0`)

Each `RunManifest` records five structured pillars without fabricating missing fields:
1. **Identity:** `experiment_id`, `experiment_name`, `run_id` (UUID4), `run_name`, `task_id`, `model_name`, `model_version`, `status` (`RUNNING` | `FINISHED` | `FAILED` | `BLOCKED`), `start_time_utc`, `end_time_utc`, `tags`.
2. **Dataset Metadata (`DatasetMetadataRecord`):** `dataset_name`, `dataset_version`, `dataset_fingerprint` (SHA-256 of scaler/parquet), `dataset_source`, `dimensions`, `feature_schema`, `target_variable`, `split_info`, and explicit `missing_fields`.
3. **Training Configuration & Environment:** `parameters` (`algorithm`, `hyperparameters`, `random_seed`, preprocessing version), `environment_info` (`python_version`, `platform`, installed library versions captured without triggering TensorFlow `KERAS_HOME` startup), `reproducibility_status`, and `missing_metadata`.
4. **Evaluation:** finite `metrics` dict (`val_*`, `test_*`, latencies, thresholds) and `evaluation_metadata` (`evaluation_dataset`, `evaluation_period`, comparison summaries).
5. **Artifacts (`ArtifactRecord`):** `artifact_name`, `artifact_type` (`model` | `preprocessing` | `config` | `report` | `plot` | `metadata`), `artifact_path`, `exists_on_disk`, `size_bytes`, `sha256_checksum`.

---

## 4. Usage Examples & CLI Integration

### 4.1 Logging a Training Run Programmatically

```python
from pathlib import Path
from backend.app.ml.registry import (
    DatasetMetadataRecord,
    ExperimentTracker,
    format_experiment_name,
)

tracker = ExperimentTracker()
exp_name = format_experiment_name("traffic_forecasting", "xgboost")

with tracker.track_run(
    exp_name,
    run_name="a19-metr_la-15min",
    task_id="A19",
    model_name="XGBRegressor",
    model_version="xgboost-3.4.1-metr_la-15min",
) as run:
    tracker.log_params(run.run_id, {"max_depth": 6, "learning_rate": 0.08, "random_seed": 42})
    tracker.log_dataset(
        run.run_id,
        DatasetMetadataRecord(
            dataset_name="metr_la",
            dataset_source="METR-LA",
            target_variable="traffic_speed",
            dimensions={"num_sensors": 207},
        ),
    )
    tracker.log_metrics(run.run_id, {"val_mae": 2.8964, "test_mae": 3.1476, "test_rmse": 5.6926})
    tracker.log_artifact(run.run_id, Path("models/traffic/xgboost/metr_la/xgb_horizon_15min.ubj"), artifact_type="model")
```

### 4.2 Retrieving Experiments & Runs

```python
from backend.app.ml.registry import ExperimentTracker

tracker = ExperimentTracker()
experiments = tracker.list_experiments()
xgb_runs = tracker.list_runs(task_id="A19")
manifest = tracker.get_run(xgb_runs[0].run.run_id)
print(manifest.metrics, manifest.artifacts[0].sha256_checksum)
```

### 4.3 Integrated Training Runners & Historical Backfill

Tracking hooks (`training/tracking_hooks.py`) are wired cleanly via optional `tracker: Optional[ExperimentTracker] = None` across:
- `training/traffic/train_baselines.py` (`run_train_baselines`)
- `training/traffic/train_xgboost.py` (`run_train_xgboost`)
- `training/traffic/train_lstm.py` (`run_train_lstm`)
- `training/accident_risk/train_baselines.py` (`run_train_risk_baselines`)
- `training/anomaly/train_anomaly_models.py` (`run_train_anomaly_models`)

When tests pass custom temporary directories (`tmp_path`), default tracking skips mutating the production `experiments/` store unless an explicit `tracker` is provided. Historical backfill executes cleanly via:

```bash
python -B training/backfill_experiment_tracking.py
```

---

## 5. Reproducibility Limitations Documented Honestly

1. **Historical Artifact Hash vs. Raw Source Snapshots:** Model weights (`.ubj`, `.joblib`, `.keras`) and preprocessing artifacts have verified SHA-256 digests, but large `.ubj`/`.keras`/`.npz` binaries remain untracked by git (`.gitignore`) and must exist locally to re-execute inference or retrain identically.
2. **Accident Risk (`A26`/`A27`):** `missing_metadata` explicitly records `"dataset_calendar_period_unavailable"` and `"calibration_not_applied"` (no real timestamps, GPS, or road IDs on the Kaggle tabular dataset).
3. **Anomaly Detection (`A30`/`A31`):** `missing_metadata` explicitly records `"no_labeled_incident_ground_truth_on_metr_la_pems_bay"`.
4. **Graph WaveNet (`A21`):** Logged with `status = "BLOCKED"` and zero fabricated metrics/weights (`0/532` GPS coordinates, missing `datasets/processed/road_network/`).
5. **Single-Process SQLite Concurrency:** Suitable for local training and sequential API reads; heavy multi-worker production write concurrency later belongs in PostgreSQL (Group C).
