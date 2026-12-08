# Model Card — Local Outlier Factor (Novelty) Anomaly Detector

## A. Model Identity
- **Model Name:** `local_outlier_factor` (`sklearn.neighbors.LocalOutlierFactor(novelty=True)`)
- **Model Family:** `anomaly_detection`
- **Model Version:** `A30.1.0-local_outlier_factor`
- **Experiment / Run Identifiers:** `A30` runs `92ae20fb...` (`metr_la`), `bed1ecc4...` (`pems_bay`); Artifact Bundles `anomaly_detection/local_outlier_factor/{metr_la,pems_bay}/A30.1.0-local_outlier_factor`
- **Current Status:** **Evaluated (Train-Time Comparison) — Rejected / Deprecated for Production Serving in A31**

## B. Purpose
- **What it does:** Estimates local k-nearest-neighbor density ratio anomaly scores (`-score_samples`) against a fixed `10,000`-point training reference set.

## C. Training Data
- **Datasets:** `metr_la` & `pems_bay` (`10,000` strided valid training points per dataset due to $O(N_{\text{ref}} \cdot N_{\text{eval}})$ complexity; `10` `ANOMALY_FEATURE_NAMES`)
- **Target Variable:** **None (Unsupervised)**

## D. Methodology
- **Algorithm:** `LocalOutlierFactor(n_neighbors=20, novelty=True)` + p99 training score threshold
- **Artifact Size:** `~2.26 MB` per dataset (stores KDTree training reference slice)

## E. Evaluation (`A30` / `A31`)
- **Excluded from Full-Split `A31` Test Audit:** Prohibitively high $O(N_{\text{ref}} \cdot N_{\text{eval}})$ evaluation runtime on multi-million-row test splits; evaluated only on `100,000`-point strided subsamples in A30.
- **Decision (`A31`):** Rejected for operational serving in favor of `isolation_forest`.

## F. Artifacts
- **Model Files (`~2.26 MB` each):** `models/anomaly/{metr_la,pems_bay}/local_outlier_factor/model.joblib`
- **Supporting Files:** `baseline_stats.npz`, `feature_schema.json`, `model_config.json`, `threshold_config.json`
- **Inference:** Retained in `load_anomaly_model_bundle` only as non-recommended historical comparator.

## G. Explainability
- **Supported Method:** **Excluded (`UnsupportedModelError` in A33)** — neighbor-distance KernelSHAP is computationally impractical.

## H. Limitations
- High inference latency scaling linearly with reference set size; trained on only `10,000` points vs `150,000` for IsolationForest/Autoencoder.

## I. Intended Use
- **Appropriate:** Archived experimental benchmark only.
- **Unsupported:** Production anomaly serving or real-time explainability.
