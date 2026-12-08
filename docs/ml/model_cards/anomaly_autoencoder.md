# Model Card — Dense Autoencoder Traffic Anomaly Detector

## A. Model Identity
- **Model Name:** `autoencoder` (Dense Reconstruction Autoencoder)
- **Model Family:** `anomaly_detection`
- **Model Version:** `A30.1.0-autoencoder`
- **Experiment / Run Identifiers:** `A30` runs `dacbf985...` (`metr_la`), `7701a615...` (`pems_bay`); Artifact Bundles `anomaly_detection/autoencoder/{metr_la,pems_bay}/A30.1.0-autoencoder`
- **Current Status:** **Evaluated — Secondary / Not Selected for Production Serving in A31**

## B. Purpose
- **What it does:** Measures squared reconstruction error (`MSE`) of `10`-dimensional traffic speed & cyclical features compressed through a 4-unit bottleneck.

## C. Training Data
- **Datasets:** `metr_la` & `pems_bay` (`150,000` strided valid training samples per dataset, `10` `ANOMALY_FEATURE_NAMES`)
- **Target Variable:** **None (Unsupervised — reconstruction error proxy)**

## D. Methodology
- **Architecture:** `10 -> Dense(16, relu) -> Dense(4, relu) -> Dense(16, relu) -> Dense(10, linear)`
- **Training Config:** TensorFlow/Keras CPU, `MSE` loss, `Adam(lr=1e-3)`, `epochs=8`, `batch_size=1024`, `random_state=42`, p99 MSE train threshold

## E. Evaluation (`A31` Audit)
- **METR-LA Test Audit:** `Test Flag = 1.0402%`, `Slowdown+Drop Share = 71.54%`, **Benign `>=55 mph` FP = `7.43%`**, `Sensor Max Skew = 12.708%`
- **PEMS-BAY Test Audit:** `Test Flag = 1.2596%`, `Slowdown+Drop Share = 62.18%`, **Benign `>=55 mph` FP = `6.75%`**, `Sensor Max Skew = 12.059%`
- **Comparison (`A31`):** Not selected because non-directional MSE triggers excessive benign free-flow flags (`6.75%–7.43%` vs `isolation_forest`'s `0.0%–0.01%`) and requires TensorFlow `KERAS_HOME` isolation.

## F. Artifacts
- **Model Files (`~38.8 KB` each):** `models/anomaly/{metr_la,pems_bay}/autoencoder/model.keras`
- **Supporting Files:** `baseline_stats.npz`, `feature_schema.json`, `model_config.json`, `threshold_config.json`

## G. Explainability
- **Supported Method:** **Excluded (`UnsupportedModelError` in A33)** — symmetric MSE reconstruction lacks clean directional Shapley attribution and is TF-coupled.

## H. Limitations
- Cannot distinguish free-flow surges/recoveries from dangerous slowdowns (symmetric error).
- High benign free-flow false-positive candidate share (`~7%`).

## I. Intended Use
- **Appropriate:** Offline neural reconstruction comparator.
- **Unsupported:** Production anomaly serving or directional alert explanations.
