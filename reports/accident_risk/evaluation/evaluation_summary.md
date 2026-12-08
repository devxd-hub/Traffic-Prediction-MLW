# ROADGUARD A27 — Evaluation, Calibration & Threshold Summary

Generated At (UTC): `2026-12-07T15:42:13.914260+00:00`

| Model | ROC-AUC | PR-AUC | Brier | ECE | Th=0.50 P/R/F1 | Val-Sel Th | Val-Sel P/R/F1 | Calibrated |
|---|---:|---:|---:|---:|---|---:|---|---|
| `logistic_regression` | 0.6475 | 0.4674 | 0.2330 | 0.1905 | 0.344/0.600/0.438 | 0.40 | 0.349/0.857/0.496 | False |
| `random_forest` | 0.6382 | 0.4464 | 0.2311 | 0.1764 | 0.421/0.457/0.438 | 0.40 | 0.324/0.971/0.486 | False |
| `xgboost` | 0.5797 | 0.3411 | 0.2414 | 0.1811 | 0.348/0.457/0.395 | 0.40 | 0.330/0.857/0.476 | False |

- **Recommended Model:** `logistic_regression`
- **Rationale:** logistic_regression achieves the highest test ROC-AUC and PR-AUC, highest default-threshold recall, zero train-to-test overfitting gap, minimal artifact size, and direct linear interpretability.
