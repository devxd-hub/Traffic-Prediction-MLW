# ROADGUARD A30 — Anomaly Detection Models Comparison

Generated At (UTC): `2026-12-07T16:00:11.350668+00:00`

| Dataset | Model | Train (s) | Infer (s) | Test Samples | Train p99 Th | Val Flag (%) | Test Flag (%) | Abrupt Drop Flag (%) | Expected Rush Flag (%) | Artifact (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| METR-LA | `conditional_z_baseline` | 0.0069 | 0.0739 | 1,247,252 | 4.890053 | 1.334 | 1.298 | 17.834 | 0.139 | 0.0000 |
| METR-LA | `isolation_forest` | 1.0672 | 5.1084 | 1,247,252 | 0.620345 | 1.113 | 1.156 | 14.933 | 0.226 | 1.1227 |
| METR-LA | `local_outlier_factor` | 1.485 | 15.1573 | 100,000 | 1.632165 | 1.849 | 1.106 | 3.611 | 1.35 | 2.1550 |
| METR-LA | `autoencoder` | 2.7633 | 0.5919 | 1,247,252 | 0.76736 | 1.105 | 1.04 | 9.05 | 1.135 | 0.0370 |
| PEMS-BAY | `conditional_z_baseline` | 0.0086 | 0.2529 | 3,387,583 | 4.119145 | 1.34 | 1.376 | 29.359 | 0.283 | 0.0000 |
| PEMS-BAY | `isolation_forest` | 1.3283 | 12.7263 | 3,387,583 | 0.634456 | 1.37 | 1.181 | 18.202 | 0.707 | 1.0832 |
| PEMS-BAY | `local_outlier_factor` | 1.7901 | 17.7221 | 100,000 | 1.644243 | 1.567 | 1.747 | 9.053 | 1.479 | 2.1550 |
| PEMS-BAY | `autoencoder` | 2.7851 | 1.4825 | 3,387,583 | 1.12544 | 1.333 | 1.26 | 12.989 | 1.552 | 0.0370 |
