# ROADGUARD A30 — Anomaly Detection Models Comparison

Generated At (UTC): `2026-12-13T10:13:19.039168+00:00`

| Dataset | Model | Train (s) | Infer (s) | Test Samples | Train p99 Th | Val Flag (%) | Test Flag (%) | Abrupt Drop Flag (%) | Expected Rush Flag (%) | Artifact (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| METR-LA | `conditional_z_baseline` | 0.0066 | 0.0671 | 1,247,252 | 4.890053 | 1.334 | 1.298 | 17.834 | 0.139 | 0.0000 |
| METR-LA | `isolation_forest` | 1.0032 | 4.1463 | 1,247,252 | 0.619224 | 1.118 | 1.16 | 14.999 | 0.221 | 1.1259 |
| METR-LA | `local_outlier_factor` | 0.8569 | 8.3094 | 100,000 | 1.632165 | 1.849 | 1.106 | 3.611 | 1.35 | 2.1550 |
| METR-LA | `autoencoder` | 2.597 | 0.6175 | 1,247,252 | 0.766626 | 1.119 | 1.052 | 9.163 | 1.153 | 0.0372 |
| PEMS-BAY | `conditional_z_baseline` | 0.0062 | 0.1987 | 3,387,583 | 4.119145 | 1.34 | 1.376 | 29.359 | 0.283 | 0.0000 |
| PEMS-BAY | `isolation_forest` | 1.0573 | 11.5127 | 3,387,583 | 0.634263 | 1.356 | 1.169 | 18.081 | 0.691 | 1.0822 |
| PEMS-BAY | `local_outlier_factor` | 1.2138 | 11.879 | 100,000 | 1.644243 | 1.567 | 1.747 | 9.053 | 1.479 | 2.1550 |
| PEMS-BAY | `autoencoder` | 2.5481 | 1.1791 | 3,387,583 | 1.163338 | 1.318 | 1.216 | 11.277 | 1.783 | 0.0373 |
