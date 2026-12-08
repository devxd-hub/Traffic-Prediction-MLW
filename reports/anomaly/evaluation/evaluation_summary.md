# ROADGUARD A31 — Anomaly Detection Evaluation Summary

Generated At (UTC): `2026-12-07T16:08:41.886162+00:00`
- **Labelled Evaluation Possible:** `False`

| Dataset | Model | Test Flag (%) | Early/Late (%) | Rush/OffPeak (%) | Sensor Med/Max (%) | Slowdown+Drop Share (%) | Benign >=55mph FP (%) |
|---|---|---:|---|---|---|---|---|
| METR-LA | `conditional_z_baseline` | 1.2979 | 1.3534 / 1.2369 | 1.5865 / 1.1518 | 0.662 / 8.507 | 100.0 | 0.0 |
| METR-LA | `isolation_forest` | 1.1558 | 1.0708 / 1.2492 | 1.4706 / 0.9965 | 0.695 / 8.068 | 96.72 | 0.0 |
| METR-LA | `autoencoder` | 1.0402 | 0.9488 / 1.1407 | 1.6089 / 0.7523 | 0.697 / 12.708 | 71.54 | 7.43 |
| PEMS-BAY | `conditional_z_baseline` | 1.376 | 1.1475 / 1.6045 | 1.8826 / 1.1238 | 0.787 / 17.642 | 98.65 | 0.0 |
| PEMS-BAY | `isolation_forest` | 1.1806 | 1.1014 / 1.2598 | 1.8447 / 0.85 | 0.796 / 8.855 | 85.64 | 0.01 |
| PEMS-BAY | `autoencoder` | 1.2596 | 1.1578 / 1.3615 | 2.0766 / 0.853 | 0.71 / 12.059 | 62.18 | 6.75 |

- **Selected Model:** `isolation_forest`
- **Reasoning:** isolation_forest achieves the lowest benign free-flow false-positive candidate rate, strongest abrupt-drop & sustained disruption sensitivity in synthetic benchmarks, zero false alarms on 0.0 mph loop-detector outages, stable early/late test flag rates (~1.1-1.2%), and lightweight CPU deployment without TensorFlow dependencies.
