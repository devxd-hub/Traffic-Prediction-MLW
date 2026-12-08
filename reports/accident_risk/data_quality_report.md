# ROADGUARD A25 — Accident Risk Data Quality Report

Generated At (UTC): `2026-12-07T15:26:01.922509+00:00`

## 1. Source Audit & Quarantine Summary
- **Source Dataset:** `dataset_traffic_accident_prediction1.csv`
- **Raw Rows:** `840`
- **Quarantined Rows:** `56` (`{'MISSING_TARGET_ACCIDENT': 42, 'CONFIRMED_EXACT_DUPLICATE': 14}`)
- **Prepared Clean Rows:** `784`
- **Post-Deduplication Exact Duplicates:** `0`
- **Missing Values Across Model-Ready Splits:** `0`

## 2. Class Balance (Zero Synthetic Negatives Fabricated)
- **Positive (`accident_risk_label = 1`):** `234` (`29.85%`)
- **Negative (`accident_risk_label = 0`):** `550`
- **Negative-to-Positive Ratio:** `2.3504 : 1`

## 3. Stratified Split Verification (`70% / 15% / 15%`)

| Split | Rows | Positive (`1`) | Negative (`0`) | Positive Rate (%) |
|---|---:|---:|---:|---:|
| `train` | 549 | 164 | 385 | 29.87% |
| `val` | 117 | 35 | 82 | 29.91% |
| `test` | 118 | 35 | 83 | 29.66% |

## 4. Anomaly & Leakage Controls
- **`Accident_Severity` Exclusion:** Dropped both `Accident_Severity` and `Accident_Severity_was_missing` strictly before split/feature engineering to eliminate post-event leakage.
- **Speed Limit Outliers (`> 140`):** `24` rows retained and explicitly flagged (`flag_speed_outlier = 1`).
- **Narrow Driver Age/Experience Margin (`Exp > Age - 14`):** `766` rows flagged (`driver_license_margin_flag = 1`), indicating synthetic-like source records.
- **Geography & Timestamps:** Zero coordinates, zero road segment IDs, and zero calendar timestamps in primary source.

## 5. Separate Macro Indian City Reference Profile
- **Cities Matched & Validated (`INDIA_BBOX`):** `50` / `50`
- **2024 Aggregate Accidents (50 cities):** `82,127`
- **2024 Aggregate Fatalities (50 cities):** `17,186`
