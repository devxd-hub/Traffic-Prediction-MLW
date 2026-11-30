# ROADGUARD Master Taskbook A4 – Data Cleaning Summary Report

# ROADGUARD A4 Data Cleaning Audit: dataset_traffic_accident_prediction1

- **Source File**: `dataset_traffic_accident_prediction1.csv`
- **Original Rows**: 840
- **Clean Output Rows**: 784
- **Quarantined Rows**: 56
- **Confirmed Duplicates Removed**: 14
- **Corrected Records**: 0
- **Imputed Values**: 518

## Data Quality Metrics

| Metric | Count |
| :--- | :--- |
| Exact Duplicates Found | 14 |
| Logical Duplicates Flagged | 0 |
| Invalid Timestamps | 0 |
| Invalid Geographic Values | 0 |
| Numerical Issues / Outliers Flagged | 24 |

## Unresolved Semantics & Warnings

- ⚠️ Speed limits up to 213 km/h present in source; retained and flagged as outliers (not deleted without domain confirmation).
- ⚠️ Driver_Experience and Driver_Age have narrow margins; records with Experience > Age isolated into quarantine.

---

# ROADGUARD A4 Data Cleaning Audit: METR-LA

- **Source File**: `METR-LA.csv`
- **Original Rows**: 34272
- **Clean Output Rows**: 34272
- **Quarantined Rows**: 0
- **Confirmed Duplicates Removed**: 0
- **Corrected Records**: 0
- **Imputed Values**: 0

## Data Quality Metrics

| Metric | Count |
| :--- | :--- |
| Exact Duplicates Found | 0 |
| Logical Duplicates Flagged | 0 |
| Invalid Timestamps | 0 |
| Invalid Geographic Values | 0 |
| Numerical Issues / Outliers Flagged | 575302 |

## Unresolved Semantics & Warnings

- ⚠️ 575302 zero-speed readings identified as sensor outages/unavailabilities. Retained as legitimate measurements to avoid fabricating traffic.

---

# ROADGUARD A4 Data Cleaning Audit: PEMS-BAY

- **Source File**: `PEMS-BAY.csv`
- **Original Rows**: 52116
- **Clean Output Rows**: 52116
- **Quarantined Rows**: 0
- **Confirmed Duplicates Removed**: 0
- **Corrected Records**: 0
- **Imputed Values**: 0

## Data Quality Metrics

| Metric | Count |
| :--- | :--- |
| Exact Duplicates Found | 0 |
| Logical Duplicates Flagged | 0 |
| Invalid Timestamps | 0 |
| Invalid Geographic Values | 0 |
| Numerical Issues / Outliers Flagged | 521 |

## Unresolved Semantics & Warnings

- ⚠️ 521 zero-speed readings identified as sensor outages/unavailabilities. Retained as legitimate measurements to avoid fabricating traffic.

---

# ROADGUARD A4 Data Cleaning Audit: road-accidents-2024-cities-accidents-fatalities

- **Source File**: `road-accidents-2024-cities-accidents-fatalities.csv`
- **Original Rows**: 51
- **Clean Output Rows**: 50
- **Quarantined Rows**: 0
- **Confirmed Duplicates Removed**: 0
- **Corrected Records**: 300
- **Imputed Values**: 0

## Data Quality Metrics

| Metric | Count |
| :--- | :--- |
| Exact Duplicates Found | 0 |
| Logical Duplicates Flagged | 0 |
| Invalid Timestamps | 0 |
| Invalid Geographic Values | 0 |
| Numerical Issues / Outliers Flagged | 0 |

## Unresolved Semantics & Warnings

- ⚠️ Separated 0 summary/total rows from observation dataset into dedicated summary archive.

---

# ROADGUARD A4 Data Cleaning Audit: road-accidents-2024-cities-fatalities-mode

- **Source File**: `road-accidents-2024-cities-fatalities-mode.csv`
- **Original Rows**: 51
- **Clean Output Rows**: 50
- **Quarantined Rows**: 0
- **Confirmed Duplicates Removed**: 0
- **Corrected Records**: 100
- **Imputed Values**: 0

## Data Quality Metrics

| Metric | Count |
| :--- | :--- |
| Exact Duplicates Found | 0 |
| Logical Duplicates Flagged | 0 |
| Invalid Timestamps | 0 |
| Invalid Geographic Values | 0 |
| Numerical Issues / Outliers Flagged | 0 |

## Unresolved Semantics & Warnings

- ⚠️ Separated 0 summary/total rows from observation dataset into dedicated summary archive.

---

# ROADGUARD A4 Data Cleaning Audit: road-accidents-2024-cities-fatalities-traffic-violation

- **Source File**: `road-accidents-2024-cities-fatalities-traffic-violation.csv`
- **Original Rows**: 51
- **Clean Output Rows**: 50
- **Quarantined Rows**: 0
- **Confirmed Duplicates Removed**: 0
- **Corrected Records**: 0
- **Imputed Values**: 0

## Data Quality Metrics

| Metric | Count |
| :--- | :--- |
| Exact Duplicates Found | 0 |
| Logical Duplicates Flagged | 0 |
| Invalid Timestamps | 0 |
| Invalid Geographic Values | 0 |
| Numerical Issues / Outliers Flagged | 0 |

## Unresolved Semantics & Warnings

- ⚠️ Separated 0 summary/total rows from observation dataset into dedicated summary archive.

---

# ROADGUARD A4 Data Cleaning Audit: road-accidents-2024-fatality-road-user

- **Source File**: `road-accidents-2024-fatality-road-user.csv`
- **Original Rows**: 19
- **Clean Output Rows**: 9
- **Quarantined Rows**: 10
- **Confirmed Duplicates Removed**: 0
- **Corrected Records**: 18
- **Imputed Values**: 0

## Data Quality Metrics

| Metric | Count |
| :--- | :--- |
| Exact Duplicates Found | 0 |
| Logical Duplicates Flagged | 0 |
| Invalid Timestamps | 0 |
| Invalid Geographic Values | 0 |
| Numerical Issues / Outliers Flagged | 0 |

## Unresolved Semantics & Warnings

- ⚠️ Separated 10 summary/total rows from observation dataset into dedicated summary archive.

---

# ROADGUARD A4 Data Cleaning Audit: road-accidents-2024-safety-device

- **Source File**: `road-accidents-2024-safety-device.csv`
- **Original Rows**: 5
- **Clean Output Rows**: 2
- **Quarantined Rows**: 3
- **Confirmed Duplicates Removed**: 0
- **Corrected Records**: 8
- **Imputed Values**: 0

## Data Quality Metrics

| Metric | Count |
| :--- | :--- |
| Exact Duplicates Found | 0 |
| Logical Duplicates Flagged | 0 |
| Invalid Timestamps | 0 |
| Invalid Geographic Values | 0 |
| Numerical Issues / Outliers Flagged | 0 |

## Unresolved Semantics & Warnings

- ⚠️ Separated 3 summary/total rows from observation dataset into dedicated summary archive.

---

# ROADGUARD A4 Data Cleaning Audit: road-accidents-2024-states-fatalities

- **Source File**: `road-accidents-2024-states-fatalities.csv`
- **Original Rows**: 39
- **Clean Output Rows**: 37
- **Quarantined Rows**: 1
- **Confirmed Duplicates Removed**: 0
- **Corrected Records**: 179
- **Imputed Values**: 0

## Data Quality Metrics

| Metric | Count |
| :--- | :--- |
| Exact Duplicates Found | 0 |
| Logical Duplicates Flagged | 0 |
| Invalid Timestamps | 0 |
| Invalid Geographic Values | 0 |
| Numerical Issues / Outliers Flagged | 0 |

## Unresolved Semantics & Warnings

- ⚠️ Separated 1 summary/total rows from observation dataset into dedicated summary archive.

---

# ROADGUARD A4 Data Cleaning Audit: road-accidents-2024-states-road-accidents

- **Source File**: `road-accidents-2024-states-road-accidents.csv`
- **Original Rows**: 39
- **Clean Output Rows**: 37
- **Quarantined Rows**: 1
- **Confirmed Duplicates Removed**: 0
- **Corrected Records**: 215
- **Imputed Values**: 0

## Data Quality Metrics

| Metric | Count |
| :--- | :--- |
| Exact Duplicates Found | 0 |
| Logical Duplicates Flagged | 0 |
| Invalid Timestamps | 0 |
| Invalid Geographic Values | 0 |
| Numerical Issues / Outliers Flagged | 0 |

## Unresolved Semantics & Warnings

- ⚠️ Separated 1 summary/total rows from observation dataset into dedicated summary archive.

---

# ROADGUARD A4 Data Cleaning Audit: road-accidents-2024-type-of-collision

- **Source File**: `road-accidents-2024-type-of-collision.csv`
- **Original Rows**: 19
- **Clean Output Rows**: 9
- **Quarantined Rows**: 10
- **Confirmed Duplicates Removed**: 0
- **Corrected Records**: 54
- **Imputed Values**: 0

## Data Quality Metrics

| Metric | Count |
| :--- | :--- |
| Exact Duplicates Found | 0 |
| Logical Duplicates Flagged | 0 |
| Invalid Timestamps | 0 |
| Invalid Geographic Values | 0 |
| Numerical Issues / Outliers Flagged | 0 |

## Unresolved Semantics & Warnings

- ⚠️ Separated 10 summary/total rows from observation dataset into dedicated summary archive.

---

# ROADGUARD A4 Data Cleaning Audit: road-accidents-2024-type-of-license

- **Source File**: `road-accidents-2024-type-of-license.csv`
- **Original Rows**: 9
- **Clean Output Rows**: 4
- **Quarantined Rows**: 5
- **Confirmed Duplicates Removed**: 0
- **Corrected Records**: 20
- **Imputed Values**: 0

## Data Quality Metrics

| Metric | Count |
| :--- | :--- |
| Exact Duplicates Found | 0 |
| Logical Duplicates Flagged | 0 |
| Invalid Timestamps | 0 |
| Invalid Geographic Values | 0 |
| Numerical Issues / Outliers Flagged | 0 |

## Unresolved Semantics & Warnings

- ⚠️ Separated 5 summary/total rows from observation dataset into dedicated summary archive.

---

# ROADGUARD A4 Data Cleaning Audit: road-accidents-2024-type-of-violation

- **Source File**: `road-accidents-2024-type-of-violation.csv`
- **Original Rows**: 13
- **Clean Output Rows**: 7
- **Quarantined Rows**: 6
- **Confirmed Duplicates Removed**: 0
- **Corrected Records**: 42
- **Imputed Values**: 0

## Data Quality Metrics

| Metric | Count |
| :--- | :--- |
| Exact Duplicates Found | 0 |
| Logical Duplicates Flagged | 0 |
| Invalid Timestamps | 0 |
| Invalid Geographic Values | 0 |
| Numerical Issues / Outliers Flagged | 0 |

## Unresolved Semantics & Warnings

- ⚠️ Separated 6 summary/total rows from observation dataset into dedicated summary archive.

---

# ROADGUARD A4 Data Cleaning Audit: road-accidents-2024-victims-crime-vehicle

- **Source File**: `road-accidents-2024-victims-crime-vehicle.csv`
- **Original Rows**: 20
- **Clean Output Rows**: 10
- **Quarantined Rows**: 10
- **Confirmed Duplicates Removed**: 0
- **Corrected Records**: 72
- **Imputed Values**: 0

## Data Quality Metrics

| Metric | Count |
| :--- | :--- |
| Exact Duplicates Found | 0 |
| Logical Duplicates Flagged | 0 |
| Invalid Timestamps | 0 |
| Invalid Geographic Values | 0 |
| Numerical Issues / Outliers Flagged | 0 |

## Unresolved Semantics & Warnings

- ⚠️ Separated 10 summary/total rows from observation dataset into dedicated summary archive.

---

# ROADGUARD A4 Data Cleaning Audit: road-accidents-registrations-density-2014-24

- **Source File**: `road-accidents-registrations-density-2014-24.csv`
- **Original Rows**: 15
- **Clean Output Rows**: 12
- **Quarantined Rows**: 1
- **Confirmed Duplicates Removed**: 0
- **Corrected Records**: 30
- **Imputed Values**: 0

## Data Quality Metrics

| Metric | Count |
| :--- | :--- |
| Exact Duplicates Found | 0 |
| Logical Duplicates Flagged | 0 |
| Invalid Timestamps | 0 |
| Invalid Geographic Values | 0 |
| Numerical Issues / Outliers Flagged | 0 |

## Unresolved Semantics & Warnings

- ⚠️ Separated 1 summary/total rows from observation dataset into dedicated summary archive.

---

