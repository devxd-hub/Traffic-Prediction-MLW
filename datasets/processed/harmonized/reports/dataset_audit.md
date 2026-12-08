# ROADGUARD Primary Dataset Audit Report

Generated at: `2026-12-07T09:19:48.003846+00:00`

## 1. Primary Datasets Inspected

| Dataset | File Size (MB) | Rows | Columns | Included in Harmonized | Notes |
|---|---:|---:|---:|---|---|
| `dataset_traffic_accident_prediction1` | 0.0658 | 840 | 14 | No | Snapshot tabular accident classification dataset without timestamps, sensor IDs, or measured traffic speeds. |
| `METR-LA` | 69.4625 | 34,272 | 208 | Yes | 300s (5min) |
| `PEMS-BAY` | 81.7972 | 52,116 | 326 | Yes | 300s (5min) |
| `road-accidents-2024-cities-accidents-fatalities` | 0.0033 | 51 | 14 | No | Annual/aggregate Indian city/state road safety statistical report; incompatible with 5-minute sensor time-series. |
| `road-accidents-2024-cities-fatalities-mode` | 0.0019 | 51 | 11 | No | Annual/aggregate Indian city/state road safety statistical report; incompatible with 5-minute sensor time-series. |
| `road-accidents-2024-cities-fatalities-traffic-violation` | 0.0016 | 51 | 9 | No | Annual/aggregate Indian city/state road safety statistical report; incompatible with 5-minute sensor time-series. |
| `road-accidents-2024-fatality-road-user` | 0.0008 | 19 | 4 | No | Annual/aggregate Indian city/state road safety statistical report; incompatible with 5-minute sensor time-series. |
| `road-accidents-2024-safety-device` | 0.0003 | 5 | 5 | No | Annual/aggregate Indian city/state road safety statistical report; incompatible with 5-minute sensor time-series. |
| `road-accidents-2024-states-fatalities` | 0.0025 | 39 | 13 | No | Annual/aggregate Indian city/state road safety statistical report; incompatible with 5-minute sensor time-series. |
| `road-accidents-2024-states-road-accidents` | 0.0028 | 39 | 14 | No | Annual/aggregate Indian city/state road safety statistical report; incompatible with 5-minute sensor time-series. |
| `road-accidents-2024-type-of-collision` | 0.0013 | 19 | 10 | No | Annual/aggregate Indian city/state road safety statistical report; incompatible with 5-minute sensor time-series. |
| `road-accidents-2024-type-of-license` | 0.0006 | 9 | 7 | No | Annual/aggregate Indian city/state road safety statistical report; incompatible with 5-minute sensor time-series. |
| `road-accidents-2024-type-of-violation` | 0.0011 | 13 | 10 | No | Annual/aggregate Indian city/state road safety statistical report; incompatible with 5-minute sensor time-series. |
| `road-accidents-2024-victims-crime-vehicle` | 0.0015 | 20 | 11 | No | Annual/aggregate Indian city/state road safety statistical report; incompatible with 5-minute sensor time-series. |
| `road-accidents-registrations-density-2014-24` | 0.0008 | 15 | 8 | No | Annual/aggregate Indian city/state road safety statistical report; incompatible with 5-minute sensor time-series. |

## 2. Key Quality Findings
- **METR-LA**: 34,272 timestamps x 207 sensors (7,094,304 observations), strict 5-min sampling, 0 NaNs, 575,302 zero readings (8.1094%, known detector dropouts).
- **PEMS-BAY**: 52,116 timestamps x 325 sensors (16,937,700 observations), 5-min sampling with 1 DST spring-forward gap (`01:05:00` jump on `2017-03-12`), 0 NaNs, 521 zero readings (0.0031%).
- **dataset_traffic_accident_prediction1**: 840 rows (42 rows with missing values quarantined by A4 cleaning, 14 exact duplicate rows). Excluded from time-series speed harmonization due to lack of timestamps, sensor IDs, and measured speeds.
- **Indian 2024 Statistical CSVs (12 files)**: Aggregate annual/multi-year city and state safety statistics; retained in A4/A7 processed outputs and excluded from 5-minute sensor harmonization.
