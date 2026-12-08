# ROADGUARD A25 — Dataset Compatibility & Limitation Report

Generated At (UTC): `2026-12-07T15:26:01.925038+00:00`
Primary Supervised Risk Dataset: `dataset_traffic_accident_prediction1.csv`

| External Dataset / Artifact | On Disk | Compatible for Row-Level Fusion | Decision & Engineering Justification |
|---|---|---|---|
| `METR-LA & PEMS-BAY (traffic_harmonized.parquet)` | `True` | `False` | Traffic sensor speed timeseries (Los Angeles 2012, SF Bay Area 2017) have zero accident labels and 0/532 GPS coordinates; tabular accident dataset lacks dates and regions. |
| `A14-A16 OSMnx Road Network Graph` | `False` | `False` | Constructed road graph artifacts do not exist on disk and tabular accident records have zero GPS coordinates or road segment IDs; random assignment is prohibited. |
| `Indian 50-City Road Safety Tables (2023-2024)` | `True` | `False` | Annual city-level crash/fatality totals contain no negative (non-crash) events, no weather/time-of-day observations, and cannot be row-joined to context scenarios. |
| `Indian State & National Macro Tables (2014-2024)` | `True` | `False` | Annual state/national macro totals unsuitable for record-level supervised prediction. |
