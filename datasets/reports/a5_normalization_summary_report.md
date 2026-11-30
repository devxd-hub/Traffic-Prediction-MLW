# ROADGUARD Master Taskbook A5 – Data Normalization and Transformation Report

## 1. Tabular Accident Prediction Dataset

- Input observations: 784
- Transformed feature columns: 53
- **Target Column**: `Accident` (preserved intact without scaling)
- **Ordinal Encoding**: `Accident_Severity` encoded as [Unknown: 0, Low: 1, Moderate: 2, High: 3]
- **One-Hot Encoding**: Weather, Road_Type, Time_of_Day, Road_Condition, Vehicle_Type, Road_Light_Condition
- **Standard Scaler**: Speed_Limit, Number_of_Vehicles, Driver_Age, Driver_Experience

## 2. Sensor Traffic Network Speed Normalization

### METR-LA
- Scaler: Global Network Standardizer (0.0 sensor dropouts masked during parameter fitting)
- Mean speed: 58.587 mph, Std speed: 12.83 mph
- Output file: `METR-LA_normalized.csv`

### PEMS-BAY
- Scaler: Global Network Standardizer (0.0 sensor dropouts masked during parameter fitting)
- Mean speed: 62.415 mph, Std speed: 9.64 mph
- Output file: `PEMS-BAY_normalized.csv`

## 3. Data Leakage & Reproducibility Verification

- All transformation parameters frozen into JSON metadata in `datasets/reports/a5_normalization_metadata/`.
- All numerical transformations verified strictly invertible via `inverse_transform`.
