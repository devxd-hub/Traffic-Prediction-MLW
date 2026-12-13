# ROADGUARD A26 — Baseline Feature Importance & Coefficient Report

> Note: Coefficients and split importances capture statistical association within this dataset conditioned on covariates and **never establish causal accident mechanisms**.

## `logistic_regression`
- **Method:** Standardized Log-Odds Coefficients (with L2 penalty & balanced class weights) + Validation Permutation ROC-AUC Importance
- **Note:** Positive coefficients indicate higher predicted log-odds relative to reference baseline within the training distribution conditioned on other covariates. Association only — NOT proof of causation.

| Rank | Feature | Coef (Log-Odds) | Odds Ratio | Direction | Val Perm ROC-AUC Drop |
|---:|---|---:|---:|---|---:|
| 1 | `Driver_Age_was_missing` | -0.7939 | 0.4521 | lower_risk_association | -0.0381 |
| 2 | `Driver_Alcohol_was_missing` | +0.7172 | 2.0487 | higher_risk_association | -0.0070 |
| 3 | `Number_of_Vehicles_was_missing` | -0.5376 | 0.5842 | lower_risk_association | -0.0088 |
| 4 | `is_low_visibility` | +0.3901 | 1.4771 | higher_risk_association | +0.0322 |
| 5 | `Speed_Limit_was_missing` | +0.3636 | 1.4385 | higher_risk_association | -0.0209 |
| 6 | `Traffic_Density_was_missing` | +0.3625 | 1.4370 | higher_risk_association | -0.0031 |
| 7 | `Road_Light_Condition_No Light` | -0.3164 | 0.7288 | lower_risk_association | -0.0368 |
| 8 | `Road_Light_Condition_Daylight` | +0.2919 | 1.3390 | higher_risk_association | -0.0377 |
| 9 | `Vehicle_Type_Bus` | +0.2888 | 1.3348 | higher_risk_association | -0.0026 |
| 10 | `Weather_Snowy` | +0.2881 | 1.3339 | higher_risk_association | +0.0068 |
| 11 | `Road_Condition_Wet` | -0.2409 | 0.7859 | lower_risk_association | +0.0008 |
| 12 | `driver_license_margin_flag` | -0.2386 | 0.7877 | lower_risk_association | +0.0000 |
| 13 | `Driver_Experience_was_missing` | -0.2231 | 0.8000 | lower_risk_association | -0.0172 |
| 14 | `is_adverse_road_condition` | -0.2098 | 0.8107 | lower_risk_association | -0.0177 |
| 15 | `Weather_Clear` | +0.2005 | 1.2220 | higher_risk_association | +0.0011 |

## `random_forest`
- **Method:** Tree Impurity/Gain Importance + Validation Permutation ROC-AUC Importance
- **Note:** Measures predictive split reliance inside this tabular dataset. Does NOT establish causal accident mechanisms.

| Rank | Feature | Intrinsic Importance | Val Perm ROC-AUC Drop |
|---:|---|---:|---:|
| 1 | `Driver_Experience` | 0.1213 | -0.0025 |
| 2 | `Driver_Age` | 0.1151 | +0.0094 |
| 3 | `driver_age_minus_experience` | 0.0682 | -0.0107 |
| 4 | `Number_of_Vehicles` | 0.0563 | -0.0161 |
| 5 | `Speed_Limit` | 0.0421 | -0.0059 |
| 6 | `is_adverse_road_condition` | 0.0281 | -0.0014 |
| 7 | `Traffic_Density` | 0.0277 | -0.0150 |
| 8 | `time_of_day_approx_hour` | 0.0274 | +0.0069 |
| 9 | `time_of_day_cos` | 0.0249 | -0.0027 |
| 10 | `time_of_day_sin` | 0.0233 | +0.0179 |
| 11 | `missing_feature_count` | 0.0233 | -0.0124 |
| 12 | `Road_Condition_Dry` | 0.0212 | +0.0022 |
| 13 | `Weather_Rainy` | 0.0202 | -0.0010 |
| 14 | `Road_Condition_Under Construction` | 0.0187 | -0.0123 |
| 15 | `Weather_Clear` | 0.0186 | -0.0069 |

## `xgboost`
- **Method:** Tree Impurity/Gain Importance + Validation Permutation ROC-AUC Importance
- **Note:** Measures predictive split reliance inside this tabular dataset. Does NOT establish causal accident mechanisms.

| Rank | Feature | Intrinsic Importance | Val Perm ROC-AUC Drop |
|---:|---|---:|---:|
| 1 | `Vehicle_Type_Truck` | 0.0296 | -0.0068 |
| 2 | `is_adverse_road_condition` | 0.0290 | +0.0006 |
| 3 | `Road_Condition_Dry` | 0.0284 | -0.0003 |
| 4 | `Vehicle_Type_Car` | 0.0278 | +0.0017 |
| 5 | `Driver_Age` | 0.0272 | +0.0134 |
| 6 | `Road_Condition_Wet` | 0.0269 | +0.0065 |
| 7 | `time_of_day_approx_hour` | 0.0263 | -0.0018 |
| 8 | `Driver_Experience` | 0.0257 | -0.0157 |
| 9 | `Road_Type_City Road` | 0.0253 | -0.0047 |
| 10 | `Driver_Age_was_missing` | 0.0252 | -0.0437 |
| 11 | `time_of_day_cos` | 0.0246 | -0.0038 |
| 12 | `driver_age_minus_experience` | 0.0244 | -0.0037 |
| 13 | `Number_of_Vehicles` | 0.0236 | -0.0100 |
| 14 | `Speed_Limit_was_missing` | 0.0234 | -0.0023 |
| 15 | `Road_Light_Condition_No Light` | 0.0230 | -0.0081 |
