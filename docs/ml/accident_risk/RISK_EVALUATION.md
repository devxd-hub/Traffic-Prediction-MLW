# ROADGUARD A27 — Risk Evaluation, Calibration & Threshold Analysis

**Status:** Completed (Evaluated, Audited for Calibration Sufficiency, Verified)
**Modules:** `backend/app/ml/accident_risk/evaluation.py`, `training/accident_risk/evaluate_risk_models.py`
**Evaluation Dataset:** Untouched held-out `test` split (`datasets/processed/accident_risk/splits/test.parquet`, `n = 118`: `35` positive [`29.66%`], `83` negative [`70.34%`]). Calibration fitting & threshold/tier derivations use strictly `val.parquet` (`n = 117`: `35+` / `82-`).

---

## 1. Held-Out Test Split Evaluation (`n = 118`, `Threshold = 0.50`)

All 3 trained A26 baseline models (`logistic_regression`, `random_forest`, `xgboost`) were evaluated consistently on identical untouched test records.

### 1.1 Summary Comparison Table

| Model | ROC-AUC | PR-AUC | Brier Score | ECE (5-Bin) | Accuracy | Balanced Acc | Class-1 Precision | Class-1 Recall | Class-1 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `logistic_regression` | **0.6475** | **0.4674** | 0.2330 | 0.1905 | 0.5424 | 0.5590 | 0.3443 | **0.6000** | 0.4375 |
| `random_forest` | 0.6382 | 0.4464 | **0.2311** | **0.1764** | **0.6525** | **0.5960** | **0.4211** | 0.4571 | **0.4384** |
| `xgboost` | 0.5797 | 0.3411 | 0.2414 | 0.1811 | 0.5847 | 0.5478 | 0.3478 | 0.4571 | 0.3951 |
| *Prevalence Reference* | *0.5000* | *0.2966* | *0.2086* | — | *0.7034* | *0.5000* | *0.0000* | *0.0000* | *0.0000* |

### 1.2 Class-Wise Breakdown & False-Positive / False-Negative Behaviour (`Threshold = 0.50`)

| Model | Confusion Matrix (`TN / FP / FN / TP`) | FPR (`FP / 83`) | FNR (`FN / 35`) | Class-0 P / R / F1 (`n=83`) | Class-1 P / R / F1 (`n=35`) |
|---|---|---|---|---|---|
| `logistic_regression` | `43 / 40 / 14 / 21` | `48.19%` | **`40.00%`** | `0.7544 / 0.5181 / 0.6143` | `0.3443 / 0.6000 / 0.4375` |
| `random_forest` | `61 / 22 / 19 / 16` | **`26.51%`** | `54.29%` | `0.7625 / 0.7349 / 0.7485` | `0.4211 / 0.4571 / 0.4384` |
| `xgboost` | `53 / 30 / 19 / 16` | `36.14%` | `54.29%` | `0.7361 / 0.6386 / 0.6839` | `0.3478 / 0.4571 / 0.3951` |

*Single-Class Safety Handling:* `compute_detailed_classification_report()` explicitly inspects `np.unique(y_true)`. Whenever only one class is present, it sets `status="SINGLE_CLASS_WARNING"`, returns `roc_auc=None` / `pr_auc=None`, and lists `undefined_metrics=["roc_auc", "pr_auc"]` without silently dropping fields.

---

## 2. Probability Distribution & Calibration Investigation

### 2.1 Score Distributions (Uncalibrated Outputs)
Because all three baselines trained with balanced class weighting (`class_weight="balanced"` / `scale_pos_weight=2.3476`), predicted score distributions center near `~0.47–0.49` rather than the empirical prevalence `0.2966`, creating systematic upward probability bias (`ECE = 0.1764–0.1905`):
- `logistic_regression`: test `[min=0.2330, median=0.5111, mean=0.4871, max=0.7334]`
- `random_forest`: compressed test range `[min=0.3472, median=0.4728, mean=0.4731, max=0.5875]`
- `xgboost`: test `[min=0.1240, median=0.4708, mean=0.4777, max=0.7422]`

### 2.2 Post-Hoc Calibration Comparison (`Fit on val [n=117], Evaluated on test [n=118]`)

| Model | Uncalibrated Test AUC / Brier / ECE | Platt Sigmoid Slope (Val) | Platt Test AUC / Brier / ECE | Isotonic Levels (Val) | Isotonic Test AUC / Brier / ECE | Calibration Verdict |
|---|---|---:|---|---:|---|---|
| `logistic_regression` | `0.6475 / 0.2330 / 0.1905` | **`-0.3421`** | `0.3525 / 0.2189 / 0.0050` | `7` | `0.6250 / 0.2059 / 0.0059` | **`NOT_APPLIED`** |
| `random_forest` | `0.6382 / 0.2311 / 0.1764` | **`-0.1998`** | `0.3618 / 0.2107 / 0.0007` | `4` | `0.6055 / 0.2019 / 0.0246` | **`NOT_APPLIED`** |
| `xgboost` | `0.5797 / 0.2414 / 0.1811` | **`-0.1454`** | `0.4203 / 0.2106 / 0.0017` | `6` | `0.5081 / 0.2201 / 0.0600` | **`NOT_APPLIED`** |

### 2.3 Calibration Decision (`NOT_APPLIED_INSUFFICIENT_VALIDATION_DATA`)
Post-hoc calibration was **deliberately NOT applied** by our automated sufficiency gate (`evaluate_posthoc_calibration`) for three verified empirical reasons:
1. **Insufficient Validation Size:** `n_val = 117` (`35` positive events) falls well below minimum stable calibration support (`>= 200` samples, `>= 50` positives) and has validation ROC-AUC `0.4439–0.4836 <= 0.50`.
2. **Platt Scaling Slope Inversion:** Sigmoid/Platt regression fit on noisy validation scores yields **negative slopes (`-0.3421`, `-0.1998`, `-0.1454`)**, catastrophically inverting test ROC-AUC (`0.6475 -> 0.3525`).
3. **Isotonic Step Collapse & Ranking Degradation:** Isotonic regression collapses continuous scores into only **4–7 step bins** and degrades test ROC-AUC on every model (`0.6475 -> 0.6250`, `0.6382 -> 0.6055`, `0.5797 -> 0.5081`); its lower Brier/ECE solely reflects mean-shrinkage toward `~0.30`.

Accordingly, outputs remain explicitly framed as **uncalibrated Relative Scenario Risk Scores**, not true event probabilities.

---

## 3. Threshold Trade-Offs & Relative Risk Categories

### 3.1 Threshold Sweep on `logistic_regression` (Test Split, `n=118`)

| Threshold | Precision (Pos) | Recall (Pos) | F1 (Pos) | Balanced Acc | False Positives (`FP`) | False Negatives (`FN`) |
|---:|---:|---:|---:|---:|---:|---:|
| `0.40` *(Val-Selected)* | `0.3488` | **`0.8571`** | **`0.4959`** | `0.5912` | `56` (`FPR 67.5%`) | **`5`** (`FNR 14.3%`) |
| `0.45` | `0.3649` | `0.7714` | `0.4954` | **`0.6026`** | `47` (`FPR 56.6%`) | `8` (`FNR 22.9%`) |
| `0.50` *(Default)* | `0.3443` | `0.6000` | `0.4375` | `0.5590` | `40` (`FPR 48.2%`) | `14` (`FNR 40.0%`) |
| `0.55` | `0.3864` | `0.4857` | `0.4304` | `0.5742` | `27` (`FPR 32.5%`) | `18` (`FNR 51.4%`) |

- **Trade-Off & Selection Rule (`select_operating_threshold`):** Maximizing validation F1 subject to `Recall >= 0.55` (prioritizing missed hazard reduction `FN` over false alerts `FP`) selects **`threshold = 0.40`** across models on `val`. At `0.40` on `logistic_regression`, false negatives drop from `14` to **`5`** (`Recall = 85.7%`), at the cost of raising false positives (`40 -> 56`). Note: because `0.40` relies on a `117`-row validation sweep, deployments requiring lower alert fatigue can use `0.45` (Balanced Acc `0.6026`) or `0.50` (`FP=40`) as a configurable tolerance parameter.

### 3.2 Relative Risk Categories (Derived Strictly From Validation Score Tertiles)
Instead of arbitrary static probability cutoffs (which leave categories empty when Random Forest scores stay in `[0.30, 0.59]`), **tertile cutoffs (`33.3rd` & `66.7th` percentiles of validation predictions)** define reproducible **Relative Risk Tiers** (`LOW_RELATIVE_RISK`, `MODERATE_RELATIVE_RISK`, `ELEVATED_RELATIVE_RISK`):

| Model | Val Tertile Cutoffs (`q33 / q67`) | `LOW_RELATIVE_RISK` Obs Rate (`n`) | `MODERATE_RELATIVE_RISK` Obs Rate (`n`) | `ELEVATED_RELATIVE_RISK` Obs Rate (`n`) |
|---|---|---|---|---|
| `logistic_regression` | `0.4183 / 0.5104` | `17.65%` (`6 / 34`) | `36.00%` (`9 / 25`) | `33.90%` (`20 / 59`) |
| `random_forest` | `0.4383 / 0.4800` | `14.29%` (`4 / 28`) | `29.73%` (`11 / 37`) | `37.74%` (`20 / 53`) |
| `xgboost` | `0.4313 / 0.5042` | `21.43%` (`9 / 42`) | `35.48%` (`11 / 31`) | `33.33%` (`15 / 45`) |

*Limitation:* With only `118` test rows per split, small bin counts cause minor non-monotonicity between Moderate and Elevated bins on linear/XGBoost tertiles (`36.0%` vs `33.9%`).

---

## 4. Final Model Comparison & Practical Selection

- **Selected Primary Model:** **`logistic_regression`** (`models/accident_risk/baseline/logistic_regression/model.joblib`)
- **Best by Recall (0.50 threshold):** `logistic_regression` (`0.6000` vs `0.4571` RF/XGB)
- **Best by Precision & F1 (0.50 threshold):** `random_forest` (`Precision 0.4211`, `F1 0.4384`)
- **Selection Reasoning:** `logistic_regression` leads on both ranking metrics (`test ROC-AUC 0.6475`, `test PR-AUC 0.4674`), captures the highest default-threshold accident recall (`0.6000`), exhibits **zero training overfitting gap** (`0.6436` train vs `0.6475` test, whereas Random Forest drops from `0.9046` train to `0.6382` test and XGBoost drops from `0.8875` to `0.5797`), deploys in `1,343` bytes, and provides transparent standardized log-odds attribution. `random_forest` remains valuable if monotonic relative tertile separation (`14.3% -> 29.7% -> 37.7%`) and higher precision are prioritized over variance stability.

---

## 5. Generated Reports & Visualizations

- **Structured Data & Tables:**
  - `reports/accident_risk/evaluation/evaluation_report.json`
  - `reports/accident_risk/evaluation/model_comparison_a27.csv`
  - `reports/accident_risk/evaluation/evaluation_summary.md`
- **Generated Plots (`reports/accident_risk/evaluation/plots/`):**
  - `roc_curves_test.png`
  - `pr_curves_test.png`
  - `calibration_reliability_test.png`
  - `probability_distributions_test.png`
  - `threshold_tradeoffs_test.png`
  - `confusion_matrices_test.png`
