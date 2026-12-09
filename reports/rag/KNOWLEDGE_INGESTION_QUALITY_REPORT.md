# ROADGUARD — Group B Knowledge Ingestion & Quality Report (B1–B7)

**Generated At (UTC):** `2026-12-08T14:15:17.250597+00:00`

## 1. Summary Metrics
- **Files Scanned:** `37`
- **Successfully Processed & Extracted:** `37`
- **Failed:** `0` | **Duplicates Skipped:** `0` | **Unsupported Skipped:** `0`
- **Total Pages / Units:** `473` (`448` with extractable text)
- **Tables Extracted:** `95` | **Total Cleaned Characters:** `1,300,860`
- **OCR Environment:** `paddleocr=False`, `pytesseract=False`

## 2. Authoritative Knowledge Sources (B1 & B3)
| ID | Title | Publisher | Category | Date | Acquisition Status | Reliability |
|---|---|---|---|---|---|---|
| `mv_act_1988` | The Motor Vehicles Act, 1988 (Act No. 59 of 1988) | Ministry of Law and Justice / India Code Digital Repository (Government of India) | `laws_and_regulations` | 1988-10-14 | `COLLECTED` | HIGH |
| `mv_amendment_act_2019` | The Motor Vehicles (Amendment) Act, 2019 (Act No. 32 of 2019) | Ministry of Law and Justice / PRS Legislative Research Parliamentary Archive | `laws_and_regulations` | 2019-08-09 | `COLLECTED` | HIGH |
| `cmvr_1989_portal` | Central Motor Vehicles Rules, 1989 (CMVR) & Amendments | Ministry of Road Transport and Highways (MoRTH) / Parivahan Sewa | `laws_and_regulations` | 1989-06-02 | `PORTAL_INTERACTIVE` | HIGH |
| `morth_driving_regulations_2017` | Motor Vehicles (Driving) Regulations, 2017 | Ministry of Road Transport and Highways (MoRTH), Government of India | `laws_and_regulations` | 2017-06-23 | `BLOCKED_BOT_GATE` | HIGH |
| `nhai_road_safety_audit_manual` | Manual on Road Safety Audit for National Highways | National Highways Authority of India (NHAI) / Indian Roads Congress (IRC) | `government_reports` | 2019-02 | `COLLECTED` | HIGH |
| `morth_road_accidents_india_2022` | Road Accidents in India — 2022 Annual Report | Transport Research Wing, Ministry of Road Transport and Highways (MoRTH) | `government_reports` | 2023-10-30 | `BLOCKED_BOT_GATE` | HIGH |
| `irc_standards_catalogue` | Indian Roads Congress (IRC) Geometric & Traffic Control Standards (e.g., IRC:67, IRC:SP:88) | Indian Roads Congress (IRC) | `road_safety_guidelines` | - | `PAYWALLED_EXCLUDED` | HIGH |
| `who_global_status_road_safety_2023` | Global Status Report on Road Safety 2023 | World Health Organization (WHO) | `road_safety_guidelines` | 2023-12-13 | `COLLECTED` | HIGH |
| `who_save_lives_package` | Save LIVES: A Road Safety Technical Package | World Health Organization (WHO) | `road_safety_guidelines` | 2017-05-01 | `COLLECTED` | HIGH |
| `paper_dcrnn_2018` | Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting (Li et al., ICLR 2018) | arXiv / ICLR 2018 Open-Access Preprint | `research_papers` | 2018-02-22 | `COLLECTED` | HIGH |
| `paper_graph_wavenet_2019` | Graph WaveNet for Deep Spatial-Temporal Graph Modeling (Wu et al., IJCAI 2019) | arXiv / IJCAI 2019 Open-Access Preprint | `research_papers` | 2019-05-31 | `COLLECTED` | HIGH |
| `roadguard_internal_docs_ml` | ROADGUARD Internal ML Architecture, Model Cards, Explainability, and Evaluation Documentation | ROADGUARD Engineering Team (Repository Native) | `technical_documentation` | 2026-12-08 | `REPOSITORY_NATIVE` | HIGH |

## 3. Extracted Document Inventory & Quality Checks (B4–B7)
| Doc ID | Category | Format | Status | Pages (Valid/Total) | Cleaned Chars | Tables | OCR Status |
|---|---|---|---|---:|---:|---:|---|
| `laws_and_regulations_motor_vehicles_act_1988_1515b622` | `laws_and_regulations` | `pdf` | `PROCESSED` | 105/111 | 366,964 | 24 | `OCR_SKIPPED (7 low-text/image pages)` |
| `laws_and_regulations_motor_vehicles_amendment_act_2019_488b7fc7` | `laws_and_regulations` | `pdf` | `PROCESSED` | 45/45 | 136,209 | 0 | `NOT_NEEDED_TEXT_EXTRACTABLE` |
| `government_reports_nhai_road_safety_audit_manual_734dea13` | `government_reports` | `pdf` | `PROCESSED` | 103/108 | 183,636 | 0 | `OCR_SKIPPED (6 low-text/image pages)` |
| `road_safety_guidelines_who_global_status_report_road_safety_2023_8d65d10d` | `road_safety_guidelines` | `pdf` | `PROCESSED` | 85/96 | 199,355 | 17 | `OCR_SKIPPED (11 low-text/image pages)` |
| `road_safety_guidelines_who_save_lives_road_safety_package_861fc1e0` | `road_safety_guidelines` | `pdf` | `PROCESSED` | 57/60 | 122,140 | 6 | `OCR_SKIPPED (3 low-text/image pages)` |
| `research_papers_dcrnn_traffic_forecasting_li_2018_032c978e` | `research_papers` | `pdf` | `PROCESSED` | 16/16 | 45,974 | 8 | `NOT_NEEDED_TEXT_EXTRACTABLE` |
| `research_papers_graph_wavenet_wu_2019_ad36e2b1` | `research_papers` | `pdf` | `PROCESSED` | 7/7 | 33,646 | 2 | `NOT_NEEDED_TEXT_EXTRACTABLE` |
| `technical_documentation_ACCIDENT_RISK_TARGET_bcee43d7` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 10,480 | 2 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_BASELINE_MODELS_16067c11` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 7,044 | 2 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_INFERENCE_MODULE_7e49d984` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 7,086 | 3 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_RISK_EVALUATION_0165c73e` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 8,863 | 5 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_ANOMALY_DEFINITION_ccd14eb2` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 10,748 | 1 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_ANOMALY_EVALUATION_70789087` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 7,517 | 3 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_ANOMALY_MODELS_0e2c7f4f` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 8,189 | 2 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_ANOMALY_OUTPUT_SCHEMA_b7f0e51f` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 7,684 | 2 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_EXPLANATION_OUTPUT_SCHEMA_10f0e22b` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 13,715 | 3 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_EXPLANATION_VALIDATION_fd517969` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 8,618 | 2 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_GRAPH_EXPLAINABILITY_c8787b95` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 7,729 | 1 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_MODEL_EXPLAINABILITY_3fbb9180` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 12,867 | 3 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_GROUP_A_COMPLETION_AUDIT_70b6b224` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 8,928 | 1 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_GROUP_A_EVALUATION_FRAMEWORK_61023cf5` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 7,458 | 1 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_GROUP_A_FINAL_ML_READINESS_AUDIT_47a013b7` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 11,856 | 2 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_LOCAL_ML_EXECUTION_3343b435` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 10,445 | 1 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_ML_DASHBOARD_b057330b` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 8,459 | 0 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_accident_risk_logistic_regression_ba36af36` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 4,598 | 0 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_accident_risk_random_forest_f68596c3` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 2,709 | 0 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_accident_risk_xgboost_731b6919` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 2,408 | 0 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_anomaly_autoencoder_e6b492bc` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 2,462 | 0 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_anomaly_conditional_z_baseline_3e811e73` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 3,022 | 0 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_anomaly_isolation_forest_6b0e1bdd` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 4,155 | 0 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_anomaly_local_outlier_factor_519f46e6` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 2,380 | 0 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_MODEL_CATALOGUE_dd2cf693` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 6,608 | 1 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_traffic_baselines_a18_10212772` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 4,164 | 0 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_traffic_lstm_efcc868f` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 3,723 | 0 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_traffic_xgboost_c0686ade` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 4,839 | 0 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_ARTIFACT_MANAGEMENT_a3b99889` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 6,871 | 2 | `NOT_APPLICABLE_TEXT_FILE` |
| `technical_documentation_EXPERIMENT_TRACKING_636807ad` | `technical_documentation` | `md` | `PROCESSED` | 1/1 | 7,311 | 1 | `NOT_APPLICABLE_TEXT_FILE` |

## 4. Quality Findings & Warnings
| Severity | Check Type | File | Message |
|---|---|---|---|
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/laws_and_regulations/motor_vehicles_act_1988.pdf` | Page 101 has <40 chars & 2 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/laws_and_regulations/motor_vehicles_act_1988.pdf` | Page 103 has <40 chars & 1 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/laws_and_regulations/motor_vehicles_act_1988.pdf` | Page 105 has <40 chars & 1 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/laws_and_regulations/motor_vehicles_act_1988.pdf` | Page 106 has <40 chars & 1 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/laws_and_regulations/motor_vehicles_act_1988.pdf` | Page 107 has <40 chars & 1 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/laws_and_regulations/motor_vehicles_act_1988.pdf` | Page 108 has <40 chars & 1 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/laws_and_regulations/motor_vehicles_act_1988.pdf` | Page 109 has <40 chars & 1 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/government_reports/nhai_road_safety_audit_manual.pdf` | Page 2 has <40 chars & 2 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/government_reports/nhai_road_safety_audit_manual.pdf` | Page 4 has <40 chars & 2 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/government_reports/nhai_road_safety_audit_manual.pdf` | Page 104 has <40 chars & 1 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/government_reports/nhai_road_safety_audit_manual.pdf` | Page 105 has <40 chars & 2 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/government_reports/nhai_road_safety_audit_manual.pdf` | Page 106 has <40 chars & 2 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/government_reports/nhai_road_safety_audit_manual.pdf` | Page 107 has <40 chars & 2 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/road_safety_guidelines/who_global_status_report_road_safety_2023.pdf` | Page 2 has <40 chars & 0 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/road_safety_guidelines/who_global_status_report_road_safety_2023.pdf` | Page 12 has <40 chars & 0 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/road_safety_guidelines/who_global_status_report_road_safety_2023.pdf` | Page 14 has <40 chars & 0 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/road_safety_guidelines/who_global_status_report_road_safety_2023.pdf` | Page 24 has <40 chars & 0 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/road_safety_guidelines/who_global_status_report_road_safety_2023.pdf` | Page 32 has <40 chars & 0 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/road_safety_guidelines/who_global_status_report_road_safety_2023.pdf` | Page 54 has <40 chars & 0 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/road_safety_guidelines/who_global_status_report_road_safety_2023.pdf` | Page 60 has <40 chars & 0 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/road_safety_guidelines/who_global_status_report_road_safety_2023.pdf` | Page 68 has <40 chars & 0 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/road_safety_guidelines/who_global_status_report_road_safety_2023.pdf` | Page 70 has <40 chars & 0 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/road_safety_guidelines/who_global_status_report_road_safety_2023.pdf` | Page 94 has <40 chars & 0 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/road_safety_guidelines/who_global_status_report_road_safety_2023.pdf` | Page 95 has <40 chars & 0 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/road_safety_guidelines/who_save_lives_road_safety_package.pdf` | Page 2 has <40 chars & 0 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/road_safety_guidelines/who_save_lives_road_safety_package.pdf` | Page 7 has <40 chars & 1 image(s) (image cover/diagram or scan): OCR not applied. |
| `WARNING` | `ocr_required_or_failed` | `data/knowledge/raw/road_safety_guidelines/who_save_lives_road_safety_package.pdf` | Page 59 has <40 chars & 0 image(s) (image cover/diagram or scan): OCR not applied. |
