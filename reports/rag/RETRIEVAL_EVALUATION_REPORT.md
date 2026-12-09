# ROADGUARD — Group B Retrieval Evaluation Report (B16)

**Generated At (UTC):** `2026-12-08T14:23:13.634029+00:00`  
**Embedding Model:** `BAAI/bge-small-en-v1.5` (`fastembed-0.9.1/bge-small-en-v1.5`)  
**Qdrant Collection:** `roadguard_knowledge` (`1849` chunks)  
**Benchmark Size:** `15` grounded queries across `5` knowledge categories

## 1. Semantic-Only vs. Hybrid (Dense Cosine + BM25 RRF) Comparison
| Mode | Recall@1 | Recall@3 | Recall@5 | Precision@3 | Precision@5 | MRR@5 | Cat Coverage (%) | Docs Surfaced | Mean Latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `semantic` (Qdrant Cosine) | 0.8667 | 0.8667 | 1.0000 | 0.6889 | 0.6533 | 0.9000 | 100.0% | 17 | 37.95 |
| `hybrid_rrf` (Dense + BM25) | 0.9333 | 1.0000 | 1.0000 | 0.8000 | 0.7467 | 0.9667 | 100.0% | 18 | 29.43 |

## 2. Metadata Filtering Isolation Checks (B15)
- **All Filtered Queries 100% Pure:** `True`

| Filter | Expected Category | Semantic Hits | Semantic Pure | Hybrid Hits | Hybrid Pure |
|---|---|---:|---|---:|---|
| `laws_only` | `['laws_and_regulations']` | 5 | `True` | 5 | `True` |
| `research_only` | `['research_papers']` | 5 | `True` | 5 | `True` |
| `tech_only` | `['technical_documentation']` | 5 | `True` | 5 | `True` |
| `who_only` | `['road_safety_guidelines']` | 5 | `True` | 5 | `True` |
| `gov_only` | `['government_reports']` | 5 | `True` | 5 | `True` |

## 3. Per-Query Breakdown (Hybrid RRF)
| Query ID | Category | Hit@1 | Hit@3 | Hit@5 | P@3 | P@5 | MRR |
|---|---|---:|---:|---:|---:|---:|---:|
| `law_01_speed_limits` | `laws_and_regulations` | True | True | True | 0.6667 | 0.6000 | 1.0000 |
| `law_02_drunk_driving_185` | `laws_and_regulations` | True | True | True | 0.6667 | 0.6000 | 1.0000 |
| `law_03_good_samaritan_2019` | `laws_and_regulations` | True | True | True | 0.3333 | 0.2000 | 1.0000 |
| `law_04_helmet_seatbelt_penalty` | `laws_and_regulations` | False | True | True | 0.6667 | 0.6000 | 0.5000 |
| `gov_01_rsa_stages` | `government_reports` | True | True | True | 1.0000 | 1.0000 | 1.0000 |
| `gov_02_blackspot_audit` | `government_reports` | True | True | True | 1.0000 | 1.0000 | 1.0000 |
| `who_01_india_profile` | `road_safety_guidelines` | True | True | True | 1.0000 | 1.0000 | 1.0000 |
| `who_02_save_lives_speed` | `road_safety_guidelines` | True | True | True | 1.0000 | 1.0000 | 1.0000 |
| `who_03_post_crash_care` | `road_safety_guidelines` | True | True | True | 1.0000 | 1.0000 | 1.0000 |
| `res_01_dcrnn_metr_la` | `research_papers` | True | True | True | 1.0000 | 1.0000 | 1.0000 |
| `res_02_graph_wavenet_adaptive` | `research_papers` | True | True | True | 1.0000 | 1.0000 | 1.0000 |
| `tech_01_xgboost_forecast` | `technical_documentation` | True | True | True | 0.6667 | 0.6000 | 1.0000 |
| `tech_02_graph_blocked` | `technical_documentation` | True | True | True | 1.0000 | 0.6000 | 1.0000 |
| `tech_03_risk_uncalibrated` | `technical_documentation` | True | True | True | 0.3333 | 0.2000 | 1.0000 |
| `tech_04_anomaly_isoforest` | `technical_documentation` | True | True | True | 0.6667 | 0.8000 | 1.0000 |
