# ROADGUARD Repository Cleanup Report

## 1. Storage Summary (Excluding `.git`)

- **Repository Size Before Cleanup:** 6,094,347,279 bytes (5,812.02 MiB / 6.09 GB)
- **Repository Size After Cleanup:** 5,929,793,591 bytes (5,655.09 MiB / 5.93 GB)
- **Total Space Reclaimed:** **164,553,688 bytes (156.93 MiB / 164.55 MB)**

---

## 2. Directories Removed (11)

| Directory | Size Reclaimed (Bytes) | Reason |
|---|---:|---|
| `backend/app/__pycache__` | 144 | Python bytecode cache |
| `backend/app/data/__pycache__` | 149 | Python bytecode cache |
| `backend/app/data/preprocessing/__pycache__` | 103,210 | Python bytecode cache |
| `backend/app/ml/__pycache__` | 147 | Python bytecode cache |
| `backend/app/ml/traffic/__pycache__` | 130,665 | Python bytecode cache |
| `backend/app/ml/traffic/utils/__pycache__` | 29,075 | Python bytecode cache |
| `backend/tests/__pycache__` | 146 | Python bytecode cache |
| `backend/tests/preprocessing/__pycache__` | 34,973 | Python bytecode cache |
| `backend/tests/traffic/__pycache__` | 47,125 | Python bytecode cache |
| `.pytest_cache` | 4,737 | Pytest execution cache |
| `frontend/.next` | 164,096,417 | Regenerable Next.js build cache |

---

## 3. Files Removed (3)

| File | Size Reclaimed (Bytes) | Reason |
|---|---:|---|
| `datasets/reports/a6_temporal_audits/gap_network_temporal_continuity.json` | 310 | Leftover synthetic unit-test artifact from `test_a6_temporal.py` |
| `datasets/reports/a6_temporal_audits/test_network_temporal_continuity.json` | 280 | Leftover synthetic unit-test artifact from `test_a6_temporal.py` |
| `frontend/tsconfig.tsbuildinfo` | 106,310 | Regenerable TypeScript incremental build cache |

---

## 4. Intentionally Retained Assets

- **Raw Datasets (`datasets/raw/`):** All 15 primary CSV files (`METR-LA.csv`, `PEMS-BAY.csv`, `dataset_traffic_accident_prediction1.csv`, and 12 `road-accidents-2024-*.csv` files) — 158,695,579 bytes.
- **Working A4–A8 Processed Datasets (`datasets/processed/`):** Cleaned, normalized, temporal, quarantined, and geospatial CSV outputs and distance/adjacency matrices.
- **Harmonized Dataset Outputs (`datasets/processed/harmonized/`):** `traffic_harmonized.parquet`, `traffic_harmonized.csv`, schemas, summaries, sensor inventory, and audit reports.
- **Audit Reports (`datasets/reports/`):** All production A4–A8 reports (`METR-LA_temporal_continuity.json`, `PEMS-BAY_temporal_continuity.json`, `a5_normalization_metadata/`, `raw_audits/`, etc.).
- **Source Code, Tests & Configs:** `backend/app/data/preprocessing/`, `backend/app/ml/traffic/`, `backend/tests/`, `frontend/src/`, `frontend/node_modules/`, `pyproject.toml`, `frontend/package.json`, `frontend/package-lock.json`, and project documentation.
