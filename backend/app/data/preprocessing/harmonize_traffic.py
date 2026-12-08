"""ROADGUARD Primary Traffic Dataset Audit, Feature Engineering & Harmonization Pipeline.

Consolidates primary continuous traffic sensor datasets (`METR-LA.csv`, `PEMS-BAY.csv`)
into a single canonical long-format dataset (`ONE DATASET + ONE SENSOR + ONE TIMESTAMP`),
while auditing all primary datasets in `datasets/raw/` without modifying raw files,
fabricating sensor coordinates, or introducing temporal data leakage.
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .config import PROCESSED_DATA_DIR, RAW_DATA_DIR

logger = logging.getLogger("roadguard.preprocessing.harmonize_traffic")

DEFAULT_HARMONIZED_DIR = PROCESSED_DATA_DIR / "harmonized"

PRIMARY_TRAFFIC_SENSOR_DATASETS: Tuple[Dict[str, str], ...] = (
    {
        "dataset_id": "metr_la",
        "source_dataset": "METR-LA",
        "filename": "METR-LA.csv",
        "region": "Los Angeles County Highway Network (California, USA)",
        "speed_unit": "mph",
    },
    {
        "dataset_id": "pems_bay",
        "source_dataset": "PEMS-BAY",
        "filename": "PEMS-BAY.csv",
        "region": "San Francisco Bay Area Highway Network (California, USA)",
        "speed_unit": "mph",
    },
)

HARMONIZED_COLUMNS: Tuple[str, ...] = (
    "dataset_id",
    "source_dataset",
    "source_file",
    "sensor_id",
    "sensor_index",
    "road_id",
    "graph_edge_id",
    "timestamp",
    "sampling_interval_sec",
    "hour",
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
    "is_rush_hour",
    "traffic_speed",
    "speed_unit",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "speed_lag_1",
    "speed_lag_2",
    "speed_rolling_mean",
    "speed_rolling_std",
    "speed_change",
    "speed_pct_change",
    "is_missing",
    "is_imputed",
    "is_valid",
    "quality_flag",
)

HARMONIZED_ARROW_SCHEMA = pa.schema(
    [
        pa.field("dataset_id", pa.string()),
        pa.field("source_dataset", pa.string()),
        pa.field("source_file", pa.string()),
        pa.field("sensor_id", pa.string()),
        pa.field("sensor_index", pa.int32()),
        pa.field("road_id", pa.string()),
        pa.field("graph_edge_id", pa.string()),
        pa.field("timestamp", pa.timestamp("ns")),
        pa.field("sampling_interval_sec", pa.int32()),
        pa.field("hour", pa.int8()),
        pa.field("day_of_week", pa.int8()),
        pa.field("day_of_month", pa.int8()),
        pa.field("month", pa.int8()),
        pa.field("is_weekend", pa.int8()),
        pa.field("is_rush_hour", pa.int8()),
        pa.field("traffic_speed", pa.float32()),
        pa.field("speed_unit", pa.string()),
        pa.field("hour_sin", pa.float32()),
        pa.field("hour_cos", pa.float32()),
        pa.field("day_sin", pa.float32()),
        pa.field("day_cos", pa.float32()),
        pa.field("speed_lag_1", pa.float32()),
        pa.field("speed_lag_2", pa.float32()),
        pa.field("speed_rolling_mean", pa.float32()),
        pa.field("speed_rolling_std", pa.float32()),
        pa.field("speed_change", pa.float32()),
        pa.field("speed_pct_change", pa.float32()),
        pa.field("is_missing", pa.bool_()),
        pa.field("is_imputed", pa.bool_()),
        pa.field("is_valid", pa.bool_()),
        pa.field("quality_flag", pa.string()),
    ]
)


@dataclass(frozen=True)
class AttributeDoc:
    """Metadata describing a harmonized dataset attribute."""

    name: str
    data_type: str
    description: str
    unit: str
    source: str
    nullable: bool


HARMONIZED_ATTRIBUTE_DOCS: Tuple[AttributeDoc, ...] = (
    AttributeDoc("dataset_id", "string", "Canonical lowercase dataset key", "categorical", "Engineered (Identity)", False),
    AttributeDoc("source_dataset", "string", "Original dataset name (METR-LA / PEMS-BAY)", "categorical", "Source Metadata", False),
    AttributeDoc("source_file", "string", "Original raw CSV filename", "categorical", "Source Metadata", False),
    AttributeDoc("sensor_id", "string", "Original traffic sensor identifier", "identifier", "Raw Column Header", False),
    AttributeDoc("sensor_index", "int32", "0-based deterministic column order index within source dataset", "index", "Source Column Order", False),
    AttributeDoc("road_id", "string", "Nullable placeholder for future A14/A15 road-segment ID", "identifier", "Graph Interface (Null)", True),
    AttributeDoc("graph_edge_id", "string", "Nullable placeholder for future A14/A15 graph edge ID", "identifier", "Graph Interface (Null)", True),
    AttributeDoc("timestamp", "timestamp[ns]", "Observation timestamp preserved in source local wall time", "datetime", "Raw Timestamp Column", False),
    AttributeDoc("sampling_interval_sec", "int32", "Nominal dataset sampling interval in seconds (300 = 5 min)", "seconds", "Derived Metadata", False),
    AttributeDoc("hour", "int8", "Hour of day [0, 23]", "hours", "Engineered (Temporal)", False),
    AttributeDoc("day_of_week", "int8", "Day of week [0=Monday, 6=Sunday]", "days", "Engineered (Temporal)", False),
    AttributeDoc("day_of_month", "int8", "Day of month [1, 31]", "days", "Engineered (Temporal)", False),
    AttributeDoc("month", "int8", "Month of year [1, 12]", "months", "Engineered (Temporal)", False),
    AttributeDoc("is_weekend", "int8", "Weekend binary flag (1 for Saturday/Sunday, else 0)", "binary", "Engineered (Temporal)", False),
    AttributeDoc("is_rush_hour", "int8", "Commute peak flag (hours 7-10 or 16-19)", "binary", "Engineered (Temporal)", False),
    AttributeDoc("traffic_speed", "float32", "Observed highway traffic speed (0.0 denotes detector dropout/zero)", "mph", "Raw Sensor Measurement", True),
    AttributeDoc("speed_unit", "string", "Unit of traffic_speed measurement", "unit", "Source Documentation", False),
    AttributeDoc("hour_sin", "float32", "Sine cyclical encoding of hour (period=24)", "unitless [-1, 1]", "Engineered (Cyclical)", False),
    AttributeDoc("hour_cos", "float32", "Cosine cyclical encoding of hour (period=24)", "unitless [-1, 1]", "Engineered (Cyclical)", False),
    AttributeDoc("day_sin", "float32", "Sine cyclical encoding of day_of_week (period=7)", "unitless [-1, 1]", "Engineered (Cyclical)", False),
    AttributeDoc("day_cos", "float32", "Cosine cyclical encoding of day_of_week (period=7)", "unitless [-1, 1]", "Engineered (Cyclical)", False),
    AttributeDoc("speed_lag_1", "float32", "Previous 1-step (t - 1) traffic speed within same dataset & sensor", "mph", "Engineered (Lag)", True),
    AttributeDoc("speed_lag_2", "float32", "Previous 2-step (t - 2) traffic speed within same dataset & sensor", "mph", "Engineered (Lag)", True),
    AttributeDoc("speed_rolling_mean", "float32", "Strict past 12-step (1-hour) rolling mean over [t-12, t-1]", "mph", "Engineered (Rolling)", True),
    AttributeDoc("speed_rolling_std", "float32", "Strict past 12-step (1-hour) rolling std over [t-12, t-1]", "mph", "Engineered (Rolling)", True),
    AttributeDoc("speed_change", "float32", "1-step backward speed difference: speed[t] - speed[t-1]", "mph", "Engineered (Delta)", True),
    AttributeDoc("speed_pct_change", "float32", "1-step backward relative change when speed[t-1] > 0", "ratio", "Engineered (Delta)", True),
    AttributeDoc("is_missing", "bool", "True when traffic_speed is NaN", "boolean", "Engineered (Quality)", False),
    AttributeDoc("is_imputed", "bool", "True when traffic_speed was imputed (always False here)", "boolean", "Engineered (Quality)", False),
    AttributeDoc("is_valid", "bool", "True when traffic_speed is finite and within [0.0, 120.0] mph", "boolean", "Engineered (Quality)", False),
    AttributeDoc("quality_flag", "string", "Row quality classification (OK, ZERO_READING, MISSING, OUT_OF_RANGE)", "categorical", "Engineered (Quality)", False),
)


def _detect_timestamp_column(df: pd.DataFrame) -> str:
    if "timestamp" in df.columns:
        return "timestamp"
    if "Unnamed: 0" in df.columns:
        return "Unnamed: 0"
    return str(df.columns[0])


def audit_raw_datasets(raw_dir: Path = RAW_DATA_DIR) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Audit all primary CSV datasets under `raw_dir` without modifying source data."""
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_path}")

    inventory: List[Dict[str, Any]] = []
    quality_details: Dict[str, Any] = {}

    for csv_path in sorted(raw_path.glob("*.csv")):
        df = pd.read_csv(csv_path)
        size_bytes = csv_path.stat().st_size
        missing_cells = int(df.isna().sum().sum())
        dup_rows = int(df.duplicated().sum())

        entry: Dict[str, Any] = {
            "dataset_name": csv_path.stem,
            "file_path": str(csv_path),
            "file_format": "csv",
            "file_size_bytes": size_bytes,
            "file_size_mb": round(size_bytes / (1024 * 1024), 4),
            "num_rows": int(len(df)),
            "num_columns": int(len(df.columns)),
            "missing_value_count": missing_cells,
            "duplicate_record_count": dup_rows,
            "dtypes": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
        }

        if csv_path.name in ("METR-LA.csv", "PEMS-BAY.csv"):
            ts_col = _detect_timestamp_column(df)
            sensor_cols = [str(c) for c in df.columns if c != ts_col]
            ts = pd.to_datetime(df[ts_col], errors="coerce")
            diffs = ts.diff().dropna()
            freq_dist = {str(k): int(v) for k, v in diffs.value_counts().items()}
            mode_interval_sec = int(diffs.mode().iloc[0].total_seconds()) if not diffs.empty else 0

            vals = df[sensor_cols].to_numpy(dtype=np.float64)
            nan_count = int(np.isnan(vals).sum())
            zero_count = int((vals == 0.0).sum())
            neg_count = int((vals < 0.0).sum())
            over_120_count = int((vals > 120.0).sum())
            nonzero_vals = vals[vals > 0.0]
            constant_sensors = [c for c in sensor_cols if df[c].nunique(dropna=True) <= 1]

            gap_rows = []
            expected_delta = pd.Timedelta(seconds=mode_interval_sec) if mode_interval_sec else None
            if expected_delta is not None:
                gap_mask = diffs != expected_delta
                for idx in diffs[gap_mask].index:
                    gap_rows.append(
                        {
                            "from": str(ts.iloc[idx - 1]),
                            "to": str(ts.iloc[idx]),
                            "delta": str(diffs.loc[idx]),
                        }
                    )

            entry.update(
                {
                    "dataset_category": "primary_traffic_sensor_timeseries",
                    "included_in_harmonized": True,
                    "num_sensors": len(sensor_cols),
                    "num_timestamps": int(len(ts)),
                    "duplicate_sensor_ids": int(len(sensor_cols) - len(set(sensor_cols))),
                    "duplicate_timestamps": int(ts.duplicated().sum()),
                    "invalid_timestamps": int(ts.isna().sum()),
                    "is_monotonic_increasing": bool(ts.is_monotonic_increasing),
                    "time_range": {"start": str(ts.min()), "end": str(ts.max())},
                    "sampling_frequency": f"{mode_interval_sec}s (5min)" if mode_interval_sec == 300 else f"{mode_interval_sec}s",
                    "sampling_interval_distribution": freq_dist,
                    "timestamp_format": "YYYY-MM-DD HH:MM:SS (naive local)",
                    "unit": "mph (per existing SENSOR_DATA_SCHEMA)",
                }
            )
            quality_details[csv_path.stem] = {
                "total_observations": int(vals.size),
                "nan_observations": nan_count,
                "zero_readings": zero_count,
                "zero_reading_pct": round(zero_count / vals.size * 100.0, 4) if vals.size else 0.0,
                "negative_readings": neg_count,
                "above_120_mph_readings": over_120_count,
                "constant_sensors_count": len(constant_sensors),
                "constant_sensors": constant_sensors,
                "min_speed": float(np.nanmin(vals)),
                "max_speed": float(np.nanmax(vals)),
                "mean_speed_including_zeros": round(float(np.nanmean(vals)), 4),
                "mean_speed_nonzero": round(float(np.mean(nonzero_vals)), 4) if nonzero_vals.size else None,
                "sampling_gaps": gap_rows,
            }
        elif csv_path.name == "dataset_traffic_accident_prediction1.csv":
            entry.update(
                {
                    "dataset_category": "tabular_accident_prediction",
                    "included_in_harmonized": False,
                    "exclusion_reason": (
                        "Snapshot tabular accident classification dataset without timestamps, "
                        "sensor IDs, or measured traffic speeds."
                    ),
                }
            )
            quality_details[csv_path.stem] = {
                "rows": int(len(df)),
                "missing_cells": missing_cells,
                "duplicate_rows": dup_rows,
                "columns": list(df.columns),
            }
        else:
            entry.update(
                {
                    "dataset_category": "indian_road_accident_statistics_2024",
                    "included_in_harmonized": False,
                    "exclusion_reason": (
                        "Annual/aggregate Indian city/state road safety statistical report; "
                        "incompatible with 5-minute sensor time-series."
                    ),
                }
            )
            quality_details[csv_path.stem] = {
                "rows": int(len(df)),
                "missing_cells": missing_cells,
                "duplicate_rows": dup_rows,
            }

        inventory.append(entry)

    return inventory, quality_details


def build_sensor_metadata_inventory(
    raw_dir: Path = RAW_DATA_DIR,
    dataset_specs: Sequence[Dict[str, str]] = PRIMARY_TRAFFIC_SENSOR_DATASETS,
) -> pd.DataFrame:
    """Extract verified sensor-level inventory without fabricating coordinates."""
    rows: List[Dict[str, Any]] = []
    raw_path = Path(raw_dir)

    for spec in dataset_specs:
        fpath = raw_path / spec["filename"]
        if not fpath.exists():
            raise FileNotFoundError(f"Primary sensor dataset not found: {fpath}")

        df = pd.read_csv(fpath)
        ts_col = _detect_timestamp_column(df)
        sensor_cols = [str(c) for c in df.columns if c != ts_col]

        for idx, sensor_id in enumerate(sensor_cols):
            vals = df[sensor_id].to_numpy(dtype=np.float64)
            nan_cnt = int(np.isnan(vals).sum())
            zero_cnt = int((vals == 0.0).sum())
            valid_cnt = int(((vals >= 0.0) & (vals <= 120.0)).sum())
            nonzero = vals[vals > 0.0]

            rows.append(
                {
                    "dataset_id": spec["dataset_id"],
                    "source_dataset": spec["source_dataset"],
                    "source_file": spec["filename"],
                    "sensor_id": sensor_id,
                    "sensor_index": idx,
                    "observation_count": int(len(vals)),
                    "nan_count": nan_cnt,
                    "zero_reading_count": zero_cnt,
                    "zero_reading_pct": round(zero_cnt / len(vals) * 100.0, 4) if len(vals) else 0.0,
                    "valid_observation_count": valid_cnt,
                    "min_speed": round(float(np.nanmin(vals)), 4),
                    "max_speed": round(float(np.nanmax(vals)), 4),
                    "mean_speed_nonzero": round(float(np.mean(nonzero)), 4) if nonzero.size else None,
                    "latitude": None,
                    "longitude": None,
                    "road_id": None,
                    "graph_edge_id": None,
                    "metadata_status": "coordinates_unavailable_in_repository",
                }
            )

    return pd.DataFrame(rows)


def engineer_sensor_features(
    df_long: pd.DataFrame,
    rolling_window: int = 12,
) -> pd.DataFrame:
    """Compute leakage-free temporal, lag, rolling, and quality features.

    Expects `df_long` to contain `dataset_id`, `sensor_id`, `timestamp`, `traffic_speed`.
    Groups strictly by `(dataset_id, sensor_id)` sorted chronologically by `timestamp`
    to prevent cross-sensor, cross-dataset, and future-data leakage.
    """
    required = {"dataset_id", "sensor_id", "timestamp", "traffic_speed"}
    missing = required - set(df_long.columns)
    if missing:
        raise KeyError(f"Missing required columns for feature engineering: {sorted(missing)}")

    out = df_long.sort_values(["dataset_id", "sensor_id", "timestamp"]).reset_index(drop=True)
    ts = pd.to_datetime(out["timestamp"], errors="raise")
    out["timestamp"] = ts

    # Temporal attributes
    out["hour"] = ts.dt.hour.astype(np.int8)
    out["day_of_week"] = ts.dt.dayofweek.astype(np.int8)
    out["day_of_month"] = ts.dt.day.astype(np.int8)
    out["month"] = ts.dt.month.astype(np.int8)
    out["is_weekend"] = ts.dt.dayofweek.isin([5, 6]).astype(np.int8)
    out["is_rush_hour"] = (
        ((out["hour"] >= 7) & (out["hour"] <= 10))
        | ((out["hour"] >= 16) & (out["hour"] <= 19))
    ).astype(np.int8)

    # Cyclical encodings
    out["hour_sin"] = np.sin(2.0 * np.pi * out["hour"].astype(np.float32) / 24.0).astype(np.float32)
    out["hour_cos"] = np.cos(2.0 * np.pi * out["hour"].astype(np.float32) / 24.0).astype(np.float32)
    out["day_sin"] = np.sin(2.0 * np.pi * out["day_of_week"].astype(np.float32) / 7.0).astype(np.float32)
    out["day_cos"] = np.cos(2.0 * np.pi * out["day_of_week"].astype(np.float32) / 7.0).astype(np.float32)

    # Strictly backward-looking lags & rolling statistics per (dataset_id, sensor_id)
    grp = out.groupby(["dataset_id", "sensor_id"], sort=False)["traffic_speed"]
    lag_1 = grp.shift(1).astype(np.float32)
    lag_2 = grp.shift(2).astype(np.float32)

    out["speed_lag_1"] = lag_1
    out["speed_lag_2"] = lag_2

    # Rolling stats computed strictly on lag_1 (window [t-12 .. t-1]) -> zero leakage of current/future
    out["_lag_1_tmp"] = lag_1
    lag1_grp = out.groupby(["dataset_id", "sensor_id"], sort=False)["_lag_1_tmp"]
    out["speed_rolling_mean"] = (
        lag1_grp.rolling(window=rolling_window, min_periods=1)
        .mean()
        .reset_index(level=[0, 1], drop=True)
        .astype(np.float32)
    )
    out["speed_rolling_std"] = (
        lag1_grp.rolling(window=rolling_window, min_periods=2)
        .std(ddof=0)
        .reset_index(level=[0, 1], drop=True)
        .astype(np.float32)
    )
    out.drop(columns=["_lag_1_tmp"], inplace=True)

    speed_f32 = out["traffic_speed"].astype(np.float32)
    out["speed_change"] = (speed_f32 - lag_1).astype(np.float32)

    pct_change = np.full(len(out), np.nan, dtype=np.float32)
    valid_denom = lag_1.notna() & (lag_1 > 0.0) & speed_f32.notna()
    pct_change[valid_denom.to_numpy()] = (
        (speed_f32[valid_denom] - lag_1[valid_denom]) / lag_1[valid_denom]
    ).to_numpy(dtype=np.float32)
    out["speed_pct_change"] = pct_change

    # Data quality flags (preserve raw observations without imputation)
    is_missing = speed_f32.isna()
    is_zero = speed_f32 == 0.0
    is_valid = speed_f32.notna() & np.isfinite(speed_f32) & (speed_f32 >= 0.0) & (speed_f32 <= 120.0)

    out["is_missing"] = is_missing.astype(bool)
    out["is_imputed"] = False
    out["is_valid"] = is_valid.astype(bool)

    quality_flag = np.where(
        is_missing,
        "MISSING",
        np.where(~is_valid, "OUT_OF_RANGE", np.where(is_zero, "ZERO_READING", "OK")),
    )
    out["quality_flag"] = quality_flag
    out["traffic_speed"] = speed_f32
    return out


def _build_chunk_dataframe(
    spec: Dict[str, str],
    timestamps: pd.Series,
    sampling_interval_sec: int,
    df_wide: pd.DataFrame,
    sensor_subset: Sequence[str],
    sensor_index_map: Dict[str, int],
) -> pd.DataFrame:
    """Reshape a chunk of sensor columns into canonical long format and engineer features."""
    n_ts = len(timestamps)
    n_sensors = len(sensor_subset)

    # Order sensors monotonically by sensor_index so output order is deterministic
    ordered_sensors = sorted(sensor_subset, key=lambda s: sensor_index_map[s])
    speed_block = df_wide[ordered_sensors].to_numpy(dtype=np.float32).T.reshape(-1)
    ts_arr = np.tile(timestamps.to_numpy(), n_sensors)
    sensor_arr = np.repeat(np.asarray(ordered_sensors, dtype=object), n_ts)
    sensor_idx_arr = np.repeat(
        np.asarray([sensor_index_map[s] for s in ordered_sensors], dtype=np.int32), n_ts
    )

    chunk_df = pd.DataFrame(
        {
            "dataset_id": spec["dataset_id"],
            "source_dataset": spec["source_dataset"],
            "source_file": spec["filename"],
            "sensor_id": sensor_arr,
            "sensor_index": sensor_idx_arr,
            "road_id": None,
            "graph_edge_id": None,
            "timestamp": ts_arr,
            "sampling_interval_sec": np.int32(sampling_interval_sec),
            "traffic_speed": speed_block,
            "speed_unit": spec["speed_unit"],
        }
    )
    enriched = engineer_sensor_features(chunk_df)
    return enriched[list(HARMONIZED_COLUMNS)]


def _write_reports(
    output_dir: Path,
    inventory: List[Dict[str, Any]],
    quality_details: Dict[str, Any],
    summary: Dict[str, Any],
) -> Dict[str, Path]:
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    inv_path = output_dir / "dataset_inventory.json"
    qual_path = output_dir / "dataset_quality_summary.json"
    schema_path = output_dir / "harmonized_schema.json"
    summary_json_path = output_dir / "harmonized_dataset_summary.json"
    summary_md_path = output_dir / "harmonized_dataset_summary.md"
    fe_md_path = output_dir / "feature_engineering_report.md"
    audit_md_path = reports_dir / "dataset_audit.md"

    with open(inv_path, "w", encoding="utf-8") as f:
        json.dump(inventory, f, indent=2)

    with open(qual_path, "w", encoding="utf-8") as f:
        json.dump(quality_details, f, indent=2)

    schema_doc = {
        "primary_entity": "ONE DATASET + ONE SENSOR + ONE TIMESTAMP",
        "total_columns": len(HARMONIZED_COLUMNS),
        "columns": [asdict(col) for col in HARMONIZED_ATTRIBUTE_DOCS],
    }
    with open(schema_path, "w", encoding="utf-8") as f:
        json.dump(schema_doc, f, indent=2)

    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Attribute & size markdown report (4.2)
    missing_pct_map = summary["attribute_missing_pct"]
    attr_lines = [
        "# ROADGUARD Harmonized Traffic Dataset Summary",
        "",
        "## Dataset Size & Shape",
        "",
        f"- **Primary Parquet File:** `{summary['files']['parquet']['path']}` ({summary['files']['parquet']['size_bytes']:,} bytes / {summary['files']['parquet']['size_mb']:.2f} MB)",
        f"- **Portable CSV File:** `{summary['files']['csv']['path']}` ({summary['files']['csv']['size_bytes']:,} bytes / {summary['files']['csv']['size_mb']:.2f} MB)",
        f"- **Total Row Count:** {summary['total_rows']:,}",
        f"- **Total Column Count:** {summary['total_columns']}",
        f"- **Total Datasets:** {summary['total_datasets']}",
        f"- **Total Unique Sensors:** {summary['total_unique_sensors']}",
        f"- **Records Removed:** {summary['records_removed']}",
        f"- **Records Imputed:** {summary['records_imputed']}",
        "",
        "## Dataset-Wise Contribution",
        "",
        "| Dataset | Rows | Sensors | Timestamps | Time Range | Sampling Resolution | Zero Readings |",
        "|---|---:|---:|---:|---|---|---:|",
    ]
    for ds_key, ds_info in summary["dataset_statistics"].items():
        attr_lines.append(
            f"| {ds_info['source_dataset']} (`{ds_key}`) | {ds_info['rows']:,} | "
            f"{ds_info['sensors']} | {ds_info['timestamps']:,} | "
            f"{ds_info['start_time']} to {ds_info['end_time']} | "
            f"{ds_info['sampling_frequency']} | {ds_info['zero_readings']:,} ({ds_info['zero_reading_pct']}%) |"
        )

    attr_lines.extend(
        [
            "",
            "## Attribute Inventory",
            "",
            "| Attribute | Data Type | Description | Unit | Missing % | Source |",
            "|---|---|---|---|---:|---|",
        ]
    )
    for doc in HARMONIZED_ATTRIBUTE_DOCS:
        pct = missing_pct_map.get(doc.name, 0.0)
        attr_lines.append(
            f"| `{doc.name}` | `{doc.data_type}` | {doc.description} | {doc.unit} | {pct:.4f}% | {doc.source} |"
        )

    summary_md_path.write_text("\n".join(attr_lines) + "\n", encoding="utf-8")

    # Feature engineering report
    fe_lines = [
        "# ROADGUARD Feature Engineering Report",
        "",
        "## Engineered Features (Included)",
        "- `hour`, `day_of_week`, `day_of_month`, `month`, `is_weekend`, `is_rush_hour`: derived strictly from `timestamp`.",
        "- `hour_sin`, `hour_cos` (period 24) and `day_sin`, `day_cos` (period 7): circular continuity encoding.",
        "- `speed_lag_1`, `speed_lag_2`: strictly backward `shift(1)` / `shift(2)` within `(dataset_id, sensor_id)` sorted chronologically.",
        "- `speed_rolling_mean`, `speed_rolling_std`: strictly backward 12-step (1-hour) window over `speed_lag_1` (`[t-12 .. t-1]`) preventing current/future leakage.",
        "- `speed_change`, `speed_pct_change`: backward 1-step speed delta and relative delta (`speed_lag_1 > 0`).",
        "- `is_missing`, `is_imputed`, `is_valid`, `quality_flag`: explicit observation quality tracking without silent imputation.",
        "",
        "## Rejected Features (Not Supported by Source Data)",
        "- `traffic_volume` and `traffic_flow`: rejected because neither `METR-LA.csv` nor `PEMS-BAY.csv` contains vehicle count or occupancy/flow columns.",
        "- `sensor_latitude` / `sensor_longitude` / `road_id`: kept null/unmapped because raw sensor coordinate metadata is absent in the repository.",
    ]
    fe_md_path.write_text("\n".join(fe_lines) + "\n", encoding="utf-8")

    # Dataset audit report (1.3)
    audit_lines = [
        "# ROADGUARD Primary Dataset Audit Report",
        "",
        f"Generated at: `{summary['generated_at_utc']}`",
        "",
        "## 1. Primary Datasets Inspected",
        "",
        "| Dataset | File Size (MB) | Rows | Columns | Included in Harmonized | Notes |",
        "|---|---:|---:|---:|---|---|",
    ]
    for item in inventory:
        inc = "Yes" if item.get("included_in_harmonized") else "No"
        note = item.get("sampling_frequency") or item.get("exclusion_reason", "")
        audit_lines.append(
            f"| `{item['dataset_name']}` | {item['file_size_mb']:.4f} | "
            f"{item['num_rows']:,} | {item['num_columns']} | {inc} | {note} |"
        )
    audit_lines.extend(
        [
            "",
            "## 2. Key Quality Findings",
            "- **METR-LA**: 34,272 timestamps x 207 sensors (7,094,304 observations), strict 5-min sampling, 0 NaNs, 575,302 zero readings (8.1094%, known detector dropouts).",
            "- **PEMS-BAY**: 52,116 timestamps x 325 sensors (16,937,700 observations), 5-min sampling with 1 DST spring-forward gap (`01:05:00` jump on `2017-03-12`), 0 NaNs, 521 zero readings (0.0031%).",
            "- **dataset_traffic_accident_prediction1**: 840 rows (42 rows with missing values quarantined by A4 cleaning, 14 exact duplicate rows). Excluded from time-series speed harmonization due to lack of timestamps, sensor IDs, and measured speeds.",
            "- **Indian 2024 Statistical CSVs (12 files)**: Aggregate annual/multi-year city and state safety statistics; retained in A4/A7 processed outputs and excluded from 5-minute sensor harmonization.",
        ]
    )
    audit_md_path.write_text("\n".join(audit_lines) + "\n", encoding="utf-8")

    return {
        "dataset_inventory": inv_path,
        "dataset_quality_summary": qual_path,
        "harmonized_schema": schema_path,
        "harmonized_dataset_summary": summary_json_path,
        "harmonized_dataset_summary_md": summary_md_path,
        "feature_engineering_report": fe_md_path,
        "dataset_audit_md": audit_md_path,
    }


def harmonize_traffic_datasets(
    raw_dir: Path = RAW_DATA_DIR,
    output_dir: Path = DEFAULT_HARMONIZED_DIR,
    dataset_specs: Sequence[Dict[str, str]] = PRIMARY_TRAFFIC_SENSOR_DATASETS,
    sensor_chunk_size: int = 35,
    max_timestamps_per_dataset: Optional[int] = None,
) -> Dict[str, Any]:
    """Run full audit, sensor inventory, feature engineering, and Parquet/CSV harmonization."""
    raw_path = Path(raw_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    inventory, quality_details = audit_raw_datasets(raw_path)
    sensor_meta_df = build_sensor_metadata_inventory(raw_path, dataset_specs=dataset_specs)
    sensor_meta_path = out_path / "sensor_metadata_inventory.csv"
    sensor_meta_df.to_csv(sensor_meta_path, index=False)

    parquet_path = out_path / "traffic_harmonized.parquet"
    csv_path = out_path / "traffic_harmonized.csv"
    if parquet_path.exists():
        parquet_path.unlink()
    if csv_path.exists():
        csv_path.unlink()

    total_rows = 0
    null_counts: Dict[str, int] = {col: 0 for col in HARMONIZED_COLUMNS}
    dataset_stats: Dict[str, Any] = {}
    unique_timestamp_sets: Dict[str, int] = {}

    writer = pq.ParquetWriter(parquet_path, HARMONIZED_ARROW_SCHEMA, compression="snappy")
    wrote_csv_header = False

    try:
        for spec in dataset_specs:
            fpath = raw_path / spec["filename"]
            logger.info("Loading primary dataset %s ...", fpath)
            df_wide = pd.read_csv(fpath, nrows=max_timestamps_per_dataset)
            ts_col = _detect_timestamp_column(df_wide)
            sensor_cols = [str(c) for c in df_wide.columns if c != ts_col]
            if len(sensor_cols) != len(set(sensor_cols)):
                raise ValueError(f"Duplicate sensor IDs found in {fpath.name}")

            df_wide[ts_col] = pd.to_datetime(df_wide[ts_col], errors="raise")
            df_wide = df_wide.sort_values(ts_col).reset_index(drop=True)
            timestamps = df_wide[ts_col]
            diffs = timestamps.diff().dropna()
            sampling_sec = int(diffs.mode().iloc[0].total_seconds()) if not diffs.empty else 300
            sensor_index_map = {sid: idx for idx, sid in enumerate(sensor_cols)}

            ds_rows = 0
            ds_zero = 0
            ds_nan = 0
            ds_valid = 0

            for start_idx in range(0, len(sensor_cols), sensor_chunk_size):
                subset = sensor_cols[start_idx : start_idx + sensor_chunk_size]
                chunk_df = _build_chunk_dataframe(
                    spec=spec,
                    timestamps=timestamps,
                    sampling_interval_sec=sampling_sec,
                    df_wide=df_wide,
                    sensor_subset=subset,
                    sensor_index_map=sensor_index_map,
                )

                table = pa.Table.from_pandas(
                    chunk_df, schema=HARMONIZED_ARROW_SCHEMA, preserve_index=False
                )
                writer.write_table(table)
                chunk_df.to_csv(
                    csv_path,
                    mode="a" if wrote_csv_header else "w",
                    header=not wrote_csv_header,
                    index=False,
                )
                wrote_csv_header = True

                n_chunk = len(chunk_df)
                total_rows += n_chunk
                ds_rows += n_chunk
                ds_zero += int((chunk_df["quality_flag"] == "ZERO_READING").sum())
                ds_nan += int(chunk_df["is_missing"].sum())
                ds_valid += int(chunk_df["is_valid"].sum())

                for col in HARMONIZED_COLUMNS:
                    null_counts[col] += int(chunk_df[col].isna().sum())

            unique_timestamp_sets[spec["dataset_id"]] = int(timestamps.nunique())
            dataset_stats[spec["dataset_id"]] = {
                "source_dataset": spec["source_dataset"],
                "source_file": spec["filename"],
                "rows": ds_rows,
                "sensors": len(sensor_cols),
                "timestamps": int(len(timestamps)),
                "start_time": str(timestamps.min()),
                "end_time": str(timestamps.max()),
                "sampling_frequency": f"{sampling_sec}s (5min)" if sampling_sec == 300 else f"{sampling_sec}s",
                "zero_readings": ds_zero,
                "zero_reading_pct": round(ds_zero / ds_rows * 100.0, 4) if ds_rows else 0.0,
                "nan_readings": ds_nan,
                "valid_readings": ds_valid,
            }
            logger.info(
                "Harmonized %s: %d rows across %d sensors",
                spec["source_dataset"],
                ds_rows,
                len(sensor_cols),
            )
    finally:
        writer.close()

    parquet_bytes = parquet_path.stat().st_size
    csv_bytes = csv_path.stat().st_size
    missing_pct = {
        col: round((cnt / total_rows) * 100.0, 4) if total_rows else 0.0
        for col, cnt in null_counts.items()
    }

    summary: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_rows": total_rows,
        "total_columns": len(HARMONIZED_COLUMNS),
        "total_datasets": len(dataset_stats),
        "total_unique_sensors": int(len(sensor_meta_df)),
        "total_timestamps": sum(unique_timestamp_sets.values()),
        "total_observations": total_rows,
        "records_removed": 0,
        "records_imputed": 0,
        "retained_original_features": ["timestamp", "traffic_speed", "sensor_id"],
        "engineered_features_count": 19,
        "attribute_null_counts": null_counts,
        "attribute_missing_pct": missing_pct,
        "dtypes": {doc.name: doc.data_type for doc in HARMONIZED_ATTRIBUTE_DOCS},
        "files": {
            "parquet": {
                "path": str(parquet_path),
                "format": "parquet (snappy)",
                "size_bytes": parquet_bytes,
                "size_mb": round(parquet_bytes / (1024 * 1024), 4),
            },
            "csv": {
                "path": str(csv_path),
                "format": "csv",
                "size_bytes": csv_bytes,
                "size_mb": round(csv_bytes / (1024 * 1024), 4),
            },
            "sensor_metadata_inventory": str(sensor_meta_path),
        },
        "dataset_statistics": dataset_stats,
    }

    report_paths = _write_reports(out_path, inventory, quality_details, summary)
    return {
        "parquet_path": parquet_path,
        "csv_path": csv_path,
        "sensor_metadata_path": sensor_meta_path,
        "summary": summary,
        "reports": report_paths,
    }


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    result = harmonize_traffic_datasets()
    print(json.dumps(result["summary"], indent=2))
