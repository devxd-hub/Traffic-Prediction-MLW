"""ROADGUARD Preprocessing Pipeline Orchestrator (A.2).

Orchestrates end-to-end processing across ROADGUARD datasets:
1. dataset_traffic_accident_prediction1.csv (tabular accident prediction)
2. METR-LA.csv and PEMS-BAY.csv (sensor speed network time-series)
3. Indian road safety statistical datasets (cities, states, violations)

Enforces:
- Raw data preservation (reads only, never writes to raw).
- Deterministic lineage tracking.
- Missing values and anomaly quarantining.
- Artifact generation in `datasets/processed/` and `datasets/reports/`.
"""

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd

from .cleaning import (
    clean_numeric_strings,
    clean_sensor_traffic_data,
    clean_tabular_accident_data,
    separate_summary_rows,
    strip_string_columns,
)
from .config import (
    ACCIDENT_PREDICTION_SCHEMA,
    INDIAN_CITIES_COORDINATES,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    REPORTS_DIR,
    SENSOR_DATA_SCHEMA,
)
from .geospatial import enrich_with_city_coordinates
from .lineage import assign_lineage_ids
from .normalization import RoadguardTransformer
from .reporting import save_reports
from .temporal import extract_temporal_features, verify_temporal_continuity
from .validation import validate_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class PipelineExecutionSummary:
    """Summary of the execution of the preprocessing pipeline."""
    processed_files: List[str]
    quarantined_files: List[str]
    report_files: List[str]
    status: str


class RoadguardDataPipeline:
    """Main preprocessing coordinator for ROADGUARD ML data."""

    def __init__(
        self,
        raw_data_dir: Path = RAW_DATA_DIR,
        processed_data_dir: Path = PROCESSED_DATA_DIR,
        reports_dir: Path = REPORTS_DIR,
    ):
        self.raw_data_dir = Path(raw_data_dir)
        self.processed_data_dir = Path(processed_data_dir)
        self.reports_dir = Path(reports_dir)

        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def process_tabular_accident_data(self) -> Dict[str, Path]:
        """Process dataset_traffic_accident_prediction1.csv."""
        raw_file = self.raw_data_dir / "dataset_traffic_accident_prediction1.csv"
        if not raw_file.exists():
            raise FileNotFoundError(f"Raw dataset not found: {raw_file}")

        logger.info(f"Reading raw accident data: {raw_file}")
        df_raw = pd.read_csv(raw_file)

        # 1. Validation before cleaning
        raw_report = validate_dataset(df_raw, ACCIDENT_PREDICTION_SCHEMA)
        save_reports(raw_report, self.reports_dir / "raw_audits")

        # 2. Assign deterministic lineage IDs
        df_with_ids = assign_lineage_ids(df_raw, "ACCIDENT_PRED_V1")

        # 3. Clean and isolate anomalies
        cleaning_res = clean_tabular_accident_data(
            df_with_ids,
            allowed_categories=ACCIDENT_PREDICTION_SCHEMA.allowed_categories,
        )

        # 4. Normalize numerical features and encode categoricals
        transformer = RoadguardTransformer(scaler_type="standard")
        numeric_cols = [
            "Traffic_Density",
            "Speed_Limit",
            "Number_of_Vehicles",
            "Driver_Age",
            "Driver_Experience",
        ]
        df_scaled, scaler_meta = transformer.fit_transform_numeric(
            cleaning_res.cleaned_df, numeric_cols
        )

        cat_cols = [
            "Weather",
            "Road_Type",
            "Time_of_Day",
            "Accident_Severity",
            "Road_Condition",
            "Vehicle_Type",
            "Road_Light_Condition",
        ]
        df_encoded, cat_meta = transformer.encode_categoricals(
            df_scaled, cat_cols, encoding="onehot"
        )

        # 5. Save processed data, quarantined records, metadata, lineage
        clean_csv_path = self.processed_data_dir / "dataset_traffic_accident_prediction1_cleaned.csv"
        quarantine_path = self.processed_data_dir / "dataset_traffic_accident_prediction1_quarantined.csv"
        lineage_path = self.reports_dir / "dataset_traffic_accident_prediction1_lineage.json"

        df_encoded.to_csv(clean_csv_path, index=False)

        # Also save compressed/parquet if pyarrow/fastparquet available
        clean_parquet_path = self.processed_data_dir / "dataset_traffic_accident_prediction1_cleaned.parquet"
        try:
            df_encoded.to_parquet(clean_parquet_path, index=False)
        except (ImportError, Exception):
            clean_parquet_path = None

        if not cleaning_res.quarantined_df.empty:
            cleaning_res.quarantined_df.to_csv(quarantine_path, index=False)

        with open(lineage_path, "w", encoding="utf-8") as f:
            json.dump(cleaning_res.tracker.to_dict(), f, indent=2)

        logger.info(f"Tabular accident data processed: {len(df_encoded)} clean rows, {len(cleaning_res.quarantined_df)} quarantined rows.")
        return {
            "cleaned_csv": clean_csv_path,
            "cleaned_parquet": clean_parquet_path,
            "quarantined": quarantine_path,
            "lineage": lineage_path,
        }

    def process_sensor_traffic_data(self, dataset_name: str, max_rows: Optional[int] = None) -> Dict[str, Path]:
        """Process sensor traffic network dataset (METR-LA or PEMS-BAY).

        - Loads time-series matrix.
        - Verifies 5-minute sampling frequency.
        - Generates temporal features (hour, dow, cyclical sin/cos).
        - Saves processed parquet file.
        """
        raw_file = self.raw_data_dir / f"{dataset_name}.csv"
        if not raw_file.exists():
            raise FileNotFoundError(f"Sensor dataset not found: {raw_file}")

        logger.info(f"Processing sensor dataset: {raw_file} (max_rows={max_rows})")
        df_raw = pd.read_csv(raw_file, nrows=max_rows)

        # 1. Clean column names and assign timestamp
        cleaning_res = clean_sensor_traffic_data(df_raw, source_name=dataset_name)
        df_clean = cleaning_res.cleaned_df

        # 2. Check temporal continuity
        continuity = verify_temporal_continuity(df_clean, timestamp_column="timestamp", expected_freq="5min")
        logger.info(
            f"Temporal verification for {dataset_name}: Monotonic={continuity.is_monotonic}, Regular={continuity.is_regular}, Missing intervals={continuity.missing_intervals}"
        )

        # 3. Temporal feature enrichment
        df_enriched = extract_temporal_features(df_clean, timestamp_column="timestamp", cyclical_encoding=True)

        # 4. Save to processed CSV (and parquet if engine is available)
        processed_file = self.processed_data_dir / f"{dataset_name}_processed.csv"
        df_enriched.to_csv(processed_file, index=False)

        try:
            parquet_file = self.processed_data_dir / f"{dataset_name}_processed.parquet"
            df_enriched.to_parquet(parquet_file, index=False)
        except (ImportError, Exception):
            pass

        # Save temporal audit
        audit_path = self.reports_dir / f"{dataset_name}_temporal_audit.json"
        with open(audit_path, "w", encoding="utf-8") as f:
            json.dump({
                "dataset_name": dataset_name,
                "is_monotonic": continuity.is_monotonic,
                "is_regular": continuity.is_regular,
                "missing_intervals": continuity.missing_intervals,
                "duplicate_timestamps": continuity.duplicate_timestamps,
                "start_time": str(continuity.start_time),
                "end_time": str(continuity.end_time),
            }, f, indent=2)

        return {
            "processed_file": processed_file,
            "temporal_audit": audit_path,
        }

    def process_indian_road_accident_statistics(self) -> List[Path]:
        """Process Indian road accident statistical CSV files.

        - Separates observation rows from summary/total/percentage rows.
        - Cleans comma-formatted numbers and percentages.
        - Enriches city datasets with WGS84 coordinates.
        - Saves cleaned observations and summaries into datasets/processed/.
        """
        processed_files = []
        stat_files = list(self.raw_data_dir.glob("road-accidents-*.csv"))

        for file in stat_files:
            logger.info(f"Processing statistical dataset: {file.name}")
            df_raw = pd.read_csv(file)
            first_col = df_raw.columns[0]

            # 1. Strip string whitespace
            df_clean = strip_string_columns(df_raw)

            # 2. Separate observation rows and summary/share rows
            obs_df, summary_df = separate_summary_rows(df_clean, identity_column=first_col)

            # 3. Clean numeric strings
            obs_df = clean_numeric_strings(obs_df)

            # 4. Geospatial enrichment for City datasets
            if "City" in obs_df.columns:
                obs_df, unmatched = enrich_with_city_coordinates(obs_df, city_column="City")
                if unmatched:
                    logger.warning(f"Unmatched cities in {file.name}: {unmatched}")

            # 5. Assign lineage
            stem = file.stem
            obs_df = assign_lineage_ids(obs_df, stem.upper().replace("-", "_"))

            # 6. Save clean observations
            out_obs = self.processed_data_dir / f"{stem}_cleaned.csv"
            obs_df.to_csv(out_obs, index=False)
            processed_files.append(out_obs)

            if not summary_df.empty:
                out_sum = self.processed_data_dir / f"{stem}_summaries.csv"
                summary_df.to_csv(out_sum, index=False)
                processed_files.append(out_sum)

        return processed_files

    def run_all(self, test_mode: bool = False) -> PipelineExecutionSummary:
        """Run complete end-to-end preprocessing pipeline."""
        processed = []
        quarantined = []
        reports = []

        # 1. Tabular accident data
        res_tabular = self.process_tabular_accident_data()
        processed.append(str(res_tabular["cleaned_csv"]))
        if res_tabular.get("cleaned_parquet"):
            processed.append(str(res_tabular["cleaned_parquet"]))
        quarantined.append(str(res_tabular["quarantined"]))
        reports.append(str(res_tabular["lineage"]))

        # 2. Sensor datasets
        # In test_mode, limit rows for fast execution; otherwise process full
        max_rows = 1000 if test_mode else None
        for sensor_ds in ["METR-LA", "PEMS-BAY"]:
            res_sensor = self.process_sensor_traffic_data(sensor_ds, max_rows=max_rows)
            processed.append(str(res_sensor["processed_file"]))
            reports.append(str(res_sensor["temporal_audit"]))

        # 3. Indian statistical datasets
        stat_processed = self.process_indian_road_accident_statistics()
        processed.extend([str(p) for p in stat_processed])

        return PipelineExecutionSummary(
            processed_files=processed,
            quarantined_files=quarantined,
            report_files=reports,
            status="SUCCESS",
        )
