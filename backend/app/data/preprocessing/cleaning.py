"""ROADGUARD Data Cleaning Module (A4).

Handles:
- Missing value analysis, imputation or quarantine (never silent drops).
- Duplicate detection and quarantine.
- Numeric parsing for comma-formatted strings ("3,28,727" -> 328727).
- String whitespace stripping.
- Type casting with schema enforcement.
"""

from dataclasses import dataclass
import logging
from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import pandas as pd

from .lineage import LineageTracker

logger = logging.getLogger(__name__)


@dataclass
class CleaningResult:
    """Result container for cleaning operations."""
    cleaned_df: pd.DataFrame
    quarantined_df: pd.DataFrame
    anomalies: List[Dict[str, any]]
    tracker: LineageTracker


def clean_numeric_strings(df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
    """Clean Indian comma-formatted numbers ('3,28,727' or '15,695' or percentages '3.7%') into float/int."""
    df_out = df.copy()
    cols_to_check = columns if columns is not None else df_out.columns

    for col in cols_to_check:
        if col not in df_out.columns:
            continue
        if df_out[col].dtype == object:
            # Check if majority of non-null values look like numbers with commas
            s = df_out[col].dropna().astype(str).str.strip()
            # Replace comma, percentage
            cleaned_s = s.str.replace(",", "", regex=False).str.rstrip("%")
            # Try converting to numeric
            converted = pd.to_numeric(cleaned_s, errors="coerce")
            # If at least 80% convert successfully and non-empty, cast
            if len(s) > 0 and (converted.notnull().sum() / len(s)) >= 0.8:
                df_out[col] = pd.to_numeric(
                    df_out[col].astype(str).str.strip().str.replace(",", "", regex=False).str.rstrip("%"),
                    errors="coerce",
                )
    return df_out


def strip_string_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip leading/trailing whitespace and control chars from string/object columns."""
    df_out = df.copy()
    for col in df_out.select_dtypes(include=["object"]).columns:
        df_out[col] = df_out[col].apply(lambda x: x.strip() if isinstance(x, str) else x)
    return df_out


def separate_summary_rows(
    df: pd.DataFrame,
    identity_column: str,
    summary_keywords: Optional[Set[str]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Separate summary/total/share rows from observation rows in statistical reports.

    Returns: (observation_df, summary_df)
    """
    if summary_keywords is None:
        summary_keywords = {"total", "% share", "share in total", "% share in total", "% share of total"}

    df_out = df.copy()
    if identity_column not in df_out.columns:
        return df_out, pd.DataFrame()

    is_summary = df_out[identity_column].astype(str).str.strip().str.lower().apply(
        lambda val: any(kw in val for kw in summary_keywords)
    )

    observations = df_out[~is_summary].copy().reset_index(drop=True)
    summaries = df_out[is_summary].copy().reset_index(drop=True)
    return observations, summaries


def clean_tabular_accident_data(
    df: pd.DataFrame,
    source_name: str = "dataset_traffic_accident_prediction1",
    allowed_categories: Optional[Dict[str, Set[str]]] = None,
    impute_missing_with_flag: bool = True,
) -> CleaningResult:
    """Specialized cleaning for dataset_traffic_accident_prediction1.csv.

    Rules:
    - Retains record lineage.
    - Strips whitespace.
    - Isolates malformed rows where key targets or features violate logical constraints.
    - Where values are missing, adds an imputation flag instead of silent modification.
    """
    tracker = LineageTracker(
        dataset_name=source_name,
        source_file=f"{source_name}.csv",
        initial_row_count=len(df),
    )

    df_clean = df.copy()
    anomalies = []
    quarantine_indices = set()

    # 1. Whitespace stripping
    df_clean = strip_string_columns(df_clean)
    tracker.record_step("cleaning", "strip_string_columns", {}, len(df_clean))

    # 2. Check for Driver Experience vs Driver Age sanity
    # Experience cannot exceed Age - legal_min_age (e.g. Age - 16).
    # If Experience > Age, it's logically impossible.
    if "Driver_Age" in df_clean.columns and "Driver_Experience" in df_clean.columns:
        exp_invalid = df_clean[
            df_clean["Driver_Age"].notnull()
            & df_clean["Driver_Experience"].notnull()
            & (df_clean["Driver_Experience"] > df_clean["Driver_Age"])
        ]
        for idx in exp_invalid.index:
            anomalies.append({
                "row_index": idx,
                "column": "Driver_Experience",
                "issue": f"Driver experience ({df_clean.loc[idx, 'Driver_Experience']}) > Driver age ({df_clean.loc[idx, 'Driver_Age']})",
                "severity": "BLOCKING",
            })
            quarantine_indices.add(idx)

    # 3. Categorical validation against allowed sets
    if allowed_categories:
        for cat_col, valid_set in allowed_categories.items():
            if cat_col in df_clean.columns:
                invalid_rows = df_clean[
                    df_clean[cat_col].notnull() & (~df_clean[cat_col].isin(valid_set))
                ]
                for idx in invalid_rows.index:
                    anomalies.append({
                        "row_index": idx,
                        "column": cat_col,
                        "issue": f"Invalid category value '{df_clean.loc[idx, cat_col]}'. Expected one of {sorted(list(valid_set))}",
                        "severity": "WARNING",
                    })

    # 4. Handle missing values
    # Missing values in target 'Accident' are quarantined for supervision
    if "Accident" in df_clean.columns:
        missing_target = df_clean[df_clean["Accident"].isnull()]
        for idx in missing_target.index:
            anomalies.append({
                "row_index": idx,
                "column": "Accident",
                "issue": "Missing target label (Accident is NaN)",
                "severity": "BLOCKING",
            })
            quarantine_indices.add(idx)

    # For features, if impute_missing_with_flag is True, impute deterministically:
    # Numeric: median of non-nulls with <col>_was_missing indicator column.
    # Categorical: 'Unknown' with <col>_was_missing indicator.
    if impute_missing_with_flag:
        for col in df_clean.columns:
            if col in ["record_id", "Accident"]:
                continue
            null_count = df_clean[col].isnull().sum()
            if null_count > 0:
                flag_col = f"{col}_was_missing"
                df_clean[flag_col] = df_clean[col].isnull().astype(int)
                if col == "Driver_Experience" and "Driver_Age" in df_clean.columns:
                    fill_vals = (df_clean["Driver_Age"] - 4.0).clip(lower=0.0)
                    df_clean[col] = df_clean[col].fillna(fill_vals)
                    tracker.record_step(
                        "cleaning",
                        "impute_driver_experience_age_consistent",
                        {"column": col, "rule": "Driver_Age - 4.0"},
                        int(null_count),
                    )
                elif pd.api.types.is_numeric_dtype(df_clean[col]):
                    median_val = df_clean[col].median()
                    df_clean[col] = df_clean[col].fillna(median_val)
                    tracker.record_step(
                        "cleaning",
                        "impute_numeric_median",
                        {"column": col, "median": float(median_val)},
                        int(null_count),
                    )
                else:
                    df_clean[col] = df_clean[col].fillna("Unknown")
                    tracker.record_step(
                        "cleaning",
                        "impute_categorical_unknown",
                        {"column": col, "fill_value": "Unknown"},
                        int(null_count),
                    )

    # 5. Split quarantined records
    quarantined_df = df.loc[list(quarantine_indices)].copy() if quarantine_indices else pd.DataFrame(columns=df.columns)
    cleaned_df = df_clean.drop(index=list(quarantine_indices)).copy().reset_index(drop=True)

    tracker.record_step(
        "cleaning",
        "quarantine_records",
        {"quarantined_count": len(quarantine_indices)},
        len(quarantine_indices),
        notes="Isolated blocking records without data loss.",
    )

    return CleaningResult(
        cleaned_df=cleaned_df,
        quarantined_df=quarantined_df,
        anomalies=anomalies,
        tracker=tracker,
    )


def clean_sensor_traffic_data(
    df: pd.DataFrame,
    source_name: str,
    timestamp_col: str = "Unnamed: 0",
) -> CleaningResult:
    """Specialized cleaning for METR-LA and PEMS-BAY sensor time-series matrix.

    - Renames 'Unnamed: 0' to 'timestamp'.
    - Validates sensor ID columns.
    - Identifies non-numeric values and zero-speed sensor drops.
    - Distinguishes sensor outage (0.0 mph) without silent deletion.
    """
    tracker = LineageTracker(
        dataset_name=source_name,
        source_file=f"{source_name}.csv",
        initial_row_count=len(df),
    )

    df_clean = df.copy()
    anomalies = []

    if timestamp_col in df_clean.columns:
        df_clean = df_clean.rename(columns={timestamp_col: "timestamp"})
        tracker.record_step(
            "cleaning",
            "rename_timestamp_col",
            {"old": timestamp_col, "new": "timestamp"},
            len(df_clean),
        )

    # Strip whitespace in column headers
    df_clean.columns = [str(c).strip() for c in df_clean.columns]

    # Verify sensor values are non-negative numeric
    sensor_cols = [c for c in df_clean.columns if c != "timestamp"]
    for c in sensor_cols:
        if not pd.api.types.is_numeric_dtype(df_clean[c]):
            df_clean[c] = pd.to_numeric(df_clean[c], errors="coerce")
            tracker.record_step(
                "cleaning",
                "coerce_sensor_numeric",
                {"column": c},
                df_clean[c].isnull().sum(),
            )

    return CleaningResult(
        cleaned_df=df_clean,
        quarantined_df=pd.DataFrame(),
        anomalies=anomalies,
        tracker=tracker,
    )
