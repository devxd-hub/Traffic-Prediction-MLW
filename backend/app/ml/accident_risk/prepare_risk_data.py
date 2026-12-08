"""Reproducible A25 Risk Training Data Preparation Pipeline.

Reuses existing ROADGUARD preprocessing components (A4 cleaning/quarantine,
A5 leakage-free normalization/encoding, A6 temporal cyclical encodings, A7
geospatial coordinate validation) without fabricating synthetic negative rows,
without random road-segment mapping, and without mixing incompatible sources.
"""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from backend.app.data.preprocessing.a4_cleaning import RoadguardA4Cleaner
from backend.app.data.preprocessing.a5_normalization import RoadguardA5Transformer
from backend.app.data.preprocessing.a6_temporal import RoadguardA6TemporalProcessor
from backend.app.data.preprocessing.cleaning import (
    clean_numeric_strings,
    separate_summary_rows,
    strip_string_columns,
)
from backend.app.data.preprocessing.config import ACCIDENT_PREDICTION_SCHEMA
from backend.app.data.preprocessing.geospatial import (
    INDIA_BBOX,
    enrich_with_city_coordinates,
    validate_coordinates,
)
from .config import (
    ALLOWED_RAW_CATEGORICAL_FEATURES,
    ALLOWED_RAW_NUMERIC_FEATURES,
    AccidentRiskConfig,
    ENGINEERED_RISK_FEATURES,
    EXCLUDED_LEAKAGE_COLUMNS,
    INDIAN_CITY_MACRO_FILES,
    RISK_TIER_LABELS,
    TARGET_COLUMN,
)

logger = logging.getLogger("roadguard.accident_risk.prepare_data")


def score_to_risk_tier(
    score: float, thresholds: Optional[Dict[str, float]] = None
) -> str:
    """Map a continuous relative risk score in [0, 1] to LOW / MODERATE / HIGH."""
    th = thresholds or {"low_max_exclusive": 0.30, "moderate_max_exclusive": 0.60}
    if score < float(th["low_max_exclusive"]):
        return RISK_TIER_LABELS[0]
    if score < float(th["moderate_max_exclusive"]):
        return RISK_TIER_LABELS[1]
    return RISK_TIER_LABELS[2]


def _stratified_split_indices(
    labels: np.ndarray,
    train_ratio: float,
    val_ratio: float,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Deterministically stratify indices into disjoint train/val/test sets."""
    rng = np.random.default_rng(seed)
    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    for cls in np.unique(labels):
        cls_indices = np.where(labels == cls)[0]
        shuffled = rng.permutation(cls_indices)
        n = len(shuffled)
        n_train = max(1, int(round(n * train_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1
        train_idx.extend(shuffled[:n_train].tolist())
        val_idx.extend(shuffled[n_train : n_train + n_val].tolist())
        test_idx.extend(shuffled[n_train + n_val :].tolist())

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)
    return {
        "train": np.asarray(train_idx, dtype=np.int64),
        "val": np.asarray(val_idx, dtype=np.int64),
        "test": np.asarray(test_idx, dtype=np.int64),
    }


def _apply_train_only_imputation(
    df_all: pd.DataFrame,
    split_indices: Dict[str, np.ndarray],
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Restore raw NaNs where A4 flagged *_was_missing and impute strictly using train medians."""
    df = df_all.copy()

    # Restore true missingness before split imputation so val/test stats never leak
    for col in ALLOWED_RAW_NUMERIC_FEATURES + ALLOWED_RAW_CATEGORICAL_FEATURES:
        flag_col = f"{col}_was_missing"
        if flag_col not in df.columns:
            df[flag_col] = df[col].isna().astype(int)
        else:
            df.loc[df[flag_col] == 1, col] = np.nan

    train_mask = np.zeros(len(df), dtype=bool)
    train_mask[split_indices["train"]] = True

    fill_values: Dict[str, Any] = {}
    for col in ALLOWED_RAW_NUMERIC_FEATURES:
        train_med = float(df.loc[train_mask, col].median())
        fill_values[col] = round(train_med, 6)

    # Apply deterministic train-fitted medians with physical Age/Experience consistency
    if df["Driver_Age"].isna().any():
        age_fill = np.where(
            df["Driver_Experience"].notna(),
            np.maximum(fill_values["Driver_Age"], df["Driver_Experience"] + 4.0),
            fill_values["Driver_Age"],
        )
        df["Driver_Age"] = df["Driver_Age"].fillna(pd.Series(age_fill, index=df.index))

    if df["Driver_Experience"].isna().any():
        exp_fill = np.minimum(
            fill_values["Driver_Experience"], np.maximum(0.0, df["Driver_Age"] - 4.0)
        )
        df["Driver_Experience"] = df["Driver_Experience"].fillna(
            pd.Series(exp_fill, index=df.index)
        )

    for col in ("Traffic_Density", "Speed_Limit", "Number_of_Vehicles", "Driver_Alcohol"):
        df[col] = df[col].fillna(fill_values[col])

    for col in ALLOWED_RAW_CATEGORICAL_FEATURES:
        df[col] = df[col].fillna("Unknown")
        fill_values[col] = "Unknown"

    return df, fill_values


def _add_pre_prediction_features(
    df: pd.DataFrame, cfg: AccidentRiskConfig
) -> pd.DataFrame:
    """Add leakage-free temporal and environmental scenario features."""
    out = df.copy()

    # Reuse A6 Time_of_Day canonical hour & cyclical mappings
    hour_map = RoadguardA6TemporalProcessor.TIME_OF_DAY_REPRESENTATIVE_HOUR
    approx_hour = out["Time_of_Day"].map(hour_map).fillna(12).astype(np.int32)
    out["time_of_day_approx_hour"] = approx_hour
    out["time_of_day_sin"] = np.sin(2.0 * np.pi * approx_hour / 24.0).astype(np.float32)
    out["time_of_day_cos"] = np.cos(2.0 * np.pi * approx_hour / 24.0).astype(np.float32)
    out["is_rush_hour_estimate"] = (
        out["Time_of_Day"].isin(["Morning", "Evening"]).astype(np.int8)
    )

    out["is_adverse_weather"] = (
        out["Weather"].isin(["Rainy", "Foggy", "Stormy", "Snowy"]).astype(np.int8)
    )
    out["is_adverse_road_condition"] = (
        out["Road_Condition"].isin(["Wet", "Icy", "Under Construction"]).astype(np.int8)
    )
    out["is_low_visibility"] = (
        (
            out["Road_Light_Condition"].isin(["No Light", "Artificial Light"])
            | out["Weather"].isin(["Foggy", "Stormy"])
        ).astype(np.int8)
    )
    out["driver_age_minus_experience"] = (
        out["Driver_Age"].astype(np.float32) - out["Driver_Experience"].astype(np.float32)
    )
    out["driver_license_margin_flag"] = (
        (out["Driver_Experience"] > (out["Driver_Age"] - cfg.driver_license_min_age))
        .astype(np.int8)
    )

    missing_flag_cols = [
        f"{c}_was_missing"
        for c in (ALLOWED_RAW_NUMERIC_FEATURES + ALLOWED_RAW_CATEGORICAL_FEATURES)
        if f"{c}_was_missing" in out.columns
    ]
    out["missing_feature_count"] = out[missing_flag_cols].sum(axis=1).astype(np.int16)
    return out


_INDIAN_CITY_CANONICAL_ALIASES: Dict[str, str] = {
    "Khozikode": "Kozhikode",
    "Mallapuram": "Malappuram",
    "Thiruvanthapuram": "Thiruvananthapuram",
    "Tiruchirapalli": "Tiruchirappalli",
    "Vadodra": "Vadodara",
    "Vijaywada city": "Vijayawada City",
    "Vizaq": "Vishakhapatnam",
}


def prepare_indian_city_macro_profile(
    cfg: AccidentRiskConfig,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build clean 50-city annual macro reference table strictly separate from event training."""
    tables: Dict[str, pd.DataFrame] = {}
    for fname in INDIAN_CITY_MACRO_FILES:
        fpath = cfg.raw_dir / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Required Indian city table not found: {fpath}")
        df_raw = pd.read_csv(fpath)
        first_col = df_raw.columns[0] if "City" not in df_raw.columns else "City"
        id_col = "City" if first_col == "Sl No" else first_col
        df_clean = strip_string_columns(df_raw)
        obs_df, _ = separate_summary_rows(df_clean, identity_column=id_col)
        obs_df = obs_df[obs_df["City"].notna() & (obs_df["City"].astype(str).str.lower() != "total")].copy()
        obs_df["City"] = obs_df["City"].astype(str).str.strip().replace(_INDIAN_CITY_CANONICAL_ALIASES)
        obs_df = clean_numeric_strings(obs_df)
        tables[fname] = obs_df

    df_fatal = tables[INDIAN_CITY_MACRO_FILES[0]].copy()
    df_mode = tables[INDIAN_CITY_MACRO_FILES[1]].copy()
    df_viol = tables[INDIAN_CITY_MACRO_FILES[2]].copy()

    # Standardize violation columns before merge
    df_viol = df_viol.drop(columns=[c for c in df_viol.columns if c.startswith("Unnamed:")], errors="ignore")
    df_viol = df_viol.rename(
        columns={
            "Over-speeding": "fatalities_2024_overspeeding",
            "Drunk Driving": "fatalities_2024_drunk_driving",
            "Wrong Side": "fatalities_2024_wrong_side",
            "Jumping Red Light": "fatalities_2024_red_light",
            "Mobile Phone": "fatalities_2024_mobile_phone",
            "Others": "fatalities_2024_other_violations",
            "Total": "fatalities_2024_violation_total",
        }
    )
    df_mode = df_mode.drop(columns=["Sl No"], errors="ignore").rename(
        columns={
            "Pedestrians": "fatalities_2024_pedestrians",
            "Bicycles": "fatalities_2024_bicycles",
            "Two-Wheelers": "fatalities_2024_two_wheelers",
            "Auto Rickshaws": "fatalities_2024_auto_rickshaws",
            "Cars Taxis, vans and LMVs": "fatalities_2024_cars_lmvs",
            "Trucks lorries": "fatalities_2024_trucks_lorries",
            "Buses": "fatalities_2024_buses",
            "Other NMT (incl e-rickshaws)": "fatalities_2024_other_nmt",
            "Others": "fatalities_2024_other_modes",
        }
    )

    merged = df_fatal.merge(df_mode, on="City", how="inner", validate="one_to_one").merge(
        df_viol, on="City", how="inner", validate="one_to_one"
    )
    merged, unmatched = enrich_with_city_coordinates(merged, city_column="City")
    if unmatched:
        raise ValueError(f"Unmatched Indian cities during geocoding: {unmatched}")

    valid_coords = [
        validate_coordinates(float(r["latitude"]), float(r["longitude"]), bbox=INDIA_BBOX)[0]
        for _, r in merged.iterrows()
    ]
    merged["is_valid_coordinates"] = np.asarray(valid_coords, dtype=np.int8)

    acc_2023 = pd.to_numeric(merged["2023 Accidents"], errors="coerce")
    acc_2024 = pd.to_numeric(merged["2024 Accidents"], errors="coerce")
    kil_2024 = pd.to_numeric(merged["2024 Killed"], errors="coerce")
    inj_2024 = pd.to_numeric(merged["2024 Injured"], errors="coerce")

    merged["accidents_2023"] = acc_2023.astype("Int64")
    merged["accidents_2024"] = acc_2024.astype("Int64")
    merged["fatalities_2024"] = kil_2024.astype("Int64")
    merged["injuries_2024"] = inj_2024.astype("Int64")
    merged["fatality_per_100_accidents_2024"] = np.where(
        acc_2024 > 0, np.round(kil_2024 / acc_2024 * 100.0, 2), np.nan
    )
    merged["yoy_accident_pct_change"] = np.where(
        acc_2023 > 0, np.round((acc_2024 - acc_2023) / acc_2023 * 100.0, 2), np.nan
    )
    vtot = pd.to_numeric(merged["fatalities_2024_violation_total"], errors="coerce")
    merged["overspeeding_share_pct"] = np.where(
        vtot > 0,
        np.round(pd.to_numeric(merged["fatalities_2024_overspeeding"], errors="coerce") / vtot * 100.0, 2),
        np.nan,
    )
    merged["drunk_driving_share_pct"] = np.where(
        vtot > 0,
        np.round(pd.to_numeric(merged["fatalities_2024_drunk_driving"], errors="coerce") / vtot * 100.0, 2),
        np.nan,
    )

    # Min-max relative burden index across cities (strictly comparative macro indicator, not probability)
    acc_min, acc_max = float(acc_2024.min()), float(acc_2024.max())
    kil_min, kil_max = float(kil_2024.min()), float(kil_2024.max())
    norm_acc = (acc_2024 - acc_min) / (acc_max - acc_min) if acc_max > acc_min else 0.0
    norm_kil = (kil_2024 - kil_min) / (kil_max - kil_min) if kil_max > kil_min else 0.0
    merged["relative_city_burden_index"] = np.round(0.5 * norm_acc + 0.5 * norm_kil, 4)

    audit = {
        "cities_matched": int(len(merged)),
        "unmatched_cities": unmatched,
        "valid_india_bbox_coordinates": int(sum(valid_coords)),
        "total_2024_accidents_across_50_cities": int(acc_2024.sum()),
        "total_2024_fatalities_across_50_cities": int(kil_2024.sum()),
        "top_5_cities_by_relative_burden": merged.sort_values(
            "relative_city_burden_index", ascending=False
        )[["City", "accidents_2024", "fatalities_2024", "relative_city_burden_index"]]
        .head(5)
        .to_dict(orient="records"),
    }
    return merged, audit


def _audit_external_compatibility(cfg: AccidentRiskConfig) -> Dict[str, Any]:
    """Audit compatibility across traffic timeseries, road graph, and Indian tables."""
    road_graph_ready = (cfg.road_network_dir / "edges.parquet").exists() and (
        cfg.road_network_dir / "nodes.parquet"
    ).exists()
    traffic_exists = cfg.traffic_harmonized_parquet.exists()

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "primary_supervised_source": "dataset_traffic_accident_prediction1.csv",
        "fusion_decisions": [
            {
                "source": "METR-LA & PEMS-BAY (traffic_harmonized.parquet)",
                "present_on_disk": traffic_exists,
                "compatible_for_fusion": False,
                "reason": (
                    "Traffic sensor speed timeseries (Los Angeles 2012, SF Bay Area 2017) have zero accident "
                    "labels and 0/532 GPS coordinates; tabular accident dataset lacks dates and regions."
                ),
            },
            {
                "source": "A14-A16 OSMnx Road Network Graph",
                "present_on_disk": road_graph_ready,
                "compatible_for_fusion": False,
                "reason": (
                    "Constructed road graph artifacts do not exist on disk and tabular accident records "
                    "have zero GPS coordinates or road segment IDs; random assignment is prohibited."
                ),
            },
            {
                "source": "Indian 50-City Road Safety Tables (2023-2024)",
                "present_on_disk": all((cfg.raw_dir / f).exists() for f in INDIAN_CITY_MACRO_FILES),
                "compatible_for_fusion": False,
                "preserved_separately_as": "indian_city_annual_risk_profile.parquet",
                "reason": (
                    "Annual city-level crash/fatality totals contain no negative (non-crash) events, no "
                    "weather/time-of-day observations, and cannot be row-joined to context scenarios."
                ),
            },
            {
                "source": "Indian State & National Macro Tables (2014-2024)",
                "present_on_disk": (cfg.raw_dir / "road-accidents-2024-states-road-accidents.csv").exists(),
                "compatible_for_fusion": False,
                "reason": "Annual state/national macro totals unsuitable for record-level supervised prediction.",
            },
        ],
    }


def _build_schemas(
    df_model_ready: pd.DataFrame,
    raw_feature_cols: List[str],
    engineered_cols: List[str],
    missing_flag_cols: List[str],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    feature_cols = [c for c in df_model_ready.columns if c not in EXCLUDED_LEAKAGE_COLUMNS and c not in ("original_row_index",)]
    feature_schema = {
        "schema_version": "A25.1.0",
        "target_excluded": True,
        "leakage_columns_excluded": list(EXCLUDED_LEAKAGE_COLUMNS),
        "raw_context_features": raw_feature_cols,
        "engineered_features": engineered_cols,
        "quality_and_missing_flags": missing_flag_cols + ["flag_speed_outlier"],
        "model_ready_feature_columns": feature_cols,
        "total_model_ready_features": len(feature_cols),
    }
    target_schema = {
        "schema_version": "A24.1.0",
        "target_column": TARGET_COLUMN,
        "source_column": "Accident",
        "target_type": "binary_classification_for_relative_risk_scoring",
        "classes": {
            "0": "No accident recorded in scenario (negative)",
            "1": "Accident recorded in scenario (positive)",
        },
        "output_interpretation": (
            "Model score in [0.0, 1.0] represents RELATIVE scenario risk ranking inside the "
            "training distribution, NOT calibrated real-world probability per trip or road-km."
        ),
        "relative_risk_tiers": {
            "LOW": "score < 0.30",
            "MODERATE": "0.30 <= score < 0.60",
            "HIGH": "score >= 0.60",
        },
        "excluded_target_candidates": {
            "Accident_Severity": (
                "Excluded from both target and inputs: populated on 527 non-null rows where Accident=0.0 "
                "and represents post-event outcome severity."
            )
        },
    }
    return feature_schema, target_schema


def run_accident_risk_data_preparation(
    cfg: Optional[AccidentRiskConfig] = None,
) -> Dict[str, Any]:
    """Execute end-to-end A25 dataset preparation, quality audit, and compatibility reporting."""
    config = cfg or AccidentRiskConfig()
    config.processed_dir.mkdir(parents=True, exist_ok=True)
    (config.processed_dir / "splits").mkdir(parents=True, exist_ok=True)
    (config.processed_dir / "schemas").mkdir(parents=True, exist_ok=True)
    config.reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Reuse A4 Cleaner for initial dedup, missing-target quarantine, domain sanity, outlier flags
    cleaner = RoadguardA4Cleaner(
        raw_dir=config.raw_dir,
        processed_dir=config.processed_dir,
        reports_dir=config.reports_dir,
    )
    df_clean, df_quarantine, a4_report = cleaner.clean_tabular_accident_dataset()

    # Validate categories against repository schema before leakage stripping
    invalid_categories: Dict[str, int] = {}
    for cat_col, valid_set in ACCIDENT_PREDICTION_SCHEMA.allowed_categories.items():
        if cat_col == "Accident_Severity" or cat_col not in df_clean.columns:
            continue
        bad = df_clean[cat_col].notna() & (~df_clean[cat_col].isin(valid_set | {"Unknown"}))
        if bad.any():
            invalid_categories[cat_col] = int(bad.sum())

    # 2. Construct binary target & strip outcome leakage columns immediately
    df_clean[TARGET_COLUMN] = df_clean["Accident"].astype(np.int8)
    for leak_col in ("Accident", "Accident_Severity", "Accident_Severity_was_missing"):
        if leak_col in df_clean.columns:
            df_clean = df_clean.drop(columns=[leak_col])

    # 3. Stratified split BEFORE train-only imputation/encoding (zero data leakage)
    y_all = df_clean[TARGET_COLUMN].to_numpy(dtype=np.int8)
    split_indices = _stratified_split_indices(
        y_all, config.train_ratio, config.val_ratio, seed=config.random_state
    )
    split_labels = np.empty(len(df_clean), dtype=object)
    for split_name, idxs in split_indices.items():
        split_labels[idxs] = split_name
    df_clean["split"] = split_labels

    # 4. Fit missingness medians strictly on train split, then engineer features
    df_imputed, fill_values = _apply_train_only_imputation(df_clean, split_indices)
    df_prepared = _add_pre_prediction_features(df_imputed, config)

    # Ensure deterministic record IDs and verify zero duplicate rows remain
    df_prepared["record_id"] = [
        f"RISK_REC_{int(idx):04d}" for idx in df_prepared["original_row_index"]
    ]
    post_dup_count = int(
        df_prepared.drop(columns=["original_row_index", "record_id", "split"]).duplicated().sum()
    )

    # 5. Reuse A5 RoadguardA5Transformer (fit strictly on train split, transform all splits)
    numeric_to_scale = list(ALLOWED_RAW_NUMERIC_FEATURES) + [
        "time_of_day_approx_hour",
        "driver_age_minus_experience",
        "missing_feature_count",
    ]
    categorical_to_encode = list(ALLOWED_RAW_CATEGORICAL_FEATURES)
    flag_cols = [
        f"{c}_was_missing"
        for c in (ALLOWED_RAW_NUMERIC_FEATURES + ALLOWED_RAW_CATEGORICAL_FEATURES)
        if f"{c}_was_missing" in df_prepared.columns
    ]
    binary_flags = flag_cols + [
        "flag_speed_outlier",
        "is_rush_hour_estimate",
        "is_adverse_weather",
        "is_adverse_road_condition",
        "is_low_visibility",
        "driver_license_margin_flag",
    ]
    passthrough = [
        "original_row_index",
        "record_id",
        "split",
        "time_of_day_sin",
        "time_of_day_cos",
    ]

    train_df_raw = df_prepared[df_prepared["split"] == "train"].copy()
    val_df_raw = df_prepared[df_prepared["split"] == "val"].copy()
    test_df_raw = df_prepared[df_prepared["split"] == "test"].copy()

    transformer = RoadguardA5Transformer(default_numeric_scaler="standard")
    transformer.fit(
        train_df_raw,
        numeric_columns=numeric_to_scale,
        categorical_columns=categorical_to_encode,
        target_column=TARGET_COLUMN,
        binary_flag_columns=binary_flags,
        passthrough_columns=passthrough,
    )
    train_norm = transformer.transform(train_df_raw)
    val_norm = transformer.transform(val_df_raw)
    test_norm = transformer.transform(test_df_raw)

    transformer.metadata.save(config.processed_dir / "preprocessing_metadata.json")
    (config.processed_dir / "imputation_medians_train_only.json").write_text(
        json.dumps(fill_values, indent=2), encoding="utf-8"
    )

    # 6. Save Parquet (primary) & CSV (secondary inspection) datasets
    prepared_parquet = config.processed_dir / "accident_risk_prepared.parquet"
    prepared_csv = config.processed_dir / "accident_risk_prepared.csv"
    df_prepared.to_parquet(prepared_parquet, index=False)
    df_prepared.to_csv(prepared_csv, index=False)

    quarantine_parquet = config.processed_dir / "accident_risk_quarantined.parquet"
    df_quarantine.to_parquet(quarantine_parquet, index=False)

    split_paths: Dict[str, str] = {}
    for s_name, s_df in (("train", train_norm), ("val", val_norm), ("test", test_norm)):
        sp_path = config.processed_dir / "splits" / f"{s_name}.parquet"
        s_df.to_parquet(sp_path, index=False)
        split_paths[s_name] = str(sp_path)

    # 7. Prepare strictly separate Indian city macro reference dataset
    city_df, city_audit = prepare_indian_city_macro_profile(config)
    city_parquet = config.processed_dir / "indian_city_annual_risk_profile.parquet"
    city_csv = config.processed_dir / "indian_city_annual_risk_profile.csv"
    city_df.to_parquet(city_parquet, index=False)
    city_df.to_csv(city_csv, index=False)

    # 8. Save schemas, quality report, and compatibility report
    feature_schema, target_schema = _build_schemas(
        train_norm,
        list(ALLOWED_RAW_NUMERIC_FEATURES + ALLOWED_RAW_CATEGORICAL_FEATURES),
        list(ENGINEERED_RISK_FEATURES),
        flag_cols,
    )
    feat_schema_path = config.processed_dir / "schemas" / "feature_schema.json"
    targ_schema_path = config.processed_dir / "schemas" / "target_schema.json"
    feat_schema_path.write_text(json.dumps(feature_schema, indent=2), encoding="utf-8")
    targ_schema_path.write_text(json.dumps(target_schema, indent=2), encoding="utf-8")

    pos_count = int((y_all == 1).sum())
    neg_count = int((y_all == 0).sum())
    imbalance_ratio = round(neg_count / pos_count, 4) if pos_count else None

    split_summary = {}
    for s_name, s_df in (("train", train_norm), ("val", val_norm), ("test", test_norm)):
        n_pos = int((s_df[TARGET_COLUMN] == 1).sum())
        n_neg = int((s_df[TARGET_COLUMN] == 0).sum())
        split_summary[s_name] = {
            "rows": int(len(s_df)),
            "positive_1": n_pos,
            "negative_0": n_neg,
            "positive_rate_pct": round(n_pos / len(s_df) * 100.0, 2) if len(s_df) else 0.0,
        }

    quality_report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset": "dataset_traffic_accident_prediction1.csv",
        "raw_rows": int(a4_report.original_row_count),
        "quarantined_rows": int(a4_report.quarantined_record_count),
        "quarantine_breakdown": df_quarantine["quarantine_reason"].value_counts().to_dict()
        if not df_quarantine.empty
        else {},
        "prepared_rows": int(len(df_prepared)),
        "post_dedup_exact_duplicates": post_dup_count,
        "class_balance": {
            "positive_1": pos_count,
            "negative_0": neg_count,
            "positive_rate_pct": round(pos_count / len(df_prepared) * 100.0, 2),
            "neg_to_pos_ratio": imbalance_ratio,
            "recommended_scale_pos_weight": imbalance_ratio,
        },
        "splits": split_summary,
        "feature_count_model_ready": feature_schema["total_model_ready_features"],
        "invalid_category_counts": invalid_categories,
        "speed_outliers_flagged": int(df_prepared["flag_speed_outlier"].sum()),
        "driver_license_narrow_margin_rows": int(df_prepared["driver_license_margin_flag"].sum()),
        "missing_values_in_prepared_splits": int(train_norm.isna().sum().sum() + val_norm.isna().sum().sum() + test_norm.isna().sum().sum()),
        "geography_and_timestamps": {
            "coordinates_available": False,
            "road_segment_ids_available": False,
            "calendar_timestamps_available": False,
        },
        "indian_city_macro_profile": city_audit,
    }

    q_json = config.reports_dir / "data_quality_report.json"
    q_md = config.reports_dir / "data_quality_report.md"
    q_json.write_text(json.dumps(quality_report, indent=2), encoding="utf-8")
    q_md.write_text(_format_quality_markdown(quality_report), encoding="utf-8")

    compat_report = _audit_external_compatibility(config)
    c_json = config.reports_dir / "dataset_compatibility_report.json"
    c_md = config.reports_dir / "dataset_compatibility_report.md"
    c_json.write_text(json.dumps(compat_report, indent=2), encoding="utf-8")
    c_md.write_text(_format_compatibility_markdown(compat_report), encoding="utf-8")

    logger.info(
        "A25 risk data prepared: %d clean rows (%d+ / %d-), 50-city macro profile separate.",
        len(df_prepared),
        pos_count,
        neg_count,
    )

    return {
        "prepared_parquet": str(prepared_parquet),
        "prepared_csv": str(prepared_csv),
        "quarantine_parquet": str(quarantine_parquet),
        "split_paths": split_paths,
        "indian_city_parquet": str(city_parquet),
        "indian_city_csv": str(city_csv),
        "feature_schema": str(feat_schema_path),
        "target_schema": str(targ_schema_path),
        "quality_report_json": str(q_json),
        "quality_report_md": str(q_md),
        "compatibility_report_json": str(c_json),
        "compatibility_report_md": str(c_md),
        "summary": quality_report,
    }


def _format_quality_markdown(rep: Dict[str, Any]) -> str:
    cb = rep["class_balance"]
    lines = [
        "# ROADGUARD A25 — Accident Risk Data Quality Report",
        "",
        f"Generated At (UTC): `{rep['generated_at_utc']}`",
        "",
        "## 1. Source Audit & Quarantine Summary",
        f"- **Source Dataset:** `{rep['source_dataset']}`",
        f"- **Raw Rows:** `{rep['raw_rows']}`",
        f"- **Quarantined Rows:** `{rep['quarantined_rows']}` (`{rep['quarantine_breakdown']}`)",
        f"- **Prepared Clean Rows:** `{rep['prepared_rows']}`",
        f"- **Post-Deduplication Exact Duplicates:** `{rep['post_dedup_exact_duplicates']}`",
        f"- **Missing Values Across Model-Ready Splits:** `{rep['missing_values_in_prepared_splits']}`",
        "",
        "## 2. Class Balance (Zero Synthetic Negatives Fabricated)",
        f"- **Positive (`accident_risk_label = 1`):** `{cb['positive_1']}` (`{cb['positive_rate_pct']}%`)",
        f"- **Negative (`accident_risk_label = 0`):** `{cb['negative_0']}`",
        f"- **Negative-to-Positive Ratio:** `{cb['neg_to_pos_ratio']} : 1`",
        "",
        "## 3. Stratified Split Verification (`70% / 15% / 15%`)",
        "",
        "| Split | Rows | Positive (`1`) | Negative (`0`) | Positive Rate (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for s_name, s_val in rep["splits"].items():
        lines.append(
            f"| `{s_name}` | {s_val['rows']} | {s_val['positive_1']} | {s_val['negative_0']} | {s_val['positive_rate_pct']}% |"
        )

    lines.extend(
        [
            "",
            "## 4. Anomaly & Leakage Controls",
            "- **`Accident_Severity` Exclusion:** Dropped both `Accident_Severity` and `Accident_Severity_was_missing` strictly before split/feature engineering to eliminate post-event leakage.",
            f"- **Speed Limit Outliers (`> 140`):** `{rep['speed_outliers_flagged']}` rows retained and explicitly flagged (`flag_speed_outlier = 1`).",
            f"- **Narrow Driver Age/Experience Margin (`Exp > Age - 14`):** `{rep['driver_license_narrow_margin_rows']}` rows flagged (`driver_license_margin_flag = 1`), indicating synthetic-like source records.",
            "- **Geography & Timestamps:** Zero coordinates, zero road segment IDs, and zero calendar timestamps in primary source.",
            "",
            "## 5. Separate Macro Indian City Reference Profile",
            f"- **Cities Matched & Validated (`INDIA_BBOX`):** `{rep['indian_city_macro_profile']['cities_matched']}` / `50`",
            f"- **2024 Aggregate Accidents (50 cities):** `{rep['indian_city_macro_profile']['total_2024_accidents_across_50_cities']:,}`",
            f"- **2024 Aggregate Fatalities (50 cities):** `{rep['indian_city_macro_profile']['total_2024_fatalities_across_50_cities']:,}`",
        ]
    )
    return "\n".join(lines) + "\n"


def _format_compatibility_markdown(rep: Dict[str, Any]) -> str:
    lines = [
        "# ROADGUARD A25 — Dataset Compatibility & Limitation Report",
        "",
        f"Generated At (UTC): `{rep['generated_at_utc']}`",
        f"Primary Supervised Risk Dataset: `{rep['primary_supervised_source']}`",
        "",
        "| External Dataset / Artifact | On Disk | Compatible for Row-Level Fusion | Decision & Engineering Justification |",
        "|---|---|---|---|",
    ]
    for item in rep["fusion_decisions"]:
        lines.append(
            f"| `{item['source']}` | `{item['present_on_disk']}` | `{item['compatible_for_fusion']}` | {item['reason']} |"
        )
    return "\n".join(lines) + "\n"
