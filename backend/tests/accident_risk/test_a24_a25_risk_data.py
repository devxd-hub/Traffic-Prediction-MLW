"""Tests for A24 Accident Risk Target & A25 Risk Training Data Preparation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.app.ml.accident_risk import (
    AccidentRiskConfig,
    EXCLUDED_LEAKAGE_COLUMNS,
    TARGET_COLUMN,
    prepare_indian_city_macro_profile,
    run_accident_risk_data_preparation,
    score_to_risk_tier,
)


def _write_synthetic_raw_dir(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Tabular accident dataset with: missing targets, exact duplicate, Age < Exp anomaly, speed outlier, missing feature
    rows = []
    rng = np.random.default_rng(7)
    weathers = ["Clear", "Rainy", "Foggy", "Stormy", "Snowy"]
    roads = ["Highway", "City Road", "Rural Road", "Mountain Road"]
    tods = ["Morning", "Afternoon", "Evening", "Night"]
    conds = ["Dry", "Wet", "Icy", "Under Construction"]
    vehs = ["Car", "Truck", "Bus", "Motorcycle"]
    lights = ["Daylight", "Artificial Light", "No Light"]

    for i in range(60):
        rows.append(
            {
                "Weather": weathers[i % len(weathers)],
                "Road_Type": roads[i % len(roads)],
                "Time_of_Day": tods[i % len(tods)],
                "Traffic_Density": float(i % 3),
                "Speed_Limit": 190.0 if i == 0 else float(40 + (i % 5) * 15),
                "Number_of_Vehicles": float(1 + (i % 4)),
                "Driver_Alcohol": float(1 if i % 6 == 0 else 0),
                "Accident_Severity": "High" if i % 2 == 0 else "Low",  # present even on Accident=0!
                "Road_Condition": conds[i % len(conds)],
                "Vehicle_Type": vehs[i % len(vehs)],
                "Driver_Age": float(22 + (i % 40)),
                "Driver_Experience": float(2 + (i % 20)),
                "Road_Light_Condition": lights[i % len(lights)],
                "Accident": 1.0 if i < 20 else 0.0,
            }
        )

    # Row 60: exact duplicate of row 1
    rows.append(dict(rows[1]))
    # Row 61: missing Accident target (must be quarantined)
    r_missing = dict(rows[2])
    r_missing["Accident"] = np.nan
    rows.append(r_missing)
    # Row 62: impossible Driver_Experience > Driver_Age (must be quarantined)
    r_impossible = dict(rows[3])
    r_impossible["Driver_Age"] = 20.0
    r_impossible["Driver_Experience"] = 25.0
    rows.append(r_impossible)
    # Row 4: missing Speed_Limit feature (must be imputed strictly from train split, with flag=1)
    rows[4]["Speed_Limit"] = np.nan
    # Row 5: extreme outlier Speed_Limit in test/val shouldn't leak if in val/test; keep deterministic

    pd.DataFrame(rows).to_csv(raw_dir / "dataset_traffic_accident_prediction1.csv", index=False)

    # Copy minimal compatible 3 Indian city tables (2 cities + Total row)
    pd.DataFrame(
        [
            {"Sl No": 1.0, "City": "Delhi", "2023 Accidents": "5,834", "2024 Accidents": "5,657", "2023 Ranking Accidents": 1.0, "2024 Ranking Accidents": 1.0, "2023 Killed": "1,457", "2024 Killed": "1,551", "2023 Ranking Killed": 1.0, "2024 Ranking Killed": 1.0, "2023 Injured": "5,470", "2024 Injured": "5,224", "2023 Ranking Injured": 1.0, "2024 Ranking Injured": 1.0},
            {"Sl No": 2.0, "City": "Mumbai", "2023 Accidents": "1,659", "2024 Accidents": "1,800", "2023 Ranking Accidents": 18.0, "2024 Ranking Accidents": 19.0, "2023 Killed": "350", "2024 Killed": "380", "2023 Ranking Killed": 21.0, "2024 Ranking Killed": 20.0, "2023 Injured": "1,400", "2024 Injured": "1,500", "2023 Ranking Injured": 20.0, "2024 Ranking Injured": 19.0},
            {"Sl No": np.nan, "City": "Total", "2023 Accidents": "7,493", "2024 Accidents": "7,457", "2023 Ranking Accidents": np.nan, "2024 Ranking Accidents": np.nan, "2023 Killed": "1,807", "2024 Killed": "1,931", "2023 Ranking Killed": np.nan, "2024 Ranking Killed": np.nan, "2023 Injured": "6,870", "2024 Injured": "6,724", "2023 Ranking Injured": np.nan, "2024 Ranking Injured": np.nan},
        ]
    ).to_csv(raw_dir / "road-accidents-2024-cities-accidents-fatalities.csv", index=False)

    pd.DataFrame(
        [
            {"Sl No": 1.0, "City": "Delhi", "Pedestrians": "500", "Bicycles": "50", "Two-Wheelers": "500", "Auto Rickshaws": "50", "Cars Taxis, vans and LMVs": "200", "Trucks lorries": "100", "Buses": "50", "Other NMT (incl e-rickshaws)": "51", "Others": "50"},
            {"Sl No": 2.0, "City": "Mumbai", "Pedestrians": "150", "Bicycles": "10", "Two-Wheelers": "120", "Auto Rickshaws": "20", "Cars Taxis, vans and LMVs": "40", "Trucks lorries": "20", "Buses": "10", "Other NMT (incl e-rickshaws)": "5", "Others": "5"},
            {"Sl No": np.nan, "City": "Total", "Pedestrians": "650", "Bicycles": "60", "Two-Wheelers": "620", "Auto Rickshaws": "70", "Cars Taxis, vans and LMVs": "240", "Trucks lorries": "120", "Buses": "60", "Other NMT (incl e-rickshaws)": "56", "Others": "55"},
        ]
    ).to_csv(raw_dir / "road-accidents-2024-cities-fatalities-mode.csv", index=False)

    pd.DataFrame(
        [
            {"City": "Delhi", "Over-speeding": "800", "Drunk Driving": "50", "Wrong Side": "100", "Jumping Red Light": "50", "Mobile Phone": "20", "Others": "531", "Total": "1,551"},
            {"City": "Mumbai", "Over-speeding": "200", "Drunk Driving": "20", "Wrong Side": "30", "Jumping Red Light": "10", "Mobile Phone": "10", "Others": "110", "Total": "380"},
            {"City": "Total", "Over-speeding": "1,000", "Drunk Driving": "70", "Wrong Side": "130", "Jumping Red Light": "60", "Mobile Phone": "30", "Others": "641", "Total": "1,931"},
        ]
    ).to_csv(raw_dir / "road-accidents-2024-cities-fatalities-traffic-violation.csv", index=False)


def test_risk_config_and_tier_mapping():
    assert score_to_risk_tier(0.15) == "LOW"
    assert score_to_risk_tier(0.30) == "MODERATE"
    assert score_to_risk_tier(0.5999) == "MODERATE"
    assert score_to_risk_tier(0.60) == "HIGH"
    with pytest.raises(ValueError):
        AccidentRiskConfig(train_ratio=0.8, val_ratio=0.2, test_ratio=0.2)


def test_prepare_risk_data_quarantine_leakage_and_splits(tmp_path: Path):
    raw_dir = tmp_path / "raw"
    _write_synthetic_raw_dir(raw_dir)
    cfg = AccidentRiskConfig(
        raw_dir=raw_dir,
        processed_dir=tmp_path / "processed",
        reports_dir=tmp_path / "reports",
        road_network_dir=tmp_path / "missing_road_net",
        traffic_harmonized_parquet=tmp_path / "missing_traffic.parquet",
    )

    out1 = run_accident_risk_data_preparation(cfg)
    out2 = run_accident_risk_data_preparation(cfg)

    df_prep = pd.read_parquet(out1["prepared_parquet"])
    df_quar = pd.read_parquet(out1["quarantine_parquet"])
    train_df = pd.read_parquet(out1["split_paths"]["train"])
    val_df = pd.read_parquet(out1["split_paths"]["val"])
    test_df = pd.read_parquet(out1["split_paths"]["test"])

    # 1. Quarantine checks: 1 exact duplicate + 1 missing target + 1 impossible Experience>Age = 3 quarantined; 60 clean
    assert len(df_quar) == 3
    assert set(df_quar["quarantine_reason"]) == {
        "CONFIRMED_EXACT_DUPLICATE",
        "MISSING_TARGET_ACCIDENT",
        "DRIVER_EXPERIENCE_EXCEEDS_AGE",
    }
    assert len(df_prep) == 60
    assert (df_prep[TARGET_COLUMN] == 1).sum() == 20
    assert (df_prep[TARGET_COLUMN] == 0).sum() == 40

    # 2. Strict outcome-leakage removal: Accident_Severity & Accident_Severity_was_missing absent everywhere
    for leaked in ("Accident_Severity", "Accident_Severity_was_missing", "Accident"):
        assert leaked not in df_prep.columns
        assert leaked not in train_df.columns
        assert leaked not in val_df.columns
        assert leaked not in test_df.columns

    feat_schema = json.loads(Path(out1["feature_schema"]).read_text(encoding="utf-8"))
    for banned in EXCLUDED_LEAKAGE_COLUMNS:
        assert banned not in feat_schema["model_ready_feature_columns"]

    # 3. Stratified split disjointness & no NaNs
    train_ids = set(train_df["record_id"])
    val_ids = set(val_df["record_id"])
    test_ids = set(test_df["record_id"])
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert len(train_df) + len(val_df) + len(test_df) == 60
    assert int(train_df.isna().sum().sum()) == 0
    assert int(val_df.isna().sum().sum()) == 0
    assert int(test_df.isna().sum().sum()) == 0

    # 4. Separate Indian city macro profile & compatibility audit
    city_df = pd.read_parquet(out1["indian_city_parquet"])
    assert len(city_df) == 2
    assert set(city_df["City"]) == {"Delhi", "Mumbai"}
    assert (city_df["is_valid_coordinates"] == 1).all()

    compat = json.loads(Path(out1["compatibility_report_json"]).read_text(encoding="utf-8"))
    assert all(item["compatible_for_fusion"] is False for item in compat["fusion_decisions"])

    # 5. Reproducibility
    df_prep2 = pd.read_parquet(out2["prepared_parquet"])
    pd.testing.assert_frame_equal(df_prep, df_prep2)


def test_real_repository_prepared_outputs_verified():
    # Verify real prepared outputs match expected counts without fabricating negatives or leaking Accident_Severity
    proc_dir = Path("E:/PROJECTS/ROADGUARD-1/datasets/processed/accident_risk")
    assert (proc_dir / "accident_risk_prepared.parquet").exists()
    assert (proc_dir / "indian_city_annual_risk_profile.parquet").exists()
    df_prep = pd.read_parquet(proc_dir / "accident_risk_prepared.parquet")
    assert len(df_prep) == 784
    assert int((df_prep[TARGET_COLUMN] == 1).sum()) == 234
    assert int((df_prep[TARGET_COLUMN] == 0).sum()) == 550
    assert "Accident_Severity" not in df_prep.columns
    assert "Accident_Severity_was_missing" not in df_prep.columns

    city_df = pd.read_parquet(proc_dir / "indian_city_annual_risk_profile.parquet")
    assert len(city_df) == 50
    assert (city_df["is_valid_coordinates"] == 1).all()
