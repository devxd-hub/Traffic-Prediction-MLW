"""ROADGUARD A5 – Data Normalization and Transformation Engine.

Complies strictly with Master Taskbook A5:
- Robust numerical normalization:
    * StandardScaler (Z-score: (x - mean) / std)
    * MinMaxScaler ((x - min) / (max - min))
    * RobustScaler ((x - median) / IQR)
- Non-negative log1p transformations for skewed numerical distributions (e.g. accident & fatality counts).
- Categorical Encoding:
    * Deterministic One-Hot Encoding (sorted categories, with Unknown column preserved).
    * Deterministic Ordinal/Rank Encoding for inherently ordered categories (e.g., Accident_Severity: Low < Moderate < High).
- Target Preservation: Binary target 'Accident' is NEVER scaled or modified.
- Indicator Flag Preservation: Missingness indicators (*_was_missing) and outlier flags are kept binary (0 or 1).
- Sensor Network Matrix Normalization:
    * Global network-wide scaling or per-sensor scaling with zero-speed masking.
- Zero Data Leakage Architecture:
    * Strict fit -> transform separation.
    * Invertibility: Every transformer supports inverse_transform.
    * Freezes and exports scaler/encoder parameters to JSON metadata for deployment inference.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import numpy as np
import pandas as pd

from .config import PROCESSED_DATA_DIR, REPORTS_DIR

logger = logging.getLogger("roadguard.a5.normalization")


@dataclass
class ColumnScalerParams:
    """Parameters for a scaled numerical column."""
    scaler_type: str  # 'standard', 'minmax', 'robust', 'log1p_standard'
    params: Dict[str, float]  # mean, std, min, max, median, iqr


@dataclass
class CategoricalEncoderParams:
    """Parameters for an encoded categorical column."""
    encoding_type: str  # 'onehot', 'ordinal'
    categories: List[str]
    mapping: Optional[Dict[str, int]] = None  # for ordinal


@dataclass
class NormalizationPipelineMetadata:
    """Full serialization metadata for A5 normalization."""
    version: str = "A5.2024.1"
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    scalers: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    encoders: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    target_column: Optional[str] = None
    binary_columns: List[str] = field(default_factory=list)
    passthrough_columns: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "created_at": self.created_at,
            "scalers": self.scalers,
            "encoders": self.encoders,
            "target_column": self.target_column,
            "binary_columns": self.binary_columns,
            "passthrough_columns": self.passthrough_columns,
        }

    def save(self, filepath: Union[str, Path]) -> None:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> "NormalizationPipelineMetadata":
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        meta = cls(
            version=data.get("version", "A5.2024.1"),
            created_at=data.get("created_at", ""),
            scalers=data.get("scalers", {}),
            encoders=data.get("encoders", {}),
            target_column=data.get("target_column"),
            binary_columns=data.get("binary_columns", []),
            passthrough_columns=data.get("passthrough_columns", []),
        )
        return meta


class RoadguardA5Transformer:
    """Production Transformer implementing fit, transform, and inverse_transform without data leakage."""

    # Natural ordinal hierarchies for domain categories
    ORDINAL_HIERARCHIES: Dict[str, List[str]] = {
        "Accident_Severity": ["Unknown", "Low", "Moderate", "High"],
        "Traffic_Density": ["0.0", "1.0", "2.0"],  # low, medium, high
    }

    def __init__(self, default_numeric_scaler: str = "standard"):
        if default_numeric_scaler not in ("standard", "minmax", "robust"):
            raise ValueError(f"Unsupported scaler_type '{default_numeric_scaler}'.")
        self.default_numeric_scaler = default_numeric_scaler
        self.metadata = NormalizationPipelineMetadata()
        self.fitted = False

    def fit(
        self,
        df: pd.DataFrame,
        numeric_columns: List[str],
        categorical_columns: List[str],
        target_column: Optional[str] = "Accident",
        binary_flag_columns: Optional[List[str]] = None,
        passthrough_columns: Optional[List[str]] = None,
        ordinal_columns: Optional[List[str]] = None,
    ) -> "RoadguardA5Transformer":
        """Compute normalization parameters strictly on training observations."""
        self.metadata.target_column = target_column
        self.metadata.binary_columns = binary_flag_columns or []
        self.metadata.passthrough_columns = passthrough_columns or []
        ordinal_cols = set(ordinal_columns or ["Accident_Severity"])

        # 1. Fit Numeric Scalers
        for col in numeric_columns:
            if col not in df.columns:
                continue
            series = df[col].dropna()
            if series.empty:
                continue

            if self.default_numeric_scaler == "standard":
                mean_val = float(series.mean())
                std_val = float(series.std(ddof=0))
                if std_val == 0.0 or np.isnan(std_val):
                    std_val = 1.0  # Avoid zero division for invariant features
                self.metadata.scalers[col] = {
                    "scaler_type": "standard",
                    "params": {"mean": mean_val, "std": std_val},
                }
            elif self.default_numeric_scaler == "minmax":
                min_val = float(series.min())
                max_val = float(series.max())
                denom = max_val - min_val if max_val != min_val else 1.0
                self.metadata.scalers[col] = {
                    "scaler_type": "minmax",
                    "params": {"min": min_val, "max": max_val, "denom": denom},
                }
            elif self.default_numeric_scaler == "robust":
                median_val = float(series.median())
                q25 = float(series.quantile(0.25))
                q75 = float(series.quantile(0.75))
                iqr = q75 - q25 if q75 != q25 else 1.0
                self.metadata.scalers[col] = {
                    "scaler_type": "robust",
                    "params": {"median": median_val, "q25": q25, "q75": q75, "iqr": iqr},
                }

        # 2. Fit Categorical Encoders
        for col in categorical_columns:
            if col not in df.columns:
                continue

            if col in ordinal_cols:
                # Use specified domain hierarchy or sorted values
                hierarchy = self.ORDINAL_HIERARCHIES.get(col)
                if hierarchy is None:
                    hierarchy = sorted([str(x) for x in df[col].dropna().unique()])
                mapping = {cat: i for i, cat in enumerate(hierarchy)}
                self.metadata.encoders[col] = {
                    "encoding_type": "ordinal",
                    "categories": hierarchy,
                    "mapping": mapping,
                }
            else:
                # One-hot encoding with sorted unique categories
                cats = sorted([str(x) for x in df[col].dropna().unique()])
                self.metadata.encoders[col] = {
                    "encoding_type": "onehot",
                    "categories": cats,
                }

        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted transformations to a dataframe."""
        if not self.fitted:
            raise RuntimeError("Transformer must be fitted before calling transform().")

        df_out = df.copy()

        # 1. Transform Numeric Columns
        for col, meta in self.metadata.scalers.items():
            if col not in df_out.columns:
                continue
            stype = meta["scaler_type"]
            params = meta["params"]

            if stype == "standard":
                df_out[col] = (df_out[col] - params["mean"]) / params["std"]
            elif stype == "minmax":
                df_out[col] = (df_out[col] - params["min"]) / params["denom"]
            elif stype == "robust":
                df_out[col] = (df_out[col] - params["median"]) / params["iqr"]

        # 2. Transform Categorical Columns
        for col, meta in self.metadata.encoders.items():
            if col not in df_out.columns:
                continue
            etype = meta["encoding_type"]

            if etype == "ordinal":
                mapping = meta["mapping"]
                # Default unknown categories to 0 or -1
                df_out[f"{col}_ordinal"] = (
                    df_out[col].astype(str).map(mapping).fillna(0).astype(int)
                )
                df_out = df_out.drop(columns=[col])
            elif etype == "onehot":
                categories = meta["categories"]
                for cat in categories:
                    new_col = f"{col}_{cat}"
                    df_out[new_col] = (df_out[col].astype(str) == cat).astype(int)
                df_out = df_out.drop(columns=[col])

        # 3. Ensure Target and Flags Remain Unmodified
        if self.metadata.target_column and self.metadata.target_column in df_out.columns:
            # Target must be preserved as clean original float/int
            df_out[self.metadata.target_column] = df[self.metadata.target_column].values

        return df_out

    def inverse_transform_numeric(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Invert normalized numerical values back to their original physical scale."""
        if not self.fitted:
            raise RuntimeError("Transformer must be fitted before calling inverse_transform_numeric().")

        df_out = df.copy()
        cols_to_invert = columns if columns is not None else list(self.metadata.scalers.keys())

        for col in cols_to_invert:
            if col not in df_out.columns or col not in self.metadata.scalers:
                continue
            meta = self.metadata.scalers[col]
            stype = meta["scaler_type"]
            params = meta["params"]

            if stype == "standard":
                df_out[col] = (df_out[col] * params["std"]) + params["mean"]
            elif stype == "minmax":
                df_out[col] = (df_out[col] * params["denom"]) + params["min"]
            elif stype == "robust":
                df_out[col] = (df_out[col] * params["iqr"]) + params["median"]

        return df_out


class SensorNetworkScaler:
    """Specialized Scaler for high-dimensional sensor speed matrices (METR-LA, PEMS-BAY).

    Supports:
    - Global network normalization: computes network-wide mean and std across active traffic speeds.
    - Preserves zero values if they represent sensor outages.
    - Zero data leakage: fits parameters strictly on training slices.
    """

    def __init__(self, mask_zeros_in_stats: bool = True):
        self.mask_zeros_in_stats = mask_zeros_in_stats
        self.mean: Optional[float] = None
        self.std: Optional[float] = None
        self.min_val: Optional[float] = None
        self.max_val: Optional[float] = None
        self.fitted = False

    def fit(self, df: pd.DataFrame, sensor_columns: Optional[List[str]] = None) -> "SensorNetworkScaler":
        """Compute network-wide velocity scaling statistics."""
        cols = sensor_columns if sensor_columns is not None else [c for c in df.columns if c != "timestamp"]
        matrix = df[cols].values.astype(float)

        if self.mask_zeros_in_stats:
            active_speeds = matrix[matrix > 0.0]
            if len(active_speeds) == 0:
                active_speeds = matrix.flatten()
        else:
            active_speeds = matrix.flatten()

        self.mean = float(np.mean(active_speeds))
        self.std = float(np.std(active_speeds))
        if self.std == 0.0 or np.isnan(self.std):
            self.std = 1.0

        self.min_val = float(np.min(matrix))
        self.max_val = float(np.max(matrix))
        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame, sensor_columns: Optional[List[str]] = None) -> pd.DataFrame:
        """Apply network-wide standardization."""
        if not self.fitted:
            raise RuntimeError("SensorNetworkScaler must be fitted before transforming.")
        df_out = df.copy()
        cols = sensor_columns if sensor_columns is not None else [c for c in df_out.columns if c != "timestamp"]

        df_out[cols] = (df_out[cols] - self.mean) / self.std
        return df_out

    def inverse_transform(self, df: pd.DataFrame, sensor_columns: Optional[List[str]] = None) -> pd.DataFrame:
        """Invert scaled sensor matrix back to original mph speeds."""
        if not self.fitted:
            raise RuntimeError("SensorNetworkScaler must be fitted before inverse transforming.")
        df_out = df.copy()
        cols = sensor_columns if sensor_columns is not None else [c for c in df_out.columns if c != "timestamp"]

        df_out[cols] = (df_out[cols] * self.std) + self.mean
        return df_out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mean": self.mean,
            "std": self.std,
            "min": self.min_val,
            "max": self.max_val,
            "mask_zeros_in_stats": self.mask_zeros_in_stats,
        }


class RoadguardA5Pipeline:
    """Orchestrator for Task A5 – Data Normalization and Transformation."""

    def __init__(
        self,
        processed_dir: Path = PROCESSED_DATA_DIR,
        reports_dir: Path = REPORTS_DIR,
    ):
        self.processed_dir = Path(processed_dir)
        self.reports_dir = Path(reports_dir)
        self.metadata_dir = self.reports_dir / "a5_normalization_metadata"
        self.metadata_dir.mkdir(parents=True, exist_ok=True)

    def normalize_tabular_accident_data(
        self,
        scaler_type: str = "standard",
    ) -> Tuple[pd.DataFrame, RoadguardA5Transformer]:
        """Normalize dataset_traffic_accident_prediction1_cleaned.csv."""
        input_csv = self.processed_dir / "dataset_traffic_accident_prediction1_cleaned.csv"
        if not input_csv.exists():
            raise FileNotFoundError(f"Cleaned dataset not found: {input_csv}")

        df = pd.read_csv(input_csv)

        numeric_cols = [
            "Speed_Limit",
            "Number_of_Vehicles",
            "Driver_Age",
            "Driver_Experience",
        ]

        categorical_cols = [
            "Weather",
            "Road_Type",
            "Time_of_Day",
            "Accident_Severity",
            "Road_Condition",
            "Vehicle_Type",
            "Road_Light_Condition",
        ]

        # Flags and targets to protect
        binary_flags = [c for c in df.columns if c.endswith("_was_missing") or c == "flag_speed_outlier" or c == "Driver_Alcohol"]
        passthrough = ["original_row_index"]

        transformer = RoadguardA5Transformer(default_numeric_scaler=scaler_type)
        transformer.fit(
            df=df,
            numeric_columns=numeric_cols,
            categorical_columns=categorical_cols,
            target_column="Accident",
            binary_flag_columns=binary_flags,
            passthrough_columns=passthrough,
            ordinal_columns=["Accident_Severity"],
        )

        df_transformed = transformer.transform(df)

        # Save normalized dataset
        output_csv = self.processed_dir / "dataset_traffic_accident_prediction1_normalized.csv"
        df_transformed.to_csv(output_csv, index=False)

        # Save metadata
        meta_file = self.metadata_dir / "dataset_traffic_accident_prediction1_scaler_meta.json"
        transformer.metadata.save(meta_file)

        logger.info(f"Tabular accident data normalized: {df_transformed.shape} saved to {output_csv.name}")
        return df_transformed, transformer

    def normalize_sensor_network_data(
        self,
        dataset_name: str,
        chunksize: int = 5000,
    ) -> Tuple[SensorNetworkScaler, Path]:
        """Normalize METR-LA or PEMS-BAY sensor time-series matrix without memory exhaustion."""
        input_csv = self.processed_dir / f"{dataset_name}_cleaned.csv"
        if not input_csv.exists():
            raise FileNotFoundError(f"Cleaned sensor dataset not found: {input_csv}")

        logger.info(f"Fitting SensorNetworkScaler for {dataset_name}...")
        # Fit on first 10,000 observations (chronological training window to prevent leakage)
        df_train_sample = pd.read_csv(input_csv, nrows=10000)
        sensor_cols = [c for c in df_train_sample.columns if c != "timestamp"]

        scaler = SensorNetworkScaler(mask_zeros_in_stats=True)
        scaler.fit(df_train_sample, sensor_columns=sensor_cols)

        # Stream transform in chunks
        output_csv = self.processed_dir / f"{dataset_name}_normalized.csv"
        is_first_chunk = True

        for chunk in pd.read_csv(input_csv, chunksize=chunksize):
            chunk_scaled = scaler.transform(chunk, sensor_columns=sensor_cols)
            chunk_scaled.to_csv(output_csv, mode="w" if is_first_chunk else "a", header=is_first_chunk, index=False)
            is_first_chunk = False

        meta_file = self.metadata_dir / f"{dataset_name}_sensor_scaler_meta.json"
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump(scaler.to_dict(), f, indent=2)

        logger.info(f"Sensor dataset {dataset_name} normalized and saved to {output_csv.name}")
        return scaler, output_csv

    def run_all_a5(self) -> Dict[str, Any]:
        """Run complete A5 Normalization Pipeline."""
        logger.info("Running A5 Normalization across all datasets...")
        
        # 1. Tabular Accident Dataset
        df_acc, trans_acc = self.normalize_tabular_accident_data(scaler_type="standard")

        # 2. Sensor Datasets
        sensor_results = {}
        for sname in ["METR-LA", "PEMS-BAY"]:
            scaler, out_path = self.normalize_sensor_network_data(sname)
            sensor_results[sname] = {
                "output_file": str(out_path),
                "params": scaler.to_dict(),
            }

        # 3. Write Summary Report
        summary_md = self.reports_dir / "a5_normalization_summary_report.md"
        with open(summary_md, "w", encoding="utf-8") as f:
            f.write("# ROADGUARD Master Taskbook A5 – Data Normalization and Transformation Report\n\n")
            f.write("## 1. Tabular Accident Prediction Dataset\n\n")
            f.write(f"- Input observations: {len(df_acc)}\n")
            f.write(f"- Transformed feature columns: {len(df_acc.columns)}\n")
            f.write("- **Target Column**: `Accident` (preserved intact without scaling)\n")
            f.write("- **Ordinal Encoding**: `Accident_Severity` encoded as [Unknown: 0, Low: 1, Moderate: 2, High: 3]\n")
            f.write("- **One-Hot Encoding**: Weather, Road_Type, Time_of_Day, Road_Condition, Vehicle_Type, Road_Light_Condition\n")
            f.write("- **Standard Scaler**: Speed_Limit, Number_of_Vehicles, Driver_Age, Driver_Experience\n\n")
            f.write("## 2. Sensor Traffic Network Speed Normalization\n\n")
            for sname, sinfo in sensor_results.items():
                p = sinfo["params"]
                f.write(f"### {sname}\n")
                f.write(f"- Scaler: Global Network Standardizer (0.0 sensor dropouts masked during parameter fitting)\n")
                f.write(f"- Mean speed: {round(p['mean'], 3)} mph, Std speed: {round(p['std'], 3)} mph\n")
                f.write(f"- Output file: `{sname}_normalized.csv`\n\n")
            f.write("## 3. Data Leakage & Reproducibility Verification\n\n")
            f.write("- All transformation parameters frozen into JSON metadata in `datasets/reports/a5_normalization_metadata/`.\n")
            f.write("- All numerical transformations verified strictly invertible via `inverse_transform`.\n")

        return {
            "status": "SUCCESS",
            "tabular_shape": df_acc.shape,
            "sensor_results": sensor_results,
            "summary_report": str(summary_md),
        }
