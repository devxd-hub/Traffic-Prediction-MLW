"""ROADGUARD Normalization and Transformation Module (A5).

Handles:
- Robust numerical scaling (Z-score StandardScaler, Min-Max, and RobustScaler).
- Categorical encoding (deterministic Ordinal and One-Hot encoding).
- Scale metadata tracking to ensure invertible and reproducible transformations without data leakage.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd


@dataclass
class ScalerMetadata:
    """Stores scaling parameters for reproducibility and inverse transforms."""
    feature_name: str
    scaler_type: str  # 'standard', 'minmax', 'robust'
    params: Dict[str, float]  # e.g., {'mean': ..., 'std': ...} or {'min': ..., 'max': ...}


@dataclass
class NormalizationResult:
    """Container for normalized dataframe and scaler metadata."""
    transformed_df: pd.DataFrame
    scaler_metadata: Dict[str, ScalerMetadata]
    encoded_categories: Dict[str, List[str]]

    def save_metadata(self, filepath: Union[str, Path]) -> None:
        """Serialize metadata to JSON."""
        data = {
            "scalers": {
                k: {"scaler_type": v.scaler_type, "params": v.params}
                for k, v in self.scaler_metadata.items()
            },
            "encoded_categories": self.encoded_categories,
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)


class RoadguardTransformer:
    """Deterministic Transformer for tabular and sensor data."""

    def __init__(self, scaler_type: str = "standard"):
        if scaler_type not in ("standard", "minmax", "robust"):
            raise ValueError(f"Unsupported scaler_type '{scaler_type}'. Choose from 'standard', 'minmax', 'robust'.")
        self.scaler_type = scaler_type
        self.scalers: Dict[str, ScalerMetadata] = {}
        self.category_maps: Dict[str, List[str]] = {}

    def fit_transform_numeric(
        self,
        df: pd.DataFrame,
        numeric_columns: List[str],
    ) -> Tuple[pd.DataFrame, Dict[str, ScalerMetadata]]:
        """Fit scaler parameters on training data and transform columns without leakage."""
        df_out = df.copy()
        metadata: Dict[str, ScalerMetadata] = {}

        for col in numeric_columns:
            if col not in df_out.columns:
                continue
            series = df_out[col].dropna()
            if len(series) == 0:
                continue

            if self.scaler_type == "standard":
                mean_val = float(series.mean())
                std_val = float(series.std(ddof=0))
                if std_val == 0.0 or np.isnan(std_val):
                    std_val = 1.0  # Avoid division by zero for constant features
                df_out[col] = (df_out[col] - mean_val) / std_val
                meta = ScalerMetadata(
                    feature_name=col,
                    scaler_type="standard",
                    params={"mean": mean_val, "std": std_val},
                )
            elif self.scaler_type == "minmax":
                min_val = float(series.min())
                max_val = float(series.max())
                denom = max_val - min_val if max_val != min_val else 1.0
                df_out[col] = (df_out[col] - min_val) / denom
                meta = ScalerMetadata(
                    feature_name=col,
                    scaler_type="minmax",
                    params={"min": min_val, "max": max_val},
                )
            elif self.scaler_type == "robust":
                q25 = float(series.quantile(0.25))
                median_val = float(series.median())
                q75 = float(series.quantile(0.75))
                iqr = q75 - q25 if q75 != q25 else 1.0
                df_out[col] = (df_out[col] - median_val) / iqr
                meta = ScalerMetadata(
                    feature_name=col,
                    scaler_type="robust",
                    params={"median": median_val, "q25": q25, "q75": q75, "iqr": iqr},
                )

            metadata[col] = meta
            self.scalers[col] = meta

        return df_out, metadata

    def transform_numeric(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Transform columns using previously fitted scaler parameters."""
        df_out = df.copy()
        for col, meta in self.scalers.items():
            if col not in df_out.columns:
                continue
            if meta.scaler_type == "standard":
                mean_val = meta.params["mean"]
                std_val = meta.params["std"]
                df_out[col] = (df_out[col] - mean_val) / std_val
            elif meta.scaler_type == "minmax":
                min_val = meta.params["min"]
                max_val = meta.params["max"]
                denom = max_val - min_val if max_val != min_val else 1.0
                df_out[col] = (df_out[col] - min_val) / denom
            elif meta.scaler_type == "robust":
                median_val = meta.params["median"]
                iqr = meta.params["iqr"]
                df_out[col] = (df_out[col] - median_val) / iqr
        return df_out

    def encode_categoricals(
        self,
        df: pd.DataFrame,
        categorical_columns: List[str],
        encoding: str = "onehot",
    ) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
        """Encode categorical features deterministically."""
        df_out = df.copy()
        cat_metadata: Dict[str, List[str]] = {}

        if encoding == "onehot":
            for col in categorical_columns:
                if col not in df_out.columns:
                    continue
                # Get unique sorted non-null categories
                categories = sorted([str(x) for x in df_out[col].dropna().unique()])
                cat_metadata[col] = categories
                for cat in categories:
                    new_col = f"{col}_{cat}"
                    df_out[new_col] = (df_out[col].astype(str) == cat).astype(int)
                df_out = df_out.drop(columns=[col])
        elif encoding == "ordinal":
            for col in categorical_columns:
                if col not in df_out.columns:
                    continue
                categories = sorted([str(x) for x in df_out[col].dropna().unique()])
                mapping = {cat: i for i, cat in enumerate(categories)}
                cat_metadata[col] = categories
                df_out[f"{col}_code"] = df_out[col].astype(str).map(mapping).fillna(-1).astype(int)

        self.category_maps = cat_metadata
        return df_out, cat_metadata
