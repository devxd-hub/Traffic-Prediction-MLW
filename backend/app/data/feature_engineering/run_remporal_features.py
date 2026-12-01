from pathlib import Path
import pandas as pd
from backend.app.data.feature_engineering.temporal_features import create_temporal_features

REPO_ROOT = Path(__file__).resolve().parents[4]
RAW_DIR = REPO_ROOT / "datasets" / "raw"
OUT_DIR = REPO_ROOT / "datasets" / "processed" / "temporal_features"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TIMESTAMP_CANDIDATES = ["timestamp", "Timestamp", "date", "Date", "datetime", "Unnamed: 0"]

for csv_path in sorted(RAW_DIR.glob("*.csv")):
    cols = pd.read_csv(csv_path, nrows=0).columns.tolist()
    ts_col = next((c for c in TIMESTAMP_CANDIDATES if c in cols), None)

    if ts_col is None:
        print(f"SKIPPED: {csv_path.name} -> No timestamp column found")
        continue

    df = pd.read_csv(csv_path)
    if ts_col != "timestamp":
        df = df.rename(columns={ts_col: "timestamp"})

    try:
        df_out = create_temporal_features(df)
        out_path = OUT_DIR / f"{csv_path.stem}_temporal.csv"
        df_out.to_csv(out_path, index=False)
        print(f"SAVED: {out_path.name} ({len(df_out)} rows)")
    except ValueError as e:
        print(f"SKIPPED: {csv_path.name} -> {e}")