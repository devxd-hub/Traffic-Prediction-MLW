"""Prepare A17 chronological forecasting splits and scaler metadata for METR-LA and PEMS-BAY."""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

from backend.app.ml.traffic.forecasting_config import ForecastingConfig
from backend.app.ml.traffic.forecasting_data import prepare_forecasting_dataset

logger = logging.getLogger("roadguard.training.prepare_data")


def write_forecasting_objective_report(
    config: ForecastingConfig,
    prepared_summaries: Dict[str, Dict[str, Any]],
) -> Path:
    """Write `reports/traffic_forecasting/forecasting_objective.md` covering all A17 definitions."""
    config.reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = config.reports_dir / "forecasting_objective.md"

    lines: List[str] = [
        "# ROADGUARD A17 — Traffic Forecasting Objective",
        "",
        "## 1. Prediction Target & Units",
        f"- **Target Variable:** `{config.target_column}` (`float32`, unit: `{config.target_unit}`)",
        "- **Excluded Unavailable Targets:** `traffic_volume` and `traffic_flow` are **not** present in `METR-LA.csv` or `PEMS-BAY.csv` and are excluded rather than fabricated.",
        f"- **Prediction Unit:** `{config.prediction_unit}` — `(dataset_id, sensor_id)` independently per dataset (no cross-dataset sensor merging).",
        "",
        "## 2. Temporal Configuration",
        f"- **Sampling Frequency:** `5 minutes` (`300s`) for both `metr_la` and `pems_bay` (with 1 DST jump on `2017-03-12` in `pems_bay` handled via exact timestamp lookup).",
        f"- **Historical Input Window:** `{config.history_window_steps}` steps (`60 minutes`, `[t - 11 .. t]`).",
        f"- **Forecasting Horizons:** `{', '.join(f'{h} min ({h // 5} steps)' for h in config.horizons_minutes)}`.",
        "",
        "## 3. Input Features (Strictly Leakage-Free, `<= t`)",
        f"- {', '.join(f'`{feat}`' for feat in config.input_features)}",
        "",
        "## 4. Missing-Data Policy",
        "- `traffic_speed == 0.0` (loop-detector dropouts) and `NaN` targets are **excluded from evaluation metrics** (`y_true > 0.0`).",
        "- Train-only Z-score scalers mask `0.0` and `NaN` values on speed/lag/rolling features so sensor dropouts do not skew mean/std.",
        "- Persistence baseline carries forward the latest valid positive speed within the 60-minute history window when origin `speed[t] == 0.0`.",
        "",
        "## 5. Chronological Split Policy (70% / 10% / 20%)",
        "- Strictly chronological by unique timestamp (no random shuffling, no cross-split overlap).",
        "",
        "| Dataset | Sensors | Total Timestamps | Train Period | Validation Period | Test Period |",
        "|---|---:|---:|---|---|---|",
    ]

    for ds_id, info in prepared_summaries.items():
        sp = info["splits"]
        lines.append(
            f"| `{ds_id}` ({info['source_dataset']}) | {info['num_sensors']} | {info['total_timestamps']:,} | "
            f"{sp['train']['start']} to {sp['train']['end']} ({sp['train']['rows']:,} steps) | "
            f"{sp['val']['start']} to {sp['val']['end']} ({sp['val']['rows']:,} steps) | "
            f"{sp['test']['start']} to {sp['test']['end']} ({sp['test']['rows']:,} steps) |"
        )

    lines.extend(
        [
            "",
            "## 6. Evaluation Metrics",
            "- **MAE** (`mph`): Mean Absolute Error over valid positive targets (`y_true > 0`).",
            "- **RMSE** (`mph`): Root Mean Squared Error over valid positive targets.",
            "- **MAPE** (`%`): Computed strictly on positive targets (`y_true > 0`), avoiding zero division.",
            "- **sMAPE** (`%`): Symmetric Mean Absolute Percentage Error (zero-safe alternative).",
        ]
    )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def run_prepare_data(config: ForecastingConfig | None = None) -> Dict[str, Any]:
    """Prepare chronological splits and scaler metadata for all configured datasets."""
    cfg = config or ForecastingConfig()
    prepared_summaries: Dict[str, Dict[str, Any]] = {}
    outputs: Dict[str, Any] = {}

    for dataset_id in cfg.dataset_specs:
        res = prepare_forecasting_dataset(dataset_id=dataset_id, config=cfg, save_outputs=True)
        prepared_summaries[dataset_id] = res["split_info"]
        outputs[dataset_id] = {k: str(v) for k, v in res["output_paths"].items()}

    objective_md = write_forecasting_objective_report(cfg, prepared_summaries)
    return {
        "objective_report": str(objective_md),
        "datasets": prepared_summaries,
        "outputs": outputs,
    }


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    summary = run_prepare_data()
    print(json.dumps(summary, indent=2))
