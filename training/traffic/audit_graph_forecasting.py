"""Run A21 graph-readiness audit and generate graph_forecasting_report.md."""

from dataclasses import asdict
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.app.ml.traffic.forecasting_config import ForecastingConfig
from backend.app.ml.traffic.graph_readiness import (
    ARCHITECTURE_COMPARISON,
    DEFAULT_ROAD_NETWORK_DIR,
    DEFAULT_SENSOR_INVENTORY_PATH,
    SELECTED_ARCHITECTURE,
    GraphReadinessAuditResult,
    audit_graph_forecasting_readiness,
)

logger = logging.getLogger("roadguard.training.audit_graph_forecasting")


def _write_graph_forecasting_report(
    audit: GraphReadinessAuditResult,
    out_path: Path,
    generated_at: str,
) -> Path:
    lines: List[str] = [
        "# ROADGUARD A21 — Graph-Based Traffic Forecasting Report",
        "",
        f"Generated At (UTC): `{generated_at}`",
        "",
        f"## 1. Graph Readiness & Implementation Status: **{audit.status}**",
        "",
        "| Readiness Check | Status |",
        "|---|---|",
    ]
    for check_name, passed in audit.checks.items():
        lines.append(f"| `{check_name}` | {'PASS' if passed else 'BLOCKED / MISSING'} |")

    lines.extend(["", "### Verified Sensor Alignment Status", ""])
    if audit.sensor_summary:
        lines.extend(
            [
                f"- **Total Inventoried Sensors:** {audit.sensor_summary.get('total_sensors', 0)} (`{audit.sensor_summary.get('by_dataset', {})}`)",
                f"- **Sensors with GPS Coordinates (`latitude`/`longitude`):** {audit.sensor_summary.get('sensors_with_coordinates', 0)}",
                f"- **Sensors with `road_id`:** {audit.sensor_summary.get('sensors_with_road_id', 0)}",
                f"- **Sensors with `graph_edge_id`:** {audit.sensor_summary.get('sensors_with_graph_edge_id', 0)}",
            ]
        )

    lines.extend(["", "### Blocking Reasons", ""])
    if audit.blocking_reasons:
        for reason in audit.blocking_reasons:
            lines.append(f"- {reason}")
    else:
        lines.append("- None")

    lines.extend(
        [
            "",
            "## 2. Architecture Comparison (DCRNN vs. STGCN vs. Graph WaveNet)",
            "",
            "| Architecture | Data Requirements | Graph Requirements | Computational Cost | Complexity | ROADGUARD Compatibility |",
            "|---|---|---|---|---|---|",
        ]
    )
    for row in ARCHITECTURE_COMPARISON:
        lines.append(
            f"| **{row['architecture']}** | {row['data_requirements']} | {row['graph_requirements']} | "
            f"{row['computational_cost']} | {row['implementation_complexity']} | {row['roadguard_compatibility']} |"
        )

    lines.extend(
        [
            "",
            f"## 3. Selected Architecture: **{SELECTED_ARCHITECTURE['name']}**",
            "",
            f"- **Reasoning:** {SELECTED_ARCHITECTURE['reason']}",
            f"- **Training Execution Status:** **NOT EXECUTED (BLOCKED)** — Per A21 rules, no fake graph or artificial sensor-to-road mapping was generated. "
            "Model training is deferred until real sensor GPS coordinates and A14/A15 road-network artifacts are supplied.",
            "",
            "## 4. Limitations & Missing Dependencies",
            "1. **Missing Sensor Coordinates:** `METR-LA.csv` (207 sensors) and `PEMS-BAY.csv` (325 sensors) lack GPS location metadata in `datasets/raw/` (`0 / 532` sensors geocoded).",
            "2. **Unconstructed Regional Road Graphs:** `datasets/processed/road_network/` has not been populated via live OSMnx extraction (`osmnx`, `geopandas`, and `shapely` are declared in `pyproject.toml`, awaiting environment sync and Overpass API access).",
            "3. **Next Action to Unblock A21:** Provide sensor coordinate files (`graph_sensor_locations.csv` / PEMS-BAY sensor metadata), run `python -m backend.app.ml.traffic.pipeline` for Los Angeles and Bay Area, verify `sensor_road_mapping.csv`, and then train **Graph WaveNet** on aligned `(T, N_roads, F)` tensors.",
        ]
    )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def run_graph_readiness_audit(
    road_network_dir: Path = DEFAULT_ROAD_NETWORK_DIR,
    sensor_inventory_path: Path = DEFAULT_SENSOR_INVENTORY_PATH,
    reports_dir: Optional[Path] = None,
    region_subdir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run A21 graph readiness audit and write JSON + Markdown reports."""
    out_reports = Path(reports_dir) if reports_dir is not None else ForecastingConfig().reports_dir
    out_reports.mkdir(parents=True, exist_ok=True)

    audit = audit_graph_forecasting_readiness(
        road_network_dir=road_network_dir,
        sensor_inventory_path=sensor_inventory_path,
        region_subdir=region_subdir,
    )
    generated_at = datetime.now(timezone.utc).isoformat()
    payload: Dict[str, Any] = {
        "generated_at_utc": generated_at,
        "audit": asdict(audit),
        "architecture_comparison": ARCHITECTURE_COMPARISON,
        "selected_architecture": SELECTED_ARCHITECTURE,
    }

    json_path = out_reports / "graph_readiness_audit.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_path = _write_graph_forecasting_report(
        audit=audit,
        out_path=out_reports / "graph_forecasting_report.md",
        generated_at=generated_at,
    )
    return {
        "graph_readiness_audit_json": str(json_path),
        "graph_forecasting_report_md": str(md_path),
        "payload": payload,
    }


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    res = run_graph_readiness_audit()
    print(json.dumps(res["payload"], indent=2))
