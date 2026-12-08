"""Traffic sensor-to-road-segment mapping and observation alignment (A15).

Sensor identifiers (`sensor_id`) are external traffic observation IDs and are
never assumed to equal road-segment identifiers (`road_id` / `edge_id`).
"""

import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import networkx as nx
import pandas as pd

from .adjacency import build_canonical_segment_index
from .config import TrafficGraphConfig
from .schemas import RoadEdgeRecord, SensorMappingRecord
from .utils.geo import EARTH_RADIUS_M, is_valid_wgs84, parse_wkt_linestring_coords
from .utils.ids import normalize_sensor_id
from .utils.io import ensure_dir, save_csv

logger = logging.getLogger("roadguard.traffic.sensor_mapping")


def _point_to_segment_distance_m(
    lat: float,
    lon: float,
    coords_lon_lat: Sequence[Tuple[float, float]],
) -> float:
    """Compute minimum Euclidean distance in meters in a local tangent plane from point to polyline."""
    cos_lat = math.cos(math.radians(lat))

    def to_local_xy(pt_lon: float, pt_lat: float) -> Tuple[float, float]:
        dx = math.radians(pt_lon - lon) * EARTH_RADIUS_M * cos_lat
        dy = math.radians(pt_lat - lat) * EARTH_RADIUS_M
        return dx, dy

    min_dist = float("inf")
    for (lon1, lat1), (lon2, lat2) in zip(coords_lon_lat[:-1], coords_lon_lat[1:]):
        x1, y1 = to_local_xy(lon1, lat1)
        x2, y2 = to_local_xy(lon2, lat2)
        vx = x2 - x1
        vy = y2 - y1
        seg_len_sq = vx * vx + vy * vy
        if seg_len_sq <= 1e-12:
            dist = math.hypot(x1, y1)
        else:
            t = max(0.0, min(1.0, -(x1 * vx + y1 * vy) / seg_len_sq))
            proj_x = x1 + t * vx
            proj_y = y1 + t * vy
            dist = math.hypot(proj_x, proj_y)
        if dist < min_dist:
            min_dist = dist
    return min_dist


def _segment_polyline_coords(
    graph: nx.MultiDiGraph,
    seg: RoadEdgeRecord,
) -> List[Tuple[float, float]]:
    if seg.geometry_wkt:
        try:
            return parse_wkt_linestring_coords(seg.geometry_wkt)
        except ValueError:
            pass
    u_attrs = graph.nodes[seg.u_node_id]
    v_attrs = graph.nodes[seg.v_node_id]
    return [
        (float(u_attrs["x"]), float(u_attrs["y"])),
        (float(v_attrs["x"]), float(v_attrs["y"])),
    ]


def _resolve_coord_columns(df: pd.DataFrame) -> Tuple[str, str]:
    lat_col = next((c for c in ("latitude", "lat") if c in df.columns), None)
    lon_col = next((c for c in ("longitude", "lon", "lng") if c in df.columns), None)
    if lat_col is None or lon_col is None:
        raise ValueError(
            "sensors_df must include latitude/longitude columns ('latitude'/'lat' and 'longitude'/'lon')."
        )
    return lat_col, lon_col


def map_sensors_to_road_network(
    graph: nx.MultiDiGraph,
    sensors_df: pd.DataFrame,
    config: TrafficGraphConfig,
) -> List[SensorMappingRecord]:
    """Snap traffic sensor locations onto canonical road segments within max_snap_distance_m."""
    if not isinstance(graph, nx.MultiDiGraph):
        raise TypeError(f"Expected nx.MultiDiGraph, got {type(graph).__name__}.")
    if not isinstance(sensors_df, pd.DataFrame):
        raise TypeError(f"Expected pd.DataFrame, got {type(sensors_df).__name__}.")

    id_col = config.sensor_mapping.sensor_id_column
    if id_col not in sensors_df.columns:
        raise ValueError(f"Sensor ID column '{id_col}' not found in sensors_df.")
    lat_col, lon_col = _resolve_coord_columns(sensors_df)

    segments, edge_to_idx, _ = build_canonical_segment_index(graph)
    polylines = [_segment_polyline_coords(graph, seg) for seg in segments]

    mappings: List[SensorMappingRecord] = []
    seen_sensors: set[str] = set()

    for _, row in sensors_df.iterrows():
        sensor_id = normalize_sensor_id(row[id_col])
        if sensor_id in seen_sensors:
            raise ValueError(f"Duplicate sensor_id '{sensor_id}' in sensors_df.")
        seen_sensors.add(sensor_id)

        lat = float(row[lat_col])
        lon = float(row[lon_col])
        if not is_valid_wgs84(lat, lon):
            raise ValueError(f"Sensor '{sensor_id}' has invalid WGS84 coordinates ({lat}, {lon}).")

        best_seg: Optional[RoadEdgeRecord] = None
        best_dist_m = float("inf")
        for seg, coords in zip(segments, polylines):
            dist_m = _point_to_segment_distance_m(lat, lon, coords)
            if dist_m < best_dist_m:
                best_dist_m = dist_m
                best_seg = seg

        max_dist = config.sensor_mapping.max_snap_distance_m
        if best_seg is not None and best_dist_m <= max_dist:
            mappings.append(
                SensorMappingRecord(
                    sensor_id=sensor_id,
                    edge_id=best_seg.edge_id,
                    canonical_segment_idx=edge_to_idx[best_seg.edge_id],
                    snap_distance_m=round(best_dist_m, 3),
                    sensor_lat=lat,
                    sensor_lon=lon,
                    matched=True,
                )
            )
        else:
            if not config.sensor_mapping.allow_unmatched_sensors:
                raise ValueError(
                    f"Sensor '{sensor_id}' could not snap within {max_dist} m "
                    f"(nearest distance: {best_dist_m:.2f} m)."
                )
            mappings.append(
                SensorMappingRecord(
                    sensor_id=sensor_id,
                    edge_id=None,
                    canonical_segment_idx=None,
                    snap_distance_m=round(best_dist_m, 3) if math.isfinite(best_dist_m) else None,
                    sensor_lat=lat,
                    sensor_lon=lon,
                    matched=False,
                    match_note=f"No road segment within {max_dist} m.",
                )
            )

    logger.info(
        "Mapped %d sensors (%d matched, %d unmatched) for region='%s'",
        len(mappings),
        sum(1 for m in mappings if m.matched),
        sum(1 for m in mappings if not m.matched),
        config.region_name,
    )
    return mappings


def align_observations_to_road_segments(
    observations_df: pd.DataFrame,
    mappings: Sequence[SensorMappingRecord],
    timestamp_column: str = "timestamp",
) -> pd.DataFrame:
    """Project wide sensor observation DataFrame onto matched road_id columns.

    If multiple sensors map to the same road segment, their observations are
    averaged row-wise. Unmatched sensors are excluded cleanly.
    """
    if not isinstance(observations_df, pd.DataFrame):
        raise TypeError(f"Expected pd.DataFrame, got {type(observations_df).__name__}.")

    road_to_sensors: Dict[str, List[str]] = {}
    for rec in mappings:
        if rec.matched and rec.edge_id and rec.sensor_id in observations_df.columns:
            road_to_sensors.setdefault(rec.edge_id, []).append(rec.sensor_id)

    aligned_cols: Dict[str, pd.Series] = {}
    if timestamp_column in observations_df.columns:
        aligned_cols[timestamp_column] = observations_df[timestamp_column]

    for road_id in sorted(road_to_sensors.keys()):
        sensor_cols = road_to_sensors[road_id]
        if len(sensor_cols) == 1:
            aligned_cols[road_id] = observations_df[sensor_cols[0]]
        else:
            aligned_cols[road_id] = observations_df[sensor_cols].mean(axis=1)

    return pd.DataFrame(aligned_cols, index=observations_df.index)


def save_sensor_mappings(
    mappings: Sequence[SensorMappingRecord],
    output_dir: Path,
) -> Path:
    """Persist sensor-to-road mappings to sensor_road_mapping.csv."""
    target_dir = ensure_dir(Path(output_dir))
    columns = [
        "sensor_id",
        "road_id",
        "canonical_segment_idx",
        "snap_distance_m",
        "sensor_lat",
        "sensor_lon",
        "matched",
        "match_note",
    ]
    rows = [
        {
            "sensor_id": rec.sensor_id,
            "road_id": rec.edge_id,
            "canonical_segment_idx": rec.canonical_segment_idx,
            "snap_distance_m": rec.snap_distance_m,
            "sensor_lat": rec.sensor_lat,
            "sensor_lon": rec.sensor_lon,
            "matched": rec.matched,
            "match_note": rec.match_note,
        }
        for rec in mappings
    ]
    return save_csv(pd.DataFrame(rows, columns=columns), target_dir / "sensor_road_mapping.csv")
