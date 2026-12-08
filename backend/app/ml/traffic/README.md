# ROADGUARD A.4 — Road Network and Graph Preparation (`backend/app/ml/traffic/`)

## 1. Architecture Overview
The A.4 package constructs, indexes, links, and validates road-network graphs for ROADGUARD's traffic forecasting and graph machine learning components:

- **A14 (`build_network.py`)**: Acquires OSM road networks via OSMnx (`place`, `bbox`, `polygon` modes) with deterministic caching, builds a directed `networkx.MultiDiGraph`, extracts road segments and intersections, and saves serialized graph/GeoJSON/CSV/metadata artifacts.
- **A15 (`adjacency.py`, `sensor_mapping.py`)**: Builds canonical `0..S-1` road-segment ordering, topological directed/undirected line-graph adjacency (`road_adjacency_matrix.npz`, `road_edge_index.npy`), component analysis, and optional sensor-to-road snapping.
- **A16 (`validate_graph.py`, `quality_report.py`)**: Validates entities, connectivity, directionality, adjacency, geometry/CRS, sensor mappings, and ML compatibility, producing `graph_quality_report.json` and `graph_quality_report.md` with explicit `PASS` / `WARNING` / `FAIL` status.
- **Orchestrator (`pipeline.py`)**: Executes `A14 -> A15 -> A16` sequentially with stage-level error isolation, validation-only mode, and CLI execution.

---

## 2. Installation Requirements
Dependencies are declared in `pyproject.toml`:
- `osmnx>=2.0.0` (required for live OpenStreetMap extraction)
- `networkx>=3.4`
- `geopandas>=1.0.0`
- `shapely>=2.0.0` (required for polygon WKT extraction)
- `scipy>=1.14.0`
- `numpy>=2.1.0`
- `pandas>=2.2.3`

---

## 3. Configuration (`config.py`)
`TrafficGraphConfig` supports:
- `region_name`, `extraction_mode` (`"place"`, `"bbox"`, `"polygon"`), `bounds` (`GeoBounds`), `place_query`, `polygon_wkt`
- `network_type` (`"drive"`, `"drive_service"`, `"walk"`, `"bike"`, `"all"`, `"all_private"`)
- `included_road_types` & `excluded_road_types` (non-overlapping validation enforced)
- `crs` (`"EPSG:4326"`), `projected_crs` (`"EPSG:3857"`), `snapping_tolerance_m`
- `cache_dir` (`datasets/cache/road_network`), `output_dir` (`datasets/processed/road_network`)
- `AdjacencyConfig` (`mode`, `directed`, `include_self_loops`, `distance_threshold_m`, `sigma_m`, `min_weight`)
- `SensorMappingConfig` (`max_snap_distance_m`, `prefer_same_direction`, `allow_unmatched_sensors`, `sensor_id_column`)

---

## 4. Graph Representation & Directionality
- **Graph Type:** Directed `networkx.MultiDiGraph` (`primal_multidigraph`).
- **Nodes:** Intersections and road-segment endpoints keyed by `node_id` (`osm_node:<id>` or coordinate hash).
- **Edges:** Directed road segments `(u_node_id, v_node_id, key)` carrying `edge_id` (`road_id`), `canonical_segment_idx`, `osm_way_id`, `highway`, `length_m`, `oneway`, `maxspeed_kph`, `lanes`, `name`, `bridge`, `tunnel`, `access`, `junction`, `source`, `geometry_wkt`.
- **Directionality:**
  - `oneway=True` -> single directed edge `u -> v` (or `v -> u` when `oneway="-1"`).
  - `oneway=False` -> both `u -> v` and `v -> u` directed edges.
  - Parallel edges keep distinct `key` and `edge_id` values.
  - Unavailable source attributes remain `None` (never fabricated).

---

## 5. Adjacency Definitions (`adjacency.py`)
- **Topological Line-Graph Adjacency (Primary):** Segment $i$ is adjacent to segment $j$ ($i \to j$) when segment $i$'s end node equals segment $j$'s start node (`seg_i.v_node_id == seg_j.u_node_id`).
- **Grade Separation:** Overpasses/tunnels without shared OSM junction nodes are never connected by proximity.
- **`road_edge_index.npy` Convention:** `int64` array of shape `(2, E_adj)` storing `[source_indices, destination_indices]` matching `road_segment_index.csv`.
- **Self-Loops:** Disabled by default (`include_self_loops=False`).

---

## 6. Pipeline Execution (`pipeline.py`)
Run from repository root:
```bash
# Bounding-box extraction
python -m backend.app.ml.traffic.pipeline --region-name la_corridor --bbox 34.00 34.10 -118.30 -118.20

# Place extraction with sensor CSV
python -m backend.app.ml.traffic.pipeline --region-name bengaluru --place "Bengaluru, India" --sensors-csv path/to/sensors.csv

# Forced cache refresh
python -m backend.app.ml.traffic.pipeline --config path/to/config.json --force-refresh

# Validation-only execution on existing artifacts
python -m backend.app.ml.traffic.pipeline --validate-only --region-name la_corridor --output-dir datasets/processed/road_network/la_corridor
```

---

## 7. Output Artifacts (`datasets/processed/road_network/<region>/`)
- A14: `road_graph.graphml`, `road_nodes.geojson`, `road_segments.geojson`, `road_segments.csv`, `intersections.csv`, `graph_metadata.json`
- A15: `road_adjacency_matrix.npz`, `road_edge_index.npy`, `road_edge_attributes.csv`, `road_segment_index.csv`, `road_connectivity.json`, `sensor_road_mapping.csv` (when sensor coordinates provided)
- A16: `reports/graph_quality_report.json`, `reports/graph_quality_report.md`

---

## 8. Sensor Mapping & Known Limitations
- **Sensor Coordinates Absent in Repo:** `METR-LA.csv` and `PEMS-BAY.csv` contain speed matrices without sensor GPS coordinates (`datasets/processed/harmonized/sensor_metadata_inventory.csv` has `latitude=None, longitude=None`). `load_sensor_metadata` safely skips snapping with a warning instead of fabricating coordinates, and A16 reports `WARNING` rather than `FAIL`.
- **OSM Turn Restrictions:** OSM `turn_restriction` relations are not parsed separately from standard `oneway` / `access` edge attributes.
- **Offline Sandbox Environment:** `osmnx`, `geopandas`, and `shapely` are declared in `pyproject.toml`, while offline unit tests mock `osmnx` extraction.
