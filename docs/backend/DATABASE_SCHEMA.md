# ROADGUARD — Database Schema & Geospatial Design (`C6–C7`, `C10`)

**ORM Models:** [`backend/app/models/`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/models/__init__.py)  
**Initial Migration:** [`20261208_0001_initial_roadguard_schema.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/alembic/versions/20261208_0001_initial_roadguard_schema.py)  
**Spatial Services:** [`backend/app/services/geo/spatial.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/services/geo/spatial.py)

---

## 1. Geospatial & Coordinate Reference Standard (`C6`)

- **Single Canonical SRID:** **`EPSG:4326` (`SRID 4326` — WGS84)** across every spatial table (`srid = 4326` enforced by `CHECK` constraint), matching Group A ([`backend/app/ml/traffic/utils/geo.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/ml/traffic/utils/geo.py)). Never mix coordinate systems (e.g., `EPSG:3857`) inside stored columns.
- **Coordinate Conventions:**
  - `latitude` in `[-90.0, 90.0]`, `longitude` in `[-180.0, 180.0]` (`CHECK` constraints + `validate_wgs84_point()`).
  - WKT `LINESTRING` strings follow standard `(lon lat)` vertex order; internal point-to-segment distance calculations convert explicitly to `(lat, lon)`.
- **Geometry Types & Spatial Indexing (PostgreSQL + PostGIS):**
  - `road_segments`: `geom geometry(LineString, 4326)` + `centroid_geog geography(Point, 4326)` indexed via **`GIST`** (`idx_road_segments_geom_gist`, `idx_road_segments_centroid_gist`) alongside B-tree bbox (`min_lat`, `max_lat`, `min_lon`, `max_lon`).
  - `traffic_observations` & `accident_records`: `point_geog geography(Point, 4326)` indexed via **`GIST`** (`idx_traffic_obs_point_gist`, `idx_accident_records_point_gist`).
- **Distance Calculations:** Spheroidal `ST_Distance(..., ::geography)` / `ST_DWithin` in meters on PostGIS; great-circle `haversine_distance_m()` + perpendicular segment projection on local non-PostGIS test engines.

---

## 2. Relational Schema (`14` Entities — `C7`)

| Table | Primary Key | Key Relationships & Uniqueness | Group A / Group B Contract Alignment |
|---|---|---|---|
| `users` | `user_id` | Unique `email` (`ix_users_email`) | Auth/analyst accounts for Group C API |
| `road_segments` | `road_id` | BBox + Centroid + PostGIS `GIST` indexes; `CHECK srid=4326` | Preserves Group A `road_id` & WKT `LINESTRING` |
| `road_connections` | `connection_id` | FKs `source_road_id`, `target_road_id`; Unique `(source, target)`; `source <> target` | Mirrors A15 directed adjacency graph |
| `traffic_observations` | `observation_id` | Nullable FK `road_id -> road_segments` (`SET NULL`); index `(dataset_id, sensor_id, observed_at_utc)` | Preserves nullable `road_id` (`0/532` sensors geocoded) |
| `weather_observations` | `weather_id` | Nullable FK `road_id -> road_segments` (`SET NULL`) | Prepared schema (`get_weather_conditions` currently `UNAVAILABLE`) |
| `accident_records` | `accident_id` | Unique `source_record_key`; nullable FK `road_id` & nullable `latitude`/`longitude` | Supports MoRTH city/state macro CSVs & future GPS crashes |
| `model_versions` | `model_version_id` | Unique `(model_name, model_version)` | Mirrors A37/A38 registry & `calibration_status` |
| `predictions` | `prediction_id` | FK `model_version_id` (`RESTRICT`); nullable FK `road_id` | Tracks `is_hypothetical` cleanly (B35–B36) |
| `anomaly_events` | `event_id` | FK `model_version_id` (`RESTRICT`); nullable FK `road_id` | Defaults `is_confirmed_incident = False` (`A32` parity) |
| `explanations` | `explanation_id` | Optional FKs `prediction_id`, `anomaly_event_id` (`CASCADE`) | Stores JSON SHAP attributions with `is_causal = False` (`A36`) |
| `knowledge_documents` | `doc_id` | Unique `sha256` | Mirrors `documents_metadata.json` (`B7`) & Qdrant collection |
| `ai_conversations` | `conversation_id` | Nullable FK `user_id` (`SET NULL`) | Persistent backend for `SessionContextStore` (`B32`) |
| `ai_messages` | `message_id` | FK `conversation_id` (`CASCADE`) | Stores prompts, answers, citations JSON & validation status |
| `tool_logs` | `log_id` | FKs `conversation_id` (`CASCADE`), `message_id` (`SET NULL`) | Audits every Group B tool call (`OK` / `UNAVAILABLE` / `ERROR`) |

---

## 3. Principled Road-Association Policy (`C10`)
[`associate_observation_to_road`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/services/geo/spatial.py) enforces [`RoadMatchingPolicy`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/services/geo/spatial.py) rather than blindly snapping to the closest geometry:
- **`max_snap_distance_m = 50.0`:** Points farther than `50 m` from any segment return `TOO_FAR_UNMAPPED` (`matched_road_id=None`).
- **`min_separation_margin_m = 10.0`:** If the second-nearest road lies within `10 m` of the nearest candidate (e.g., dense parallel frontage/service roads or intersections), association returns `AMBIGUOUS_TIE_REJECTED` (`matched_road_id=None`).
- **`require_highway_class_match` (optional):** Constrains matching to matching road class hints cleanly.
