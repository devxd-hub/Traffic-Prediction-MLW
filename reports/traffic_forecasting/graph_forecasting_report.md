# ROADGUARD A21 — Graph-Based Traffic Forecasting Report

Generated At (UTC): `2026-12-07T10:27:55.784085+00:00`

## 1. Graph Readiness & Implementation Status: **BLOCKED**

| Readiness Check | Status |
|---|---|
| `graph_exists` | BLOCKED / MISSING |
| `graph_validation_passed` | BLOCKED / MISSING |
| `road_ids_stable` | BLOCKED / MISSING |
| `canonical_ordering_verified` | BLOCKED / MISSING |
| `adjacency_dimensions_valid` | BLOCKED / MISSING |
| `edge_index_valid` | BLOCKED / MISSING |
| `sensor_coordinates_available` | BLOCKED / MISSING |
| `sensor_mappings_verified` | BLOCKED / MISSING |
| `temporal_alignment_feasible` | BLOCKED / MISSING |

### Verified Sensor Alignment Status

- **Total Inventoried Sensors:** 532 (`{'pems_bay': 325, 'metr_la': 207}`)
- **Sensors with GPS Coordinates (`latitude`/`longitude`):** 0
- **Sensors with `road_id`:** 0
- **Sensors with `graph_edge_id`:** 0

### Blocking Reasons

- No sensor GPS coordinates (latitude/longitude) exist in sensor_metadata_inventory.csv (0/532 sensors geocoded); METR-LA and PEMS-BAY sensors cannot be snapped to road segments.
- Constructed A14 road graph not found at E:\PROJECTS\ROADGUARD-1\datasets\processed\road_network (live OSMnx road extraction for METR-LA / PEMS-BAY has not been executed).

## 2. Architecture Comparison (DCRNN vs. STGCN vs. Graph WaveNet)

| Architecture | Data Requirements | Graph Requirements | Computational Cost | Complexity | ROADGUARD Compatibility |
|---|---|---|---|---|---|
| **DCRNN (Diffusion Convolutional Recurrent Neural Network)** | Dense (T, N, F) sensor speed series aligned 1:1 with N graph nodes. | Directed weighted graph adjacency (forward & backward random-walk transition matrices). | High on CPU: sequential recurrent steps across sequence length L x graph diffusion. | High (custom DCGRU cells in TensorFlow/Keras). | High topological alignment with A15 directed road_adjacency_matrix.npz once sensors map to road IDs. |
| **STGCN (Spatio-Temporal Graph Convolutional Network)** | Dense (T, N, F) sensor matrix mapped to N graph nodes. | Typically undirected/symmetric normalized Laplacian (requires symmetrizing A15 directed matrix). | Moderate: 1D temporal convolutions + Chebyshev/GCN spatial convolutions. | Moderate. | Partial: undirected assumption discards A15 one-way directional asymmetry unless modified. |
| **Graph WaveNet** | Dense (T, N, F) sensor matrix mapped to N graph nodes. | Directed forward/backward diffusion matrices + optional learned adaptive adjacency. | Low-Moderate: parallelizable dilated causal 1D convolutions (no RNN bottleneck on CPU). | Moderate in TensorFlow/Keras. | Best fit: uses A15 directed adjacency directly while compensating for unmapped/missing road links via adaptive adjacency. |

## 3. Selected Architecture: **Graph WaveNet**

- **Reasoning:** Graph WaveNet preserves ROADGUARD's A15 directed road-network adjacency via bidirectional diffusion transitions, avoids slow sequential RNN unrolling on CPU by using dilated causal temporal convolutions, and introduces a learned adaptive adjacency term that compensates for imperfect/missing real-world road links once sensor GPS coordinates become available.
- **Training Execution Status:** **NOT EXECUTED (BLOCKED)** — Per A21 rules, no fake graph or artificial sensor-to-road mapping was generated. Model training is deferred until real sensor GPS coordinates and A14/A15 road-network artifacts are supplied.

## 4. Limitations & Missing Dependencies
1. **Missing Sensor Coordinates:** `METR-LA.csv` (207 sensors) and `PEMS-BAY.csv` (325 sensors) lack GPS location metadata in `datasets/raw/` (`0 / 532` sensors geocoded).
2. **Unconstructed Regional Road Graphs:** `datasets/processed/road_network/` has not been populated via live OSMnx extraction (`osmnx`, `geopandas`, and `shapely` are declared in `pyproject.toml`, awaiting environment sync and Overpass API access).
3. **Next Action to Unblock A21:** Provide sensor coordinate files (`graph_sensor_locations.csv` / PEMS-BAY sensor metadata), run `python -m backend.app.ml.traffic.pipeline` for Los Angeles and Bay Area, verify `sensor_road_mapping.csv`, and then train **Graph WaveNet** on aligned `(T, N_roads, F)` tensors.
