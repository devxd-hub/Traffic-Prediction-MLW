# ROADGUARD Master Taskbook A7 – Geospatial Data Processing Report

## 1. Coordinate Reference System (CRS) & Physical Validation

- Standardized all coordinates to **WGS84 (EPSG:4326)**.
- All Indian city and state coordinates validated within the India Bounding Box ($6.0^\circ\text{N} \le \text{lat} \le 38.5^\circ\text{N}$, $68.0^\circ\text{E} \le \text{lon} \le 98.5^\circ\text{E}$).

## 2. Geospatial Enrichments

- Enriched 3 City-level accident datasets with canonical coordinates.
- Enriched 2 State-level accident datasets with geographic centroid coordinates.

## 3. Spatial Distance & Graph Matrices

- **Indian Cities Distance Matrix**: `indian_cities_distance_matrix_km.csv` (58x58)
- **Indian Cities Spatial Adjacency Matrix**: `indian_cities_spatial_adjacency_matrix.csv` (Threshold: 400 km, Sigma: 150 km)
- **Indian States Centroid Distance Matrix**: `indian_states_distance_matrix_km.csv` (37x37)

## 4. Preservation & Lineage

- Raw datasets remain 100% untouched.
- All spatial coordinates are deterministically reproducible without data leakage.
