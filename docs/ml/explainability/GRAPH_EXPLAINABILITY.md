# ROADGUARD — Graph Model Explainability Audit & Blueprint (A34)

**Task:** Master Taskbook **A34 — Graph Model Explainability**  
**Status:** **`NOT APPLICABLE (BLOCKED ON A21)`**  
**Guard Implementation:** `backend/app/explainability/explainer.py` (`get_graph_explainability_status`, `explain_graph_global`, `explain_graph_local`) & `backend/app/explainability/schemas.py` (`UNSUPPORTED_EXPLAINABILITY_MODELS["traffic_graph_wavenet"]`)

---

## 1. Graph-Model Existence & Evidence Audit

Graph-model explainability is explicitly **conditional** under A34. A full repository verification confirms that **no graph-based forecasting or graph neural network model has been implemented or trained anywhere in ROADGUARD**:

1. **Trained Model Inventory (`models/`):**
   - Traffic models present: per-sensor tabular `models/traffic/xgboost/{metr_la,pems_bay}/` (selected primary in **A22**) and sequential 3D Keras `models/traffic/lstm/{metr_la,pems_bay}/` (**A20**).
   - Risk & Anomaly models present: tabular `models/accident_risk/baseline/{logistic_regression,random_forest,xgboost}/` and per-sensor `models/anomaly/{metr_la,pems_bay}/`.
   - Graph directories (`graph_wavenet/`, `dcrnn/`, `stgcn/`): **absent (`0` artifacts)** under `models/`.
2. **Road Network & Graph Artifacts (`datasets/processed/`):**
   - `datasets/processed/road_network/` **does not exist** (`graph_exists = False`). Live OSMnx road extraction (`A14`–`A16`) for Los Angeles and San Francisco Bay Area has not run (`osmnx`, `geopandas`, and `shapely` are absent in the Python environment).
   - Static macro matrix `datasets/processed/indian_cities_spatial_adjacency_matrix.csv` (`58 x 59` city rows/columns) is an A7/A25 annual macro geospatial artifact for Indian cities and is **not** consumed by any trained GNN or traffic forecasting model.
3. **Sensor-to-Graph Mapping (`datasets/processed/harmonized/sensor_metadata_inventory.csv`):**
   - Contains `532` sensors (`207` `metr_la` + `325` `pems_bay`), of which **`0 / 532`** have `latitude`, `longitude`, `road_id`, or `graph_edge_id`.
4. **A21 Readiness Audit (`reports/traffic_forecasting/graph_readiness_audit.json`):**
   - `audit_graph_forecasting_readiness()` reports `ready_for_graph_forecasting = false`, `status = "BLOCKED"`, and **`0 / 9` readiness checks passing**.
   - **A21** selected **Graph WaveNet** conceptually on paper only, while **A22** selected **XGBoost** for serving (**A23**) and **A33** excluded `traffic_graph_wavenet` via `UnsupportedModelError`.

Because no graph model exists, **A34 is NOT APPLICABLE (`BLOCKED ON A21`)**. Generating fake graph weights, dummy sensor GPS coordinates, or unbacked `GNNExplainer` masks is strictly avoided.

---

## 2. Target Graph Architecture & Future Input Requirements

When A21 is eventually unblocked, the target architecture documented in `backend/app/ml/traffic/graph_readiness.py` is **Graph WaveNet**:

- **Temporal Input Tensor:** `(B, L, N_nodes, F)` (`L = 12` steps covering 60 minutes at 5-minute intervals, per sensor/road node $N$, `zero_is_missing` dropout handling).
- **Directed Spatial Inputs (`A15`):** Forward and backward random-walk diffusion transition matrices ($P_f, P_b \in \mathbb{R}^{N \times N}$) derived from `road_adjacency_matrix.npz` / `road_edge_index.npy` `(2, E_adj)` respecting one-way directionality (`directional_connectivity = True` in `backend/app/ml/traffic/adjacency.py`).
- **Adaptive Matrix:** Optional learned dense node-embedding adjacency $A_{\text{adp}} = \text{SoftMax}(\text{ReLU}(E_1 E_2^T))$ compensating for unmapped links.
- **Output Tensor:** `(B, H, N_nodes)` multi-horizon traffic speeds (`15m`, `30m`, `60m` in `mph`).

---

## 3. Graph Explainability Methods Investigated (For Future Implementation)

Standard off-the-shelf **`GNNExplainer`** was evaluated conceptually and found **not directly sufficient** for Graph WaveNet:
- Standard `GNNExplainer` assumes a static single-snapshot message-passing graph (`edge_index`) and optimizes continuous masks solely over spatial edges/node features, ignoring **dilated causal 1D temporal lags** and **dense learned $A_{\text{adp}}$** alongside **directed diffusion matrices $P_f / P_b$**.

When Graph WaveNet is trained on verified A14–A16 data, a valid explainability architecture should combine:

| Attribution Axis | Recommended Method | Compatibility & Validation Requirement |
| :--- | :--- | :--- |
| **Node × Time × Feature Attribution** | **Integrated Gradients** or **Gradient × Input** (`DeepSHAP` / `TemporalSHAP` baseline at zero/train mean) | Attributes target prediction $\hat{y}_{i, t+h}$ across input tensor `(L, N_nodes, F)` to quantify influential historical timestamps, neighboring nodes, and channels (`traffic_speed`, cyclical time). |
| **Directed Physical Edge Attribution** | **Direction-Preserving Edge Perturbation / Diffusion Path Sensitivity** on `edge_index` ($P_f, P_b$) | Masks/perturbs strictly valid directed road links $(u \to v) \in \mathcal{E}_{\text{A15}}$; verifies asymmetric sensitivity matches directed upstream/downstream travel flow (`P_f` vs `P_b`). |
| **Adaptive vs. Physical Separation** | **Ablation Decomposition** ($A_{\text{adp}}$ enabled vs. zeroed) | Explicitly separates predictions supported by real OSMnx topology ($P_f, P_b$) from latent embeddings ($A_{\text{adp}}$) so learned shortcuts are never mispresented as physical roads. |
| **Traceability & Caching** | Prediction-ID + `graph_version` + `model_version` | Every `LocalGraphExplanation` must lock `prediction_id`, A14 `graph_version` hash, `road_id`/`sensor_id`, and `GraphWaveNet` weight version. |

---

## 4. Computational & Validation Considerations

1. **Compute Cost (`O(N^2)` & Perturbation Scaling):** Evaluating all pairwise dense entries for `metr_la` (`207` nodes) or `pems_bay` (`325` nodes) requires $\sim 4.3\times 10^4$ to $1.06\times 10^5$ pairs per step, and full road-segment line graphs can exceed several thousand nodes. Exact iterative `GNNExplainer` optimization per prediction would be too slow for live API serving (`> 100 ms`–seconds); **k-hop subgraph localization** (restricted to Graph WaveNet's `K`-step spatial receptive field) plus single-pass **Integrated Gradients** is strongly preferred over exhaustive per-edge optimization.
2. **Validation Criteria (Blocked Until A21 Trains):** Explanations cannot yet be validated because no `Graph WaveNet` predictions exist. Once trained, checks must confirm valid A15 `node_id`/`edge_index` references, preservation of directed asymmetry ($P_f \neq P_b$), schema parity, and k-hop faithfulness (masking top-attributed neighbors drops prediction accuracy more than random k-hop neighbors).
3. **Non-Causality Constraint:** Highlighting an upstream or downstream road edge as influential measures **statistical forecast sensitivity** (e.g., congestion wave propagation), **never** physical collision causation or infrastructure failure.

---

## 5. Exact Prerequisites to Unblock A34

1. Supply verified `latitude`/`longitude` coordinates for `METR-LA` (`207`) and `PEMS-BAY` (`325`) sensors in `sensor_metadata_inventory.csv`.
2. Install geospatial stack (`osmnx`, `geopandas`, `shapely`) and run `backend/app/ml/traffic/pipeline.py` to generate directed road graphs (`A14`–`A16`) under `datasets/processed/road_network/`.
3. Verify `audit_graph_forecasting_readiness()` returns `status = "READY"` (`9 / 9` checks).
4. Implement and train `Graph WaveNet` (unblocking **A21**), verify generalization vs **A22** `XGBoost` on identical held-out test splits, and register trained checkpoints.
5. Only then replace the A34 `UnsupportedModelError` guard in `backend/app/explainability/explainer.py` with the k-hop spatiotemporal + directed-edge attribution pipeline above.
