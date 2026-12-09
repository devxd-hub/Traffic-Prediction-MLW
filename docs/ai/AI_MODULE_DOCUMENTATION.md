# ROADGUARD — Group B AI & Knowledge Layer Documentation (`B1–B40`)

**Scope:** Complete developer, operations, and Group C integration reference for ROADGUARD's RAG Knowledge Layer (`backend/app/rag/`), LLM & Controlled Tool-Calling Layer (`backend/app/llm/`), and AI Intelligence Layer (`backend/app/intelligence/`).  
**Related Module Audits & Phase Docs:**
- [`docs/rag/KNOWLEDGE_INGESTION.md`](file:///e:/PROJECTS/ROADGUARD-1/docs/rag/KNOWLEDGE_INGESTION.md) (`B1–B7`)
- [`docs/rag/RETRIEVAL_PIPELINE.md`](file:///e:/PROJECTS/ROADGUARD-1/docs/rag/RETRIEVAL_PIPELINE.md) (`B8–B16`)
- [`docs/rag/CITATIONS_AND_CONTEXT.md`](file:///e:/PROJECTS/ROADGUARD-1/docs/rag/CITATIONS_AND_CONTEXT.md) (`B17–B20`)
- [`docs/ai/LLM_AND_TOOL_CALLING.md`](file:///e:/PROJECTS/ROADGUARD-1/docs/ai/LLM_AND_TOOL_CALLING.md) (`B21–B27`)
- [`docs/ai/AI_ORCHESTRATION.md`](file:///e:/PROJECTS/ROADGUARD-1/docs/ai/AI_ORCHESTRATION.md) (`B28–B32`)
- [`docs/ai/GROUP_B_COMPLETION_AUDIT.md`](file:///e:/PROJECTS/ROADGUARD-1/docs/ai/GROUP_B_COMPLETION_AUDIT.md) (`B1–B40` Audit)

---

## 1. End-to-End Group B Architecture

```text
User Query (+ optional sensor telemetry / accident-risk payload / session_id)
  │
  ├─▶ IntentClassifier (`B28`: 6 intents + follow-up detection + optional LLM disambiguation)
  ├─▶ Controlled AI Tool Calling (`B25–B27`: 9 allowlisted Pydantic `extra="forbid"` tools)
  │     ├─▶ Group A TrafficForecastEngine (`XGBoost`, `15/30/60m`)
  │     ├─▶ Group A AccidentRiskEngine (`logreg` champion, `NOT_CALIBRATED`)
  │     ├─▶ Group A AnomalyEventService + RoadguardExplainer (`SHAP` non-causal attributions)
  │     ├─▶ Verified Datasets (`indian_city_annual_risk_profile.csv`, `sensor_metadata_inventory.csv`)
  │     └─▶ Hybrid RAG (`BAAI/bge-small-en-v1.5` + Qdrant `roadguard_knowledge` + `BM25LexicalIndex`)
  ├─▶ AggregatedContextBundle (`B29`: strictly isolated [A]–[H] epistemic blocks)
  ├─▶ Grounded LLM Generation (`B21–B24`, `B30–B31`: `gemini-3.5-flash-lite` + validator)
  ├─▶ Conversation Context (`B32`: per-`session_id` sliding memory, `max_turns=10`)
  ├─▶ Scenario Analysis (`B33–B37`: non-mutating counterfactual simulations & deltas)
  └─▶ Report Generator & Validator (`B38–B39`: JSON & Markdown reports + citation verification)
```

---

## 2. Knowledge Ingestion, Extraction, OCR & Metadata (`B1–B7`)

- **Modules:** [`backend/app/rag/ingestion/`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/ingestion/__init__.py), [`backend/app/rag/extraction/`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/extraction/__init__.py)
- **CLI Entry Point:** `python -B -m training.rag_ingest` ([`training/rag_ingest.py`](file:///e:/PROJECTS/ROADGUARD-1/training/rag_ingest.py))
- **Authoritative Corpus Collected & Indexed (`37` documents total):**
  - `7` unmodified PDFs stored under `data/knowledge/raw/`:
    - `laws_and_regulations/`: `motor_vehicles_act_1988.pdf`, `motor_vehicles_amendment_act_2019.pdf`
    - `government_reports/`: `nhai_road_safety_audit_manual.pdf`
    - `road_safety_guidelines/`: `who_global_status_report_road_safety_2023.pdf`, `who_save_lives_road_safety_package.pdf`
    - `research_papers/`: `dcrnn_traffic_forecasting_li_2018.pdf`, `graph_wavenet_wu_2019.pdf`
  - `30` internal ROADGUARD markdown documents (`docs/ml/*.md`) referenced cleanly in place under `technical_documentation` without duplication.
- **Explicitly Uncollected / Restricted Sources (Honest Access Tracking):**
  - `MoRTH Road Accidents in India 2022` & `Motor Vehicles (Driving) Regulations 2017`: `BLOCKED_BOT_GATE` (`morth.nic.in` HTML anti-bot challenge; never bypassed).
  - `Central Motor Vehicles Rules (CMVR) 1989`: `PORTAL_INTERACTIVE` (requires interactive browser navigation).
  - Paid `IRC` engineering codes: `PAYWALLED_EXCLUDED`.
- **Extraction & Cleaning:** `PyMuPDF 1.28.2` (`pymupdf`) extracts 1-indexed pages, headings, and `page.find_tables()` Markdown tables, followed by NFKC Unicode normalization, hyphen repair, running header/footer removal, and `DocumentMetadata` validation (`473` PDF pages processed, `448` valid text pages, `95` extracted tables, `1,300,860` cleaned characters).
- **OCR Policy (`B5`):** Conditional page inspection flags image-heavy/low-text pages (`< 40` chars with image or `0`-char interior pages -> `27` flagged illustration/cover/blank-spacer warnings). Because all `448` text pages across the `7` collected PDFs are natively text-extractable, heavy OCR backends (`PaddleOCR`, `pytesseract`) were intentionally not installed; conditional OCR detection & warning handling are tested synthetically.

---

## 3. Chunking, Embeddings, Qdrant Retrieval & Reranking (`B8–B17`)

- **Modules:** [`backend/app/rag/chunking/`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/chunking/__init__.py), [`backend/app/rag/embeddings/`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/embeddings/__init__.py), [`backend/app/rag/retrieval/`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/retrieval/__init__.py), [`backend/app/rag/reranking/`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/reranking/__init__.py)
- **CLI Entry Point:** `python -B -m training.rag_index_and_eval` ([`training/rag_index_and_eval.py`](file:///e:/PROJECTS/ROADGUARD-1/training/rag_index_and_eval.py))
- **Chunking (`B8`):** `ChunkingConfig` v`B8.1.0` (`chunk_size_chars=1200`, `chunk_overlap_chars=200`, `min_chunk_chars=50`, `include_tables=True`) splits cleanly prior to statutory/Markdown headers and deduplicates via `doc_id:sha256`, yielding **`1,849` chunks** (`avg_chunk_chars=905.59`) across `37` documents (`laws_and_regulations`: `675`, `technical_documentation`: `429`, `road_safety_guidelines`: `417`, `government_reports`: `228`, `research_papers`: `100`).
- **Embedding Model (`B9–B10`):** **`BAAI/bge-small-en-v1.5`** (`fastembed 0.9.1` on `onnxruntime 1.23.2` CPU, `384`-d L2-normalized vectors, `512`-token context). Chosen over `BAAI/bge-m3` (`2.27 GB` multilingual PyTorch) because all `37/37` documents are English, and over `all-MiniLM-L6-v2` due to `bge-small-en-v1.5`'s `512`-token window. Cached incrementally (`vectors.npy` + `embedding_manifest.json`).
- **Vector Store & Indexing (`B11–B12`):** Embedded local **Qdrant** (`qdrant-client 1.20.0`, path `data/knowledge/qdrant_db/`, collection `roadguard_knowledge`, Cosine distance) storing **`1,849` points** with SHA-256 delta upsert/pruning via `roadguard_knowledge_index_manifest.json`.
- **Hybrid Retrieval & Evaluation (`B13–B16`):** `KnowledgeRetriever` combines Qdrant Cosine semantic search + in-corpus `BM25LexicalIndex` via Weighted Reciprocal Rank Fusion (`dense_weight=0.60`, `sparse_weight=0.40`, `rrf_k=60`) with `MetadataFilter` (`100%` filter purity). Across the `15`-query `RETRIEVAL_EVAL_BENCHMARK`:
  - `hybrid_rrf`: `Recall@1 = 0.9333`, `Recall@3 = 1.0000`, `Recall@5 = 1.0000`, `Precision@3 = 0.8000`, `Precision@5 = 0.7467`, `MRR@5 = 0.9667`, `mean_latency = 29.43 ms`.
  - `semantic_only`: `Recall@1 = 0.8667`, `Recall@3 = 0.8667`, `MRR@5 = 0.9000`, `mean_latency = 37.95 ms`.
- **Reranking Decision (`B17`):** Benchmarking `CrossEncoderReranker` (`Xenova/ms-marco-MiniLM-L-6-v2`, `reports/rag/reranker_comparison_results.json`) degraded `Recall@1` (`0.9333 -> 0.7333`), `Recall@3` (`1.0000 -> 0.8667`), and `MRR@5` (`0.9667 -> 0.8300`) while increasing latency ~`13.0x` (`58.34 ms -> 760.83 ms`). Therefore **`DEFAULT_RERANKER_ENABLED = False`** (retained opt-in via `RerankerConfig(enabled=True)`).

---

## 4. Context Selection & Two-Tier Citations (`B18–B20`)

- **Context Selection (`B18` — `select_context_chunks`):** Removes exact/near duplicates (token Jaccard `>= 0.72`), prunes unrelated tails (`relative_score_cutoff = 0.55`), enforces diversity (`max_chunks_per_doc = 3`), and bounds context (`max_chunks = 5`, `max_context_chars = 4800`) while preserving `[N] Title (Publisher, p. X, Section: Y)` headers.
- **Citations & Validation (`B19–B20` — `generate_citations`, `validate_citations`):** Maps each `Citation` strictly to verified chunk metadata (`doc_id`, `chunk_id`, `title`, `source`, `page`, `section`, `document_identifier`, `source_url`, `quoted_excerpt <= 180 chars`) without fabricating absent fields. Validation enforces:
  1. **Tier 1 (Hard Metadata Traceability):** Backing `chunk_id`, `doc_id` presence in `documents_metadata.json`, exact `doc_id`/`page`/`title`/`source` equality, `1 <= page <= total_pages`, and zero dangling `[N]` markers.
  2. **Tier 2 (Soft Heuristic Evidence Overlap):** Lexical content-token overlap and optional embedding cosine similarity (`SUPPORTED` / `WEAK_OVERLAP` / `UNSUPPORTED`)—explicitly documented as textual alignment only, not factual/legal truth verification.

---

## 5. LLM Provider, Prompts, Tools & AI Orchestration (`B21–B32`)

- **LLM Provider (`B21–B22`):** `gemini` (`gemini-3.5-flash-lite` via `google-genai 1.67.0`), preserving `raw_model_content` thought-signatures during multi-turn tool loops. Configured via `.env` / environment variables (template in [`.env.example`](file:///e:/PROJECTS/ROADGUARD-1/.env.example)):
  - `ROADGUARD_LLM_PROVIDER=gemini`
  - `ROADGUARD_LLM_MODEL=gemini-3.5-flash-lite`
  - `GEMINI_API_KEY` *(or `GOOGLE_API_KEY`)*
  - `ROADGUARD_LLM_TIMEOUT_SEC=30.0`, `ROADGUARD_LLM_MAX_RETRIES=2`, `ROADGUARD_LLM_TEMPERATURE=0.2`, `ROADGUARD_LLM_MAX_OUTPUT_TOKENS=1536`
- **Prompting & Response Validation (`B23–B24`):** `ROADGUARD_SYSTEM_PROMPT` + `5` task templates enforce `[N]` RAG citations, tool-backed numbers, `NOT_CALIBRATED` risk disclaimers, and non-causal SHAP warnings. `validate_llm_response(...)` rejects malformed JSON, missing `answer`/`task_type`/`status`, uncited answers when citations exist, dangling `[N]`, live `Graph WaveNet` claims, and calibrated probability claims.
- **Controlled AI Tools (`B25–B27`):** `9` closed-allowlist Pydantic (`extra="forbid"`) tools (`get_traffic_forecast`, `get_accident_risk`, `get_risk_explanation`, `get_historical_accidents`, `get_road_details`, `get_weather_conditions` [always `UNAVAILABLE`], `search_safety_guidelines`, `compare_road_segments`, `generate_risk_report`). Unknown tools, unknown args, shell/filesystem/DB access are blocked before execution.
- **AI Orchestrator & Session Context (`B28–B32`):** [`RoadguardOrchestrator.handle_query(...)`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/intelligence/orchestrator/pipeline.py) classifies `6` intents (`traffic_prediction`, `road_risk_explanation`, `historical_analysis`, `safety_guidance`, `scenario_comparison`, `general_road_safety`) + `sub_focus="previous_result"`, runs minimal tools, assembles `AggregatedContextBundle` blocks `[A]`–`[H]`, invokes Gemini + validator + citation validator, and updates [`SessionContextStore`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/intelligence/orchestrator/session_memory.py) (`max_turns=10`, strict `session_id` isolation).

---

## 6. Scenario Analysis Engine (`B33–B37`)

**Package:** [`backend/app/intelligence/scenario_engine/`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/intelligence/scenario_engine/__init__.py)

### Supported Scenarios & Schema Rules (`schemas.py`)
| `scenario_type` | Supported Domains | Rejected Domains & Reason | Default Parameters |
|---|---|---|---|
| `increased_rainfall` | `accident_risk` | `traffic_forecasting` (speed-only window; no `Weather` feature) | `weather="Rainy"`, `road_condition="Wet"` |
| `increased_traffic_volume` | `accident_risk` | `traffic_forecasting` (tracks mph speed, not vehicle counts) | `traffic_density_delta=+1.0`, `number_of_vehicles_delta=+2.0` |
| `reduced_road_speed` | `accident_risk`, `traffic_forecasting` | — *(XGBoost only; `graph_wavenet` rejected via `ScenarioUnsupportedError`)* | `speed_limit_delta=-20.0`, `speed_multiplier=0.80` |
| `temporary_road_disruption` | `traffic_forecasting`, `accident_risk` | — *(XGBoost only; `graph_wavenet` rejected via `ScenarioUnsupportedError`)* | `disruption_drop_mph=20.0`, `disruption_steps=3`, `road_condition="Under Construction"`, `traffic_density_delta=+1.0` |

### Key Functions & Guarantees (`modifier.py`, `simulator.py`)
- `apply_scenario_modifications(baseline_input, scenario) -> (modified_input, List[FeatureChangeRecord], scenario_config)`:
  - Validates baseline input first (`AccidentRiskRequest.from_mapping` or `ForecastRequest.from_mapping`).
  - Deep-copies inputs so `baseline_observation` and historical datasets are **never mutated**.
  - Enforces training feature ranges (`ACCIDENT_PREDICTION_SCHEMA.numerical_ranges`, positive traffic speeds) and records exact `(feature_name, original_value, modified_value)` diffs.
- `run_scenario_simulation(baseline_input, scenario, *, include_explanation=True, include_knowledge=True, knowledge_top_k=3) -> ScenarioSimulationResult`:
  - Runs baseline and counterfactual predictions on the same Group A model (`xgboost` for traffic; `_build_risk_engine champion` for accident risk), computes `absolute_difference` and `percentage_difference`, runs `RoadguardExplainer` SHAP attributions (`standardize_explanation().to_dict()`), retrieves supporting RAG passages + citations, and appends explicit hypothetical & model caveats (`uncertainty_and_limitations`).

---

## 7. AI Report Generation & Validation (`B38–B39`)

**Package:** [`backend/app/intelligence/report_generator/`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/intelligence/report_generator/__init__.py)

### Report Types & Builders (`generator.py`)
`SUPPORTED_REPORT_TYPES = ("traffic_forecasting", "accident_risk", "anomaly_detection", "scenario_comparison", "general_road_safety")`:
- `generate_traffic_forecast_report(...)`
- `generate_accident_risk_report(...)`
- `generate_anomaly_report(...)`
- `generate_scenario_comparison_report(...)`
- `generate_general_knowledge_report(...)`

Each builder returns a `GeneratedReport` dataclass containing `report_id`, `report_type`, `title`, `generated_at_utc`, `model_name`, `model_version`, `prediction_identifier`, normalized `sections` (`overview`, `road_or_segment_details`, `prediction_results`, `risk_indicators`, `model_explanation`, `supporting_knowledge`, `limitations`), formatted `citations`, and `source_metadata`.
- **Supported Formats:** `.to_dict()`, `.to_json()`, and `.to_markdown()`. *(PDF rendering is not implemented in Group B; Group C/frontend can render JSON/Markdown directly.)*
- **Honest Missing-Section Behavior:** Any missing optional section (e.g., unavailable road geometry, omitted SHAP payload, or no retrieved citations) renders explicitly as `` `UNAVAILABLE` `` instead of fabricated text.

### Report Validation (`validator.py`)
`validate_generated_report(report, *, backing_chunks=None, metadata_dir=DEFAULT_METADATA_DIR) -> ReportValidationResult` verifies:
1. Valid `report_type` and non-empty `report_id`, `title`, `generated_at_utc`.
2. Presence of all `7` canonical keys in `report.sections`.
3. For ML-backed reports (`traffic_forecasting`, `accident_risk`, `anomaly_detection`, `scenario_comparison`): real, non-empty `model_version` and `prediction_identifier`.
4. Valid Markdown structure (`to_markdown()` header & Citations section check).
5. Citation metadata integrity (`title`, `source`), zero dangling `[N]` markers, and optional full `validate_citations(...)` cross-check against `backing_chunks` and `documents_metadata.json`.

---

## 8. Group C API Integration Contract

Group C FastAPI services should treat Group B modules as pure Python service objects (no separate HTTP hops required between RAG/LLM/ML inside the backend):
1. **Chat / Q&A Endpoint:** Instantiate a shared `RoadguardOrchestrator` at FastAPI lifespan startup; invoke `result = orchestrator.handle_query(user_query, session_id=session_id, traffic_input=..., risk_input=..., anomaly_input=...)` and serialize `result.to_dict()`.
2. **Scenario Endpoint:** Construct `ScenarioDefinition(scenario_type=..., domain=..., model_id=..., parameters=...)` and call `run_scenario_simulation(baseline_input, scenario).to_dict()`.
3. **Report Endpoint:** Call the corresponding `generate_*_report(...)`, verify `validate_generated_report(report).valid == True`, and return `report.to_dict()` (JSON) or `report.to_markdown()` (Markdown).
4. **Concurrency & State Guidance for Group C:**
   - Embedded Qdrant (`data/knowledge/qdrant_db/`) uses a local file lock per process; Group C should either inject a single shared `KnowledgeRetriever` / `QdrantClient` singleton per FastAPI process or point to a Qdrant HTTP service if scaling horizontally across multiple OS worker processes.
   - `SessionContextStore` holds sessions in Python process memory; Group C should back sessions with Redis/PostgreSQL when multi-worker deployment is enabled.

---

## 9. Known Limitations (Group B Scope)
1. **Geocoding & Graph Gap (`A14–A16`, `A21`):** `0/532` traffic sensors carry coordinates or `road_id`, so `Graph WaveNet` (`A21`) and `A34` graph explainability remain blocked and rejected cleanly across tools, orchestrator, and scenarios.
2. **Weather Feed Absence:** `get_weather_conditions` always returns `UNAVAILABLE`.
3. **Accident-Risk Score Calibration:** Group A's accident-risk champion emits uncalibrated relative scores (`NOT_CALIBRATED`) trained on synthetic Kaggle labels and must not be presented as true crash probability.
4. **MoRTH & IRC Collection Constraints:** External anti-bot/interactive portals (`morth.nic.in`, `CMVR 1989`) and paywalled IRC codes were excluded cleanly; re-ingestion requires legal offline PDF acquisition into `data/knowledge/raw/`.
5. **Conditional OCR Runtimes:** `PaddleOCR`/`pytesseract` were omitted because existing PDFs are text-native; future scanned PDFs require installing an OCR engine for `B5` runtime extraction.
