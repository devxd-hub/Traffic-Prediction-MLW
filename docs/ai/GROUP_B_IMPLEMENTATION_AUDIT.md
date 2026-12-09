# ROADGUARD — Evidence-Based Group B Implementation Audit (`B1–B40`)

**Audit Date:** 2026-12-08  
**Audit Standard:** Zero assumptions from existing documentation; every classification is backed by direct code inspection, disk artifact verification, environment/configuration checks, and live test execution (`pytest`).  
**Related Map:** [`docs/ai/GROUP_B_DEPENDENCY_MAP.md`](file:///e:/PROJECTS/ROADGUARD-1/docs/ai/GROUP_B_DEPENDENCY_MAP.md)

---

## 1. Executive Verdict (`B1–B40`)

| Honest Status | Task IDs | Count | Meaning in This Repository |
|---|---|---:|---|
| **VERIFIED** | B1–B4, B6–B19, B21–B24, B26–B27, B29, B31–B40 | **35** | Module implementation, configuration, disk artifacts/outputs, and real automated tests (offline + live Gemini where applicable) all succeeded during inspection. *(Where an integration defect affects downstream callers—e.g. `B20`, `B25`, `B28`, `B30`—that task is marked `PARTIAL` below.)* |
| **PARTIAL** | B5, B20, B25, B28, B30 | **5** | Core code works and is tested, **but** a documented capability, dependency, or cross-module integration link is missing or flawed (detailed in Sections 3–5). |
| **BLOCKED** | — | **0** | No Group B task is fully blocked *(though upstream Group A blockers `A14–A16` geometry and `A21 Graph WaveNet` plus `get_weather_conditions` are properly surfaced as `UNAVAILABLE` / `ScenarioUnsupportedError`)*. |
| **NOT APPLICABLE** | — | **0** | All 40 tasks apply to this repository. |
| **Total** | **B1–B40** | **40** | **35 `VERIFIED`**, **5 `PARTIAL` (`B5`, `B20`, `B25`, `B28`, `B30`)**. |

> **Important Note on `IMPLEMENTED` / `TESTED` / `VERIFIED`:** Every task marked **VERIFIED** or **PARTIAL** below is also **IMPLEMENTED** and **TESTED** (`25 passed, 9 warnings in 49.27s` across all RAG, LLM, and Intelligence suites after all Python code changes).

---

## 2. Complete `B1–B40` Task Status & Evidence Table

### Phase 1 — Knowledge Collection, Extraction, OCR, Cleaning & Metadata (`B1–B7`)
| Task | Title | Status | Concrete Evidence (Files, Symbols, Artifacts, Tests) |
|---|---|---|---|
| **B1** | Knowledge Source Identification | **VERIFIED** | [`sources.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/ingestion/sources.py) (`AUTHORITATIVE_SOURCES`, `12` catalogued entries); [`source_inventory.json`](file:///e:/PROJECTS/ROADGUARD-1/data/knowledge/metadata/source_inventory.json); `test_authoritative_source_catalog_completeness`. |
| **B2** | Knowledge Collection & Organization | **VERIFIED** | [`pipeline.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/ingestion/pipeline.py) (`discover_knowledge_files`, `run_knowledge_ingestion`); `7` raw PDFs under `data/knowledge/raw/` + `30` in-place `docs/ml/*.md` -> `37` JSONs under `data/knowledge/processed/`; `4` external sources honestly uncollected (`BLOCKED_BOT_GATE`, `PORTAL_INTERACTIVE`, `PAYWALLED_EXCLUDED`). |
| **B3** | Knowledge Source Quality Assessment | **VERIFIED** | [`quality_report.json`](file:///e:/PROJECTS/ROADGUARD-1/data/knowledge/metadata/quality_report.json) & [`KNOWLEDGE_INGESTION_QUALITY_REPORT.md`](file:///e:/PROJECTS/ROADGUARD-1/reports/rag/KNOWLEDGE_INGESTION_QUALITY_REPORT.md) (`37/37` processed, `0` errors, `27` warnings); `test_quality_checks_empty_duplicate_corrupt_unsupported`. |
| **B4** | Document Extraction | **VERIFIED** | [`extractor.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/extraction/extractor.py) (`extract_pdf`, `extract_document` via `PyMuPDF 1.28.2`, Markdown & `.docx`); `473` pages, `448` valid text pages, `95` tables extracted. |
| **B5** | OCR Processing | **PARTIAL** | Conditional image/low-text page detection works (`needs_ocr`, `27` page warnings logged, synthetic blank PDF test `test_extraction_formats_and_scanned_pdf_ocr_detection` passes), **but** `paddleocr` & `pytesseract` are `NOT_INSTALLED` (`any_ocr_available == False`) and [`rag_ingest.py`](file:///e:/PROJECTS/ROADGUARD-1/training/rag_ingest.py) defaults `--run-ocr` to `False`, so real OCR execution on scanned PDFs has never run. |
| **B6** | Document Cleaning | **VERIFIED** | [`cleaner.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/extraction/cleaner.py) (`clean_page_lines`, `detect_repeated_headers_footers`, `table_to_markdown`); `1,300,860` cleaned chars; `test_text_cleaning_boilerplate_removal_and_metadata_validation`. |
| **B7** | Metadata Preparation | **VERIFIED** | [`schemas.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/ingestion/schemas.py) (`DocumentMetadata`); [`documents_metadata.json`](file:///e:/PROJECTS/ROADGUARD-1/data/knowledge/metadata/documents_metadata.json) (`total_indexed_documents=37`); `test_real_knowledge_corpus_artifacts_generated_and_valid`. |

### Phase 2 — Chunking, Embeddings, Vector DB, Retrieval & Evaluation (`B8–B16`)
| Task | Title | Status | Concrete Evidence (Files, Symbols, Artifacts, Tests) |
|---|---|---|---|
| **B8** | Knowledge Chunking | **VERIFIED** | [`chunker.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/chunking/chunker.py) (`ChunkingConfig` v`B8.1.0`, `TextChunk`); [`chunks.json`](file:///e:/PROJECTS/ROADGUARD-1/data/knowledge/chunks/chunks.json) (`1,849` chunks, `0` empty/duplicates); `test_chunking_preserves_metadata_skips_failed_and_deduplicates`. |
| **B9** | Embedding Model Selection | **VERIFIED** | [`embedder.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/embeddings/embedder.py) (`SELECTED_EMBEDDING_MODEL="BAAI/bge-small-en-v1.5"`, `SELECTED_EMBEDDING_DIM=384`, `EMBEDDING_SELECTION_ANALYSIS`). |
| **B10** | Embedding Generation | **VERIFIED** | `EmbeddingService` (`fastembed 0.9.1` + `onnxruntime 1.23.2`); [`embedding_manifest.json`](file:///e:/PROJECTS/ROADGUARD-1/data/knowledge/embeddings/embedding_manifest.json) (`total_cached_vectors=1849`) + `vectors.npy`; `test_embedding_service_incremental_cache_and_query_parity`. |
| **B11** | Vector Database Setup | **VERIFIED** | [`vector_store.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/retrieval/vector_store.py) (`LocalQdrantStore`, `qdrant-client 1.20.0`, `storage.sqlite` at `data/knowledge/qdrant_db/`). |
| **B12** | Knowledge Indexing | **VERIFIED** | `IndexingReport`, [`roadguard_knowledge_index_manifest.json`](file:///e:/PROJECTS/ROADGUARD-1/data/knowledge/qdrant_db/roadguard_knowledge_index_manifest.json) (`total_points=1849`, `unique_documents=37`); `test_real_corpus_index_and_b16_evaluation_reports`. |
| **B13** | Semantic Retrieval | **VERIFIED** | [`retriever.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/retrieval/retriever.py) (`KnowledgeRetriever.retrieve_semantic`); measured `Recall@1=0.8667`, `Recall@3=0.8667`, `MRR@5=0.9000`, `mean_latency_ms=37.95`. |
| **B14** | Hybrid Retrieval | **VERIFIED** | `KnowledgeRetriever.retrieve_hybrid` + `BM25LexicalIndex` (Weighted RRF `0.60`/`0.40`, `rrf_k=60`); measured `Recall@1=0.9333`, `Recall@3=1.0`, `MRR@5=0.9667`, `mean_latency_ms=29.43`. |
| **B15** | Metadata Filtering | **VERIFIED** | `MetadataFilter` (`categories`, `doc_ids`, `sources`, `document_identifiers`, `page`, `section_contains`); `all_filters_passed_purity=True` (`100%` across 5 category checks); `test_in_memory_qdrant_indexing_filtering_and_hybrid_retrieval`. *(Note: `section_contains` uses Python post-filtering rather than native Qdrant payload text index.)* |
| **B16** | Retrieval Evaluation | **VERIFIED** | [`evaluation.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/retrieval/evaluation.py) (`RETRIEVAL_EVAL_BENCHMARK`, `15` queries); [`retrieval_evaluation_results.json`](file:///e:/PROJECTS/ROADGUARD-1/reports/rag/retrieval_evaluation_results.json) & [`RETRIEVAL_EVALUATION_REPORT.md`](file:///e:/PROJECTS/ROADGUARD-1/reports/rag/RETRIEVAL_EVALUATION_REPORT.md). |

### Phase 3 — Reranking, Context Selection & Citations (`B17–B20`)
| Task | Title | Status | Concrete Evidence (Files, Symbols, Artifacts, Tests) |
|---|---|---|---|
| **B17** | Retrieval Reranking | **VERIFIED** | [`reranker.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/reranking/reranker.py) (`CrossEncoderReranker` using `Xenova/ms-marco-MiniLM-L-6-v2`, `compare_reranker_vs_baseline`, `DEFAULT_RERANKER_ENABLED=False`); [`reranker_comparison_results.json`](file:///e:/PROJECTS/ROADGUARD-1/reports/rag/reranker_comparison_results.json) proved R@1 fell `0.9333 -> 0.7333` at `58.34 -> 760.83 ms`, justifying disabling by default. `test_reranker_preserving_metadata_and_default_decision`. |
| **B18** | Context Selection | **VERIFIED** | [`context_selector.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/reranking/context_selector.py) (`select_context_chunks`, `ContextSelectionConfig`); `test_context_selector_deduplication_tail_pruning_and_limits`. |
| **B19** | Citation Generation | **VERIFIED** | [`citation_manager.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/rag/citations/citation_manager.py) (`Citation`, `generate_citations`, `format_citations_block`); `test_citation_generation_missing_metadata_and_validation_tiers`. |
| **B20** | Citation Validation | **PARTIAL** | `validate_citations` (`CitationValidationResult`, two-tier metadata + lexical/semantic validation) is verified standalone in [`test_b17_b20_citations.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/tests/rag/test_b17_b20_citations.py), **but** in [`RoadguardOrchestrator.handle_query`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/intelligence/orchestrator/pipeline.py) (lines 471–495) it checks circular `pseudo_backing` reconstructed from `Citation` objects (`<=180`-char excerpt, synthetic `total_pages`), omits `embedding_service`, and never gates `OrchestrationResult.status` on `cit_val.metadata_all_valid`. |

### Phase 4 — LLM Provider, Prompts, Validation, Tools & Error Handling (`B21–B27`)
| Task | Title | Status | Concrete Evidence (Files, Symbols, Artifacts, Tests) |
|---|---|---|---|
| **B21** | LLM Provider Selection | **VERIFIED** | [`config.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/llm/provider/config.py) (`DEFAULT_LLM_PROVIDER="gemini"`, `DEFAULT_GEMINI_MODEL="gemini-3.5-flash-lite"`, `PROVIDER_SELECTION_ANALYSIS`). |
| **B22** | LLM Provider Integration | **VERIFIED** | [`client.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/llm/provider/client.py) (`GeminiLLMProvider`, `google-genai 1.67.0`, thought-signature retention via `raw_model_content`); verified live in `test_real_gemini_live_tool_calling_integration` & `test_real_gemini_orchestration_e2e`. *(Config gap: `.env` is not auto-loaded via `python-dotenv`.)* |
| **B23** | Prompt Design | **VERIFIED** | [`prompts.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/llm/provider/prompts.py) (`ROADGUARD_SYSTEM_PROMPT`, `TASK_PROMPT_TEMPLATES`, `build_prompt_messages`); `test_prompt_construction_and_response_validation`. |
| **B24** | Response Validation | **VERIFIED** | [`validator.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/llm/provider/validator.py) (`validate_llm_response`, `StructuredAssistantResponse`, `validate_tool_result_structure`). |
| **B25** | Define AI Tools | **PARTIAL** | `9` Pydantic `extra="forbid"` tools in [`registry.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/llm/tools/registry.py) (`ROADGUARD_TOOLS`) are implemented and tested against real ML/RAG/CSV backends (`test_all_nine_tools_execution_and_validation_and_unavailable_paths`), **but** B33–B37 `scenario_engine` and B38–B39 `report_generator` are NOT exposed in `ROADGUARD_TOOLS`, and `generate_risk_report` uses a separate custom schema instead of `B38`. |
| **B26** | Tool Calling Integration | **VERIFIED** | [`orchestrator.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/llm/tools/orchestrator.py) (`run_controlled_assistant`) & `execute_validated_tool`; verified with mocked + live Gemini API tool calls (`test_controlled_tool_calling_workflow_mocked_and_failure_handling`, `test_real_gemini_live_tool_calling_integration`). |
| **B27** | Tool Error Handling | **VERIFIED** | `LLMAuthenticationError`, `LLMRateLimitError`, `LLMTimeoutError`, `LLMProviderUnavailableError`, plus `UNAVAILABLE` / `ERROR` envelopes (`get_weather_conditions`, blocked `graph_wavenet`, unknown inputs) tested in `test_provider_config_and_error_classification`. |

### Phase 5 — AI Orchestration & Conversation Context (`B28–B32`)
| Task | Title | Status | Concrete Evidence (Files, Symbols, Artifacts, Tests) |
|---|---|---|---|
| **B28** | Query Intent Classification | **PARTIAL** | [`intents.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/intelligence/orchestrator/intents.py) (`IntentClassifier`, `6` intents + `previous_result` follow-up + LLM fallback) passes `test_intent_classifier_all_categories_and_llm_disambiguation`, **but** counterfactual scenario queries (e.g. rainfall/speed/disruption perturbations) are not routed separately from static `compare_road_segments`. |
| **B29** | Context Aggregation | **VERIFIED** | [`context_aggregator.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/intelligence/orchestrator/context_aggregator.py) (`AggregatedContextBundle`, `[A]`–`[H]` strict epistemic separation); `test_orchestration_representative_queries_with_real_ml_rag_and_context_separation`. |
| **B30** | AI Orchestration Pipeline | **PARTIAL** | [`pipeline.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/intelligence/orchestrator/pipeline.py) (`RoadguardOrchestrator.handle_query`) cleanly integrates `IntentClassifier`, `9` tools, `AnomalyEventService`+`RoadguardExplainer`, `AggregatedContextBundle`, `GeminiLLMProvider`, and `SessionContextStore`, **but** is completely disconnected from `scenario_engine` (`B33–B37`) and `report_generator` (`B38–B39`), duplicates LLM synthesis separately from `run_controlled_assistant`, and uses the `pseudo_backing` citation shortcut. |
| **B31** | Grounded AI Response Generation | **VERIFIED** | Grounded `[N]` citations, non-causal/uncalibrated disclaimers, and live 3-turn RAG + XGBoost forecast + follow-up recall verified end-to-end in `test_real_gemini_orchestration_e2e`. |
| **B32** | Conversation Context | **VERIFIED** | [`session_memory.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/intelligence/orchestrator/session_memory.py) (`SessionContextStore`, `ConversationSession`, sliding `10`-turn window, strict `session_id` isolation). |

### Phase 6 — Scenario Analysis, Reporting & Final Documentation (`B33–B40`)
| Task | Title | Status | Concrete Evidence (Files, Symbols, Artifacts, Tests) |
|---|---|---|---|
| **B33** | Scenario Definition | **VERIFIED** | [`schemas.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/intelligence/scenario_engine/schemas.py) (`SUPPORTED_SCENARIOS_CATALOG`, `ScenarioDefinition`, `ScenarioUnsupportedError`). |
| **B34** | Scenario Feature Modification | **VERIFIED** | [`modifier.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/intelligence/scenario_engine/modifier.py) (`apply_scenario_modifications`, deep-copy non-mutation, `ACCIDENT_PREDICTION_SCHEMA.numerical_ranges` clamping, `FeatureChangeRecord`). |
| **B35** | Scenario Prediction | **VERIFIED** | [`simulator.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/intelligence/scenario_engine/simulator.py) (`run_scenario_simulation`); tested live against Group A `XGBoost` traffic & `logistic_regression` accident-risk engines in `test_real_ml_scenario_predictions_comparisons_and_explanations`. |
| **B36** | Scenario Comparison | **VERIFIED** | `absolute_difference` and `_safe_pct_diff` verified live (e.g. `metr_la` sensor `773869` 15m `reduced_road_speed`: `61.6563 -> 50.7439 mph`, `-10.9124 mph`, `-17.6988%`). |
| **B37** | Scenario Explanation | **VERIFIED** | Dual baseline/scenario SHAP attributions via `RoadguardExplainer` + grounded RAG citations + explicit `HYPOTHETICAL SIMULATION` disclaimers verified in `simulator.py`. |
| **B38** | AI Report Generation | **VERIFIED** | [`generator.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/intelligence/report_generator/generator.py) (`GeneratedReport`, `5` report builders, JSON & Markdown outputs, explicit `` `UNAVAILABLE` `` placeholders for missing sections; PDF omitted). |
| **B39** | Report Validation | **VERIFIED** | [`validator.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/intelligence/report_generator/validator.py) (`validate_generated_report`); verified valid reports and failure detection (`missing_sections`, `missing_model_version`, `missing_prediction_id`, `dangling_citation_reference`). |
| **B40** | AI Module Documentation | **VERIFIED** | [`AI_MODULE_DOCUMENTATION.md`](file:///e:/PROJECTS/ROADGUARD-1/docs/ai/AI_MODULE_DOCUMENTATION.md), [`GROUP_B_COMPLETION_AUDIT.md`](file:///e:/PROJECTS/ROADGUARD-1/docs/ai/GROUP_B_COMPLETION_AUDIT.md), phase docs in `docs/rag/` & `docs/ai/`, plus this audit & [`GROUP_B_DEPENDENCY_MAP.md`](file:///e:/PROJECTS/ROADGUARD-1/docs/ai/GROUP_B_DEPENDENCY_MAP.md). |

---

## 3. End-to-End Integration Audit Results

| Integration Check | Observed Status | Findings |
|---|---|---|
| Ingestion -> Chunking & Embedding | **PASS** | `37` processed JSONs (`data/knowledge/processed/`) flow directly into `chunk_all_processed_documents()` (`1,849` chunks in `chunks.json`) and `EmbeddingService` (`1,849` cached `384`-d vectors). |
| Embeddings -> Qdrant Indexing & Retrieval | **PASS** | All `1,849` vectors across `37` docs are indexed in `data/knowledge/qdrant_db` (`roadguard_knowledge`), searchable via `retrieve_semantic` and `retrieve_hybrid` with `100%` filter purity. |
| Retrieval -> Source Metadata | **PASS** | Every `RetrievedChunk` carries `doc_id`, `chunk_id`, `chunk_key`, `page`, `section`, `title`, `category`, `source`, `document_identifier`, `source_url`, and `total_pages`. |
| Citations -> Actual Retrieved Docs | **PASS (RAG) / PARTIAL (Orchestrator)** | `generate_citations` binds strictly to `RetrievedChunk` fields. However, `RoadguardOrchestrator` drops full chunk text/`total_pages` when returning tool outputs, then validates citations against `pseudo_backing` rebuilt from `Citation` excerpts. |
| LLM Responses -> Validated Context | **PASS** | `validate_llm_response` checks JSON schema, citation presence, dangling `[N]`, live `Graph WaveNet` falsehoods, and probability claims before returning `OK`. |
| Tool Calls -> Backend ML/RAG Functions | **PASS (with coupling caveat)** | All `9` tools execute real Group A/RAG/CSV code under strict `extra="forbid"` Pydantic validation. Caveat: `registry.py`, `pipeline.py`, and `simulator.py` import private `_build_risk_engine` / `_compute_features_from_observation_window` from `training/ml_runner.py`. |
| Orchestration -> Tools, Retrieval, Scenario, Reports | **PARTIAL (Disconnected B33–B39)** | `RoadguardOrchestrator` selects the right `B25` tools (`get_traffic_forecast`, `get_risk_explanation`, `generate_risk_report`, `get_historical_accidents`, `get_road_details`, `get_weather_conditions`, `search_safety_guidelines`, `compare_road_segments`) + anomaly SHAP, **but does NOT connect to `scenario_engine` (`B33–B37`) or `report_generator` (`B38–B39`)**. |
| Scenario Analysis -> Group A Inference | **PASS** | `run_scenario_simulation` directly invokes Group A `AccidentRiskRequest`/`_build_risk_engine`, `TrafficForecastEngine`, and `RoadguardExplainer`. |
| Reports -> Structured Outputs | **PASS (Standalone)** | `GeneratedReport` builds structured JSON & Markdown directly from Group A prediction dicts, `ScenarioSimulationResult`, and RAG `Citation` dicts, but duplicates `registry.py`'s `generate_risk_report`. |
| Errors -> Safe Propagation | **PASS** | Auth, rate-limit, timeout, provider outages (`PROVIDER_ERROR`), missing inputs (`MISSING_INPUT`), validation errors (`VALIDATION_FAILED`), blocked `graph_wavenet` (`UNAVAILABLE`/`ScenarioUnsupportedError`), and missing weather (`UNAVAILABLE`) never fabricate numbers. |

---

## 4. Specific Code, Integration, Configuration & Dependency Defects Found

### A. Disconnected Modules & Duplicate Logic
1. **`scenario_engine` (`B33–B37`) and `report_generator` (`B38–B39`) are orphaned from both `RoadguardOrchestrator` and `ROADGUARD_TOOLS`:** Conversational queries like *"Compare what happens if rainfall increases or road speed drops 20%"* classify as `scenario_comparison` and call `compare_road_segments` (static CSV city/sensor lookup) instead of `run_scenario_simulation(...)`. Neither `scenario_engine` nor `report_generator` can be invoked by Gemini function calling (`ROADGUARD_TOOLS`) or `RoadguardOrchestrator.handle_query()`.
2. **Duplicate risk-report implementation:** `registry.py::_exec_generate_risk_report` returns an ad-hoc dict (`report_type="scenario_risk_and_shap_report"`) rather than delegating to `report_generator.generate_accident_risk_report()` + `validate_generated_report()`.
3. **Dual LLM execution architectures (`run_controlled_assistant` vs `RoadguardOrchestrator`):** `llm/tools/orchestrator.py` implements Gemini multi-turn native function calling (`tools=declarations`), whereas `RoadguardOrchestrator` bypasses `tools=declarations`, uses regex `IntentClassifier` planning, executes tools in Python, and sends one consolidated `[A]`–`[H]` prompt. `run_controlled_assistant` skips `[A]`–`[H]` context structuring, session memory, and `validate_citations`.
4. **Unused runtime helper in `reranker.py`:** `retrieve_with_optional_rerank(...)` is defined and unit-tested, but never wired into `KnowledgeRetriever` or `_exec_search_safety_guidelines` (correctly disabled by default due to B17 regression, yet disconnected as an opt-in parameter).

### B. Integration & Quality Bugs
5. **Circular `pseudo_backing` citation validation & ungated result status in [`pipeline.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/intelligence/orchestrator/pipeline.py#L470-L495):** `RoadguardOrchestrator` reconstructs `pseudo_backing` from `Citation` objects (`text=c.quoted_excerpt`, synthetic `total_pages`) rather than preserving real `RetrievedChunk`s from `KnowledgeRetriever`, skips `embedding_service` in Tier-2 validation, and computes `status` solely from `resp_val.valid` without failing if `cit_val.metadata_all_valid` is `False`.
6. **Backend code importing private helpers from CLI script `training/ml_runner.py`:** `registry.py` (`_build_risk_engine`), `simulator.py` (`_build_risk_engine`), and `pipeline.py` (`_compute_features_from_observation_window`) depend on private `_`-prefixed functions in `training/` rather than proper `backend/app/ml/` service modules.
7. **Per-request `KnowledgeRetriever()` instantiation & Qdrant `.lock` contention:** `_exec_search_safety_guidelines` (`registry.py`) and `run_scenario_simulation` (`simulator.py`) open and close a new embedded `QdrantClient` (`data/knowledge/qdrant_db`), reload `BAAI/bge-small-en-v1.5` ONNX, and rebuild `BM25LexicalIndex` from `chunks.json` on every single call—creating high latency and concurrent file-lock risk under FastAPI (`Group C`).

### C. Configuration, Environment & Packaging Defects
8. **`pyproject.toml` & `.python-version` severely out of sync with active runtime:**
   - Root [`pyproject.toml`](file:///e:/PROJECTS/ROADGUARD-1/pyproject.toml) and [`.python-version`](file:///e:/PROJECTS/ROADGUARD-1/.python-version) specify Python **`>=3.14` / `3.14`**, while the actual working environment is **`Python 3.13.7`**.
   - `pyproject.toml` lists **zero Group B dependencies** (`pymupdf`, `fastembed`, `qdrant-client`, `onnxruntime`, `google-genai`, `pydantic`, `pytest`) while listing uninstalled Group A packages (`geopandas`, `osmnx`, `shapely`). No `requirements.txt` exists.
9. **No `.env` loader (`python-dotenv`) in `LLMProviderConfig`:** `python-dotenv 1.2.2` is installed in the environment, [`.env.example`](file:///e:/PROJECTS/ROADGUARD-1/.env.example) instructs users to create `.env`, **but** [`LLMProviderConfig.from_env()`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/llm/provider/config.py#L61-L78) reads `os.environ` only without calling `load_dotenv()`.
10. **Minor type-hint & doc drift:** `extractor.py` line 61 uses `# type: ignore[name-defined]` because `Tuple` is omitted from `typing` import; `test_b28_b32_orchestration.py` line 199 docstring still references `"Gemini 2.5 Flash"` while `config.py` configures `"gemini-3.5-flash-lite"`; `training/rag_ingest.py` defaults `--run-ocr` to `False` and `paddleocr`/`pytesseract` remain uninstalled.

---

## 5. Prioritized Fixes (Recommended Order Before / During Group C)

| Priority | Fix Description | Target Files | Why It Matters |
|---|---|---|---|
| **P0 (High)** | Replace `pyproject.toml` dependency & Python constraint drift (`requires-python = ">=3.11,<3.14"` or `">=3.13"` matching runtime + add `pymupdf`, `fastembed`, `qdrant-client`, `onnxruntime`, `google-genai`, `pydantic`, `python-dotenv`, `shap`, `scikit-learn`, `pytest`; move optional geo deps to `[project.optional-dependencies]`). | `pyproject.toml`, `.python-version` | Prevents clean-environment installs from failing on Group B imports or Python 3.14 mismatches. |
| **P0 (High)** | Fix `RoadguardOrchestrator` singleton resource injection & concurrency: accept a shared `KnowledgeRetriever` (or Qdrant URL / singleton) instead of spawning embedded `QdrantClient` + ONNX + BM25 per request. | `registry.py`, `simulator.py`, `pipeline.py` | Prevents Qdrant `.lock` crashes and ~`1s+` reload overhead under Group C FastAPI concurrent requests. |
| **P1 (Medium-High)** | Wire `scenario_engine` (`B33–B37`) and `report_generator` (`B38–B39`) into both `ROADGUARD_TOOLS` and `RoadguardOrchestrator` (`scenario_comparison` counterfactual path + structured report requests), and unify `_exec_generate_risk_report` on `generate_accident_risk_report`. | `registry.py`, `intents.py`, `context_aggregator.py`, `pipeline.py` | Eliminates orphaned B33–B39 modules and duplicate risk-report schemas. |
| **P1 (Medium-High)** | Pass real `RetrievedChunk`s (and optional `embedding_service`) from `search_safety_guidelines` through to `validate_citations` in `pipeline.py` (remove `pseudo_backing`), and enforce `cit_val.metadata_all_valid` in `OrchestrationResult.status`. | `registry.py`, `pipeline.py` | Ensures orchestration-level citation validation genuinely checks retrieved chunk text & page bounds instead of circular excerpts. |
| **P2 (Medium)** | Move `_build_risk_engine` and `_compute_features_from_observation_window` out of `training/ml_runner.py` into `backend/app/ml/` (`accident_risk/inference.py`, `anomaly/features.py`) and import them cleanly. | `ml_runner.py`, `registry.py`, `simulator.py`, `pipeline.py` | Removes improper backend dependency on a `training/` CLI module. |
| **P2 (Medium)** | Call `dotenv.load_dotenv()` cleanly in `LLMProviderConfig.from_env()` (when `.env` exists) so `.env.example` workflows work out of the box. | `backend/app/llm/provider/config.py` | Fixes documented `.env` workflow for developers and Group C services. |
| **P3 (Low)** | Clean up missing `Tuple` import in `extractor.py`, update stale docstring in `test_b28_b32_orchestration.py`, and decide whether to install `pytesseract`/`paddleocr` if scanned PDFs are ever added to `data/knowledge/raw/`. | `extractor.py`, `test_b28_b32_orchestration.py` | Clean typing hygiene and accurate OCR readiness if corpus expands. |
