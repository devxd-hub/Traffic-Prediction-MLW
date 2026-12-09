# ROADGUARD — Group B Dependency & Integration Map (`B1–B40`)

This map traces **actual verified imports, data flows, shared singletons/locks, and disconnected edges** across ROADGUARD's Knowledge (`rag/`), LLM (`llm/`), Intelligence (`intelligence/`), ML (`ml/`, `explainability/`), and CLI (`training/`) layers as observed in source code.

---

## 1. End-to-End Dependency & Data Flow Diagram

```mermaid
flowchart TD
    %% External & Disk Sources
    RAW["data/knowledge/raw/* (7 PDFs)<br/>+ docs/ml/*.md (30 docs)"]
    META["data/knowledge/metadata/<br/>source_inventory.json, documents_metadata.json, quality_report.json"]
    PROC["data/knowledge/processed/<br/>(37 JSON bundles)"]
    CHUNKS["data/knowledge/chunks/chunks.json<br/>(1,849 TextChunks)"]
    EMB["data/knowledge/embeddings/<br/>vectors.npy + embedding_manifest.json"]
    QDRANT["data/knowledge/qdrant_db/<br/>collection: roadguard_knowledge (.lock)"]
    CSV["datasets/processed/<br/>indian_city_annual_risk_profile.csv<br/>road-accidents-2024-states*.csv<br/>sensor_metadata_inventory.csv"]
    ENV["os.environ<br/>(GEMINI_API_KEY / GOOGLE_API_KEY)<br/>NOTE: .env NOT auto-loaded"]

    %% Group B RAG Pipeline
    B1_B7["B1-B7 Ingestion & Extraction<br/>rag/ingestion/{sources,schemas,pipeline}.py<br/>rag/extraction/{extractor,cleaner}.py"]
    B8["B8 Chunking<br/>rag/chunking/chunker.py"]
    B9_B10["B9-B10 Embeddings<br/>rag/embeddings/embedder.py<br/>(BAAI/bge-small-en-v1.5 ONNX)"]
    B11_B15["B11-B15 Vector DB & Retrieval<br/>rag/retrieval/{vector_store,retriever}.py<br/>(Qdrant Cosine + BM25 RRF)"]
    B16["B16 Eval<br/>rag/retrieval/evaluation.py"]
    B17["B17 CrossEncoderReranker<br/>rag/reranking/reranker.py<br/>(DEFAULT DISABLED - standalone)"]
    B18["B18 Context Selection<br/>rag/reranking/context_selector.py"]
    B19_B20["B19-B20 Citations<br/>rag/citations/citation_manager.py"]

    %% Upstream ML & CLI Coupling
    ML["Group A ML & Explainability<br/>ml/traffic/inference.py<br/>ml/accident_risk/inference.py<br/>ml/anomaly/events.py<br/>explainability/explainer.py"]
    CLI_ML["training/ml_runner.py<br/>(_build_risk_engine,<br/>_compute_features_from_observation_window)"]

    %% LLM & Tool Layer
    PROV["B21-B24 LLM Provider & Prompts<br/>llm/provider/{config,client,prompts,validator}.py<br/>(gemini-3.5-flash-lite)"]
    TOOLS["B25/B27 AI Tools Registry<br/>llm/tools/registry.py<br/>(9 Pydantic extra=forbid tools)"]
    CTRL["B26 Controlled Tool Loop<br/>llm/tools/orchestrator.py<br/>(run_controlled_assistant)"]

    %% Intelligence Layer
    INTENT["B28 IntentClassifier<br/>intelligence/orchestrator/intents.py"]
    AGG["B29 AggregatedContextBundle<br/>context_aggregator.py ([A]-[H])"]
    MEM["B32 SessionContextStore<br/>session_memory.py"]
    ORCH["B30-B31 RoadguardOrchestrator<br/>intelligence/orchestrator/pipeline.py"]
    SCEN["B33-B37 Scenario Engine<br/>intelligence/scenario_engine/<br/>{schemas,modifier,simulator}.py"]
    REP["B38-B39 Report Generator<br/>intelligence/report_generator/<br/>{generator,validator}.py"]

    %% Verified Connections
    RAW --> B1_B7
    B1_B7 --> META
    B1_B7 --> PROC
    PROC --> B8 --> CHUNKS
    CHUNKS --> B9_B10 --> EMB
    CHUNKS --> B11_B15
    EMB --> B11_B15 --> QDRANT
    B11_B15 --> B16
    B11_B15 -.->|"benchmark only"| B17
    B11_B15 --> B18 --> B19_B20
    META -.->|"Tier-1 doc_id/page check"| B19_B20

    ENV --> PROV
    ML --> TOOLS
    CLI_ML -->|"private helper import"| TOOLS
    CSV --> TOOLS
    B11_B15 -->|"new KnowledgeRetriever() per call"| TOOLS
    B18 --> TOOLS
    B19_B20 --> TOOLS

    TOOLS --> CTRL
    PROV --> CTRL

    PROV --> INTENT
    TOOLS --> ORCH
    ML --> ORCH
    CLI_ML -->|"private helper import"| ORCH
    INTENT --> ORCH
    AGG --> ORCH
    MEM --> ORCH
    PROV --> ORCH
    B19_B20 -->|"pseudo_backing shortcut"| ORCH

    ML --> SCEN
    CLI_ML -->|"private helper import"| SCEN
    B11_B15 -->|"new KnowledgeRetriever() per call"| SCEN
    B18 --> SCEN
    B19_B20 --> SCEN

    SCEN --> REP
    B19_B20 --> REP
    META -.->|"validate_citations check"| REP

    %% Disconnected / Missing Edges
    ORCH -. "DISCONNECTED (should route counterfactuals)" .-> SCEN
    ORCH -. "DISCONNECTED (should export JSON/MD reports)" .-> REP
    TOOLS -. "DISCONNECTED (generate_risk_report uses custom dict)" .-> REP
```

---

## 2. Package-by-Package Dependency Matrix

| Package | Upstream Dependencies | Downstream Consumers | Integration Notes / Risks |
|---|---|---|---|
| `backend/app/rag/ingestion/` (`B1–B3`, `B7`) | `rag/schemas.py`, `rag/extraction/` | `rag/chunking/`, `rag/retrieval/vector_store.py`, `rag/citations/`, `training/rag_ingest.py` | Clean DAG; uses `docs/ml/*.md` in place cleanly. |
| `backend/app/rag/extraction/` (`B4–B6`) | `pymupdf 1.28.2`, stdlib `xml`/`zipfile`, optional `paddleocr`/`pytesseract` (absent) | `rag/ingestion/pipeline.py` | `Tuple` missing from `typing` import (`# type: ignore` in `extractor.py`); OCR packages absent (`NOT_INSTALLED`). |
| `backend/app/rag/chunking/` (`B8`) | `rag/ingestion/sources.py` | `rag/embeddings/`, `rag/retrieval/` | Clean, deterministic UUIDv5 `chunk_id` + `doc_id:sha256` dedup. |
| `backend/app/rag/embeddings/` (`B9–B10`) | `fastembed 0.9.1`, `onnxruntime 1.23.2`, `numpy`, `rag/chunking/` | `rag/retrieval/{vector_store,retriever}.py` | Re-instantiated inside every new `KnowledgeRetriever()`. |
| `backend/app/rag/retrieval/` (`B11–B16`) | `qdrant-client 1.20.0`, `rag/chunking/`, `rag/embeddings/` | `rag/reranking/`, `llm/tools/registry.py`, `intelligence/scenario_engine/simulator.py`, `training/rag_index_and_eval.py` | **Concurrency bottleneck:** embedded `QdrantClient` uses exclusive OS file lock on `data/knowledge/qdrant_db/`. |
| `backend/app/rag/reranking/` (`B17–B18`) | `fastembed.rerank.cross_encoder`, `rag/retrieval/retriever.py` | `context_selector` -> `llm/tools/registry.py`, `scenario_engine/simulator.py` | `select_context_chunks` active; `CrossEncoderReranker` disabled by default (`DEFAULT_RERANKER_ENABLED = False`) and disconnected from `KnowledgeRetriever`. |
| `backend/app/rag/citations/` (`B19–B20`) | `rag/ingestion/sources.py`, `rag/retrieval/retriever.py` | `llm/tools/registry.py`, `intelligence/orchestrator/pipeline.py`, `scenario_engine/simulator.py`, `report_generator/validator.py` | **Orchestrator flaw:** `pipeline.py` validates against `pseudo_backing` rather than real `RetrievedChunk`s. |
| `backend/app/llm/provider/` (`B21–B24`) | `google-genai 1.67.0`, `pydantic 2.12.5`, `os.environ` | `llm/tools/{registry,orchestrator}.py`, `intelligence/orchestrator/{intents,pipeline}.py` | Reads `os.environ` directly without calling `python-dotenv`. |
| `backend/app/llm/tools/` (`B25–B27`) | `llm/provider/`, `backend/app/ml/`, `backend/app/explainability/`, `rag/`, **`training/ml_runner.py`** | `llm/tools/orchestrator.py`, `intelligence/orchestrator/pipeline.py` | Dual orchestrators (`run_controlled_assistant` vs `RoadguardOrchestrator`); lacks B33–B39 tools; leaks `_build_risk_engine` dependency on `training/`. |
| `backend/app/intelligence/orchestrator/` (`B28–B32`) | `llm/provider/`, `llm/tools/registry.py`, `ml/anomaly/`, `explainability/`, `rag/citations/`, **`training/ml_runner.py`** | Test suites (`test_b28_b32_*`, `test_b33_b39_*`), future Group C FastAPI routers | Clean `[A]`–`[H]` separation & session isolation, **but disconnected from `scenario_engine` & `report_generator`**. |
| `backend/app/intelligence/scenario_engine/` (`B33–B37`) | `data/preprocessing/`, `ml/{traffic,accident_risk}/`, `explainability/`, `rag/`, **`training/ml_runner.py`** | `intelligence/report_generator/generator.py` *(only)* | Standalone working engine; **unwired from `RoadguardOrchestrator` and `ROADGUARD_TOOLS`**. |
| `backend/app/intelligence/report_generator/` (`B38–B39`) | `intelligence/scenario_engine/`, `rag/citations/`, `rag/ingestion/sources.py`, `rag/retrieval/` | Standalone callers & `test_b33_b39_scenario_reporting.py` | **Unwired from `RoadguardOrchestrator` & `ROADGUARD_TOOLS`**; `registry.py::generate_risk_report` duplicates risk reporting separately. |
