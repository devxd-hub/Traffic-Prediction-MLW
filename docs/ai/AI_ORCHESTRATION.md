# ROADGUARD — Group B AI Orchestration & Conversation Context (B28–B32)

**Target Directory:** [`backend/app/intelligence/orchestrator/`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/intelligence/orchestrator/__init__.py)  
**Primary Entry Point:** `RoadguardOrchestrator.handle_query(...)` in [`pipeline.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/intelligence/orchestrator/pipeline.py)  
**Test Suite:** [`backend/tests/intelligence/test_b28_b32_orchestration.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/tests/intelligence/test_b28_b32_orchestration.py)

---

## 1. Architecture Overview

`RoadguardOrchestrator` unifies Query Intent Classification (`B28`), Selective Tool & RAG Execution (`B13–B20`, `B25–B27`), Structured Context Aggregation (`B29`), Grounded LLM Generation & Validation (`B21–B24`, `B30–B31`), and Session-Isolated Memory (`B32`) into one auditable workflow:

```text
User Query (+ optional traffic/risk/anomaly payload + session_id)
  │
  ├─▶ 1. Entity Extraction (sensor IDs, MoRTH Indian cities, dataset, horizon)
  ├─▶ 2. IntentClassifier (rule-based + follow-up + optional LLM disambiguation)
  ├─▶ 3. Minimal Tool Selection (strictly relevant tools/anomaly explainer only)
  ├─▶ 4. Context Aggregation (strictly separated [A]–[H] epistemic blocks)
  ├─▶ 5. LLMProvider.generate(ROADGUARD_SYSTEM_PROMPT + task prompt + structured context)
  ├─▶ 6. Response Validation + Two-Tier Citation Validation
  └─▶ 7. Update ConversationSession (session-isolated history & last predictions)
```

---

## 2. Intent Categories & Tool Selection (`B28`)

Implemented in [`intents.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/intelligence/orchestrator/intents.py) (`IntentClassifier`, `SUPPORTED_INTENTS`):

| Intent | Typical User Request | Tools Invoked |
|---|---|---|
| `traffic_prediction` | *"Predict traffic for this observation."* | `get_traffic_forecast` (+ `get_weather_conditions` if asked) |
| `road_risk_explanation` (`risk_shap` / `risk_report`) | *"Explain this road's risk score."* | `get_risk_explanation` or `generate_risk_report` (or `get_road_details` + missing note if scenario absent) |
| `road_risk_explanation` (`anomaly_explanation`) | *"Why was this traffic observation flagged?"* | `AnomalyEventService` + `RoadguardExplainer.explain_anomaly_local` |
| `historical_analysis` | *"Show historical accident statistics in Delhi."* | `get_historical_accidents` or `get_road_details` or `get_weather_conditions` |
| `safety_guidance` | *"Find road-safety guidance about speeding."* | `search_safety_guidelines` (`top_k = 4`) |
| `scenario_comparison` | *"Compare these two road segments."* | `compare_road_segments` (`indian_cities` or `traffic_sensors`) |
| `general_road_safety` | *"Give me general information about road safety."* | `search_safety_guidelines` (`top_k = 3`) |
| *Follow-Up Recall* (`sub_focus = "previous_result"`) | *"What did the previous prediction show?"* | None (`[]`) — reads `ConversationSession` directly |

---

## 3. Structured Context Aggregation (`B29`)

[`context_aggregator.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/intelligence/orchestrator/context_aggregator.py) builds an `AggregatedContextBundle` with explicitly labeled compartments so models and telemetry are never conflated:

- `### [A] MEASURED OBSERVATIONS & HISTORICAL RECORDS` — MoRTH 2024 city/state crash records, verified sensor telemetry stats, segment comparisons.
- `### [B] ML MODEL PREDICTIONS & ANOMALY SCORES` — XGBoost predicted mph, uncalibrated `NOT_CALIBRATED` risk scores, `STATISTICAL_ANOMALY` / `SENSOR_OUTAGE_EXCLUDED` events.
- `### [C] MODEL EXPLANATIONS (SHAP Feature Attributions — Non-Causal)` — `standardize_explanation().to_rag_summary()` drivers.
- `### [D] RETRIEVED AUTHORITATIVE KNOWLEDGE FACTS` — Deduplicated B18 passages tagged `[1]`, `[2]`.
- `### [E] VERIFIED CITATIONS REGISTER` — Traceable B19 formatted references.
- `### [F] PRIOR SESSION CONVERSATION CONTEXT` — Relevant prior turn & artifact pointers (`B32`).
- `### [G] UNAVAILABLE DATA, BLOCKED MODELS & MISSING INPUTS` — Explicit gaps (`Graph WaveNet` A21 block, `weather` feed unavailable, missing 12-field scenario inputs).
- `### [H] HYPOTHESES, UNCERTAINTY & LIMITATION CAVEATS` — Non-causal, hypothetical-scenario, and unlabeled-telemetry disclaimers.

---

## 4. Conversation Context (`B32`)

Implemented in [`session_memory.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/intelligence/orchestrator/session_memory.py) (`SessionContextStore`, `ConversationSession`):
- Strictly isolated per `session_id` (zero cross-session memory leakage).
- Retains a bounded sliding window (`max_turns = 10`) of compact turn summaries, `discussed_sensors`, `discussed_cities`, `last_traffic_prediction`, `last_risk_prediction`, `last_anomaly_event`, `last_explanation`, `last_comparison`, `last_risk_report`, and `last_citations`.

---

## 5. Error Handling & Grounding Contracts

- **Provider Failures:** `LLMProviderError` maps cleanly to `OrchestrationResult(status="PROVIDER_ERROR")` without inventing answers.
- **Validation Rejections:** Responses missing required citations, referencing dangling `[N]`, failing JSON schema, or claiming live Graph WaveNet / calibrated probabilities fail cleanly with `status="VALIDATION_FAILED"`.
- **Integration Contracts:** Downstream Group C FastAPI routers import `RoadguardOrchestrator` and pass `session_id` + structured JSON inputs directly (`OrchestrationResult.to_dict()`).
