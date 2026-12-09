# ROADGUARD — Group B LLM & AI Orchestration Testing Report (`B21–B32`)

**Report Date:** 2026-12-08  
**Test Suites Executed:**
- [`backend/tests/llm/test_b21_b27_llm_tools.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/tests/llm/test_b21_b27_llm_tools.py)
- [`backend/tests/llm/test_llm_provider_comprehensive.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/tests/llm/test_llm_provider_comprehensive.py)
- [`backend/tests/intelligence/test_b28_b32_orchestration.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/tests/intelligence/test_b28_b32_orchestration.py)
- [`backend/tests/intelligence/test_orchestration_comprehensive.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/tests/intelligence/test_orchestration_comprehensive.py)

**Machine & Markdown Results:** [`reports/ai/llm_tool_test_results.json`](file:///e:/PROJECTS/ROADGUARD-1/reports/ai/llm_tool_test_results.json), [`reports/ai/llm_tool_test_results.md`](file:///e:/PROJECTS/ROADGUARD-1/reports/ai/llm_tool_test_results.md)

---

## 1. Executive Summary & Separation of Test Types

All **18** LLM and Orchestration tests (`B21–B32`) executed and passed after inspection without altering runtime orchestration/provider code or exposing API credentials:

| Execution Scope | Total | Passed | Failed | Skipped | Duration |
|---|---:|---:|---:|---:|---:|
| Offline Deterministic Suite (Mocked LLM + Real Local ML/SHAP/Qdrant) | 14 | **14** | 0 | 0 | `13.69 s` |
| Full Suite Including `4` Live `gemini-3.5-flash-lite` HTTPS Tests | 18 | **18** | 0 | 0 | `58.75 s` |

### Clear Distinction: Mocked vs. Live Gemini vs. Full End-to-End Verification
1. **Mocked / Deterministic Unit Tests (`14/14` passed):** Isolated credential absence, config bounds (`max_output_tokens`, `timeout_seconds`), HTTP `401/403` immediate fail (1 attempt, zero retries), HTTP `429` bounded retry (`LLMRateLimitError`), `503` (`LLMProviderUnavailableError`), `TimeoutError` (`LLMTimeoutError`), `400` context-window limit exception, malformed JSON/enum responses, all `5` prompt templates, all `9` Pydantic `extra="forbid"` tools & security blocks, mocked Qdrant outage in retrieval, intent disambiguation/fallbacks, cascading tool-error isolation, sensor follow-up memory, and false `Graph WaveNet` assumption rejection.
2. **Real Gemini Provider Smoke & Tool-Calling Tests (`2/2` live API passed):**
   - `test_real_gemini_live_tool_calling_integration`: Live `gemini-3.5-flash-lite` called `get_historical_accidents` (Delhi) & `get_weather_conditions` (`UNAVAILABLE`) via `run_controlled_assistant`.
   - `test_real_gemini_forecast_tool_calling_smoke`: Live `gemini-3.5-flash-lite` called `get_traffic_forecast` (`metr_la`, sensor `773869`, `15m`, `xgboost`) and grounded sensor `road_id=None`.
3. **Real End-to-End Orchestration Tests (`2/2` live API + Real ML + Real Qdrant passed):**
   - `test_real_gemini_orchestration_e2e`: Live 3-turn session combining RAG grounding (`search_safety_guidelines`), real XGBoost forecasting (`get_traffic_forecast`), and session-only follow-up recall.
   - `test_real_gemini_risk_shap_and_historical_orchestration_e2e`: Live 2-turn risk SHAP explanation (`NOT_CALIBRATED`, `[B]` + `[C]` separation) followed by MoRTH 2024 Delhi statistics (`[A]` measured records).

---

## 2. Verification Coverage by Task Area

### A. LLM Provider, Prompts & Response Validation (`B21–B24`)
- **Credentials & Error Taxonomy:** Confirmed missing keys fail with `EnvironmentError`/`LLMAuthenticationError`, `repr()` & `public_dict()` mask secrets cleanly, `403` fails on attempt `1`, `429` retries up to `1 + max_retries`, and context-limit `400` errors propagate as `LLMProviderUnavailableError`.
- **Malformed & Non-Compliant Outputs:** Confirmed empty strings, invalid JSON, array roots, invalid enum `status="MAYBE"`, dangling `[9]`, missing citations when retrieved sources exist, live `Graph WaveNet` claims, and false calibrated probability claims all fail `validate_llm_response(...)`.

### B. Controlled AI Tools & Security Boundaries (`B25–B27`)
- Verified schema definitions, required vs. optional parameters, invalid argument rejection, and execution across all **`9` tools** (`get_traffic_forecast`, `get_accident_risk`, `get_risk_explanation`, `get_historical_accidents`, `get_road_details`, `get_weather_conditions`, `search_safety_guidelines`, `compare_road_segments`, `generate_risk_report`).
- Confirmed arbitrary OS commands (`exec_bash`, `run_shell`), path traversal (`read_file`), SQL (`sql_query`), extra unexpected arguments (`extra="forbid"`), and infinite tool loops (`max_tool_rounds`) fail cleanly with structured `ERROR` envelopes without executing unsafe code.
- Confirmed missing-data behavior (`get_weather_conditions` -> `UNAVAILABLE`, blocked `graph_wavenet` -> `UNAVAILABLE`, unlisted MoRTH cities/states -> `UNAVAILABLE`, `road_id=None` + `road_geometry_status="UNAVAILABLE..."`).

### C. Intent, Orchestration, Grounding & Conversation Context (`B28–B32`)
- Verified all `6` intents + follow-up detection + ambiguous LLM disambiguation / fallback + unsupported queries (`Graph WaveNet`, `Mumbai` weather) + cascading tool `ERROR` isolation (`[G]` error without fabricated `[B]` predictions).
- Verified `[A]`–`[H]` compartment separation, sensor follow-up resolution (`773869` recalled on `"that sensor"`), cross-session isolation (`sess_a` vs `sess_b` / `brand_new_sess`), topic-shift cleanliness, and validator rejection when an assistant echoes unsupported `Graph WaveNet` assumptions.

---

## 3. Identified Implementation Defects & Operational Limitations (Observed Without Code Rewrites)

1. **`validator.py` Soft Enforcement on Unavailability & Anomaly False Claims (`B24`):**
   - `concealed_tool_unavailability` is emitted as `"WARNING"`, not `"ERROR"`, so an answer ignoring an `UNAVAILABLE` weather/tool result still passes `validate_llm_response().valid == True`.
   - Prompt instructions (`ROADGUARD_SYSTEM_PROMPT` & `anomaly_interpretation`) prohibit claiming `"confirmed crash"` / `"confirmed incident"` on anomaly outputs, **but** `validate_llm_response` has no explicit regex rejection for those strings.
2. **Circular `pseudo_backing` Citation Validation in [`pipeline.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/intelligence/orchestrator/pipeline.py#L470-L495) (`B20` / `B30`):**
   - `RoadguardOrchestrator` rebuilds `pseudo_backing` from truncated `Citation` objects (`<=180` chars) and checks `status = "OK" if resp_val.valid else "VALIDATION_FAILED"` without failing if `cit_val.metadata_all_valid` were `False`.
3. **Unwired Scenario & Report Modules in Orchestrator & Tool Registry (`B25`, `B28`, `B30`):**
   - `scenario_engine` (`B33–B37`) and `report_generator` (`B38–B39`) are not connected to `RoadguardOrchestrator` or `ROADGUARD_TOOLS`; `generate_risk_report` in `registry.py` produces a separate dict shape.
4. **Concurrency & Packaging Constraints:**
   - Per-call `KnowledgeRetriever()` instantiation opens embedded `QdrantClient` `.lock` on every `search_safety_guidelines` call (single-process limitation).
   - `LLMProviderConfig.from_env()` reads `os.environ` only and does not call `python-dotenv` (`load_dotenv()`) automatically on `.env` files.
   - [`registry.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/llm/tools/registry.py#L31) & [`pipeline.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/intelligence/orchestrator/pipeline.py#L32) import private helpers from `training/ml_runner.py`.
   - `SessionContextStore` holds `10`-turn history in process memory only (Group C must back with Redis/PostgreSQL for multi-worker deployments).
