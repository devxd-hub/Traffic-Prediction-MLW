# ROADGUARD — Group B LLM Integration & Controlled Tool Calling (B21–B27)

**Packages:**
- LLM Provider, Prompts & Response Validator (`B21–B24`): [`backend/app/llm/provider/`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/llm/provider/__init__.py)
- AI Tools & Controlled Orchestrator (`B25–B27`): [`backend/app/llm/tools/`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/llm/tools/__init__.py)

**Environment Template:** [`.env.example`](file:///e:/PROJECTS/ROADGUARD-1/.env.example)  
**Test Suite:** [`backend/tests/llm/test_b21_b27_llm_tools.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/tests/llm/test_b21_b27_llm_tools.py)

---

## 1. Selected LLM Provider & Model (`B21–B22`)

- **Provider:** **`gemini`** (via `google-genai 1.67.0`)
- **Model:** **`gemini-3.5-flash-lite`** (`1M`-token context window, native JSON Schema function calling, zero local GPU VRAM required)
- **Selection Justification:**
  - Native JSON Schema function declarations and structured multi-turn tool calling (`types.Tool(function_declarations=[...])`).
  - `1M`-token context window handling multi-page MV Act / WHO / NHAI passages and SHAP JSON without truncation.
  - Zero local GPU VRAM requirements (runs cleanly alongside CPU-only ONNX `bge-small-en-v1.5`, `XGBoost`, and `Qdrant`).
  - Supported directly via environment variables (`GOOGLE_API_KEY` or `GEMINI_API_KEY`).

### Environment Variables ([`.env.example`](file:///e:/PROJECTS/ROADGUARD-1/.env.example))
- `ROADGUARD_LLM_PROVIDER=gemini`
- `ROADGUARD_LLM_MODEL=gemini-3.5-flash-lite`
- `GEMINI_API_KEY=...` *(or `GOOGLE_API_KEY`)* — never hardcoded; missing credentials fail loudly with `LLMAuthenticationError`
- `ROADGUARD_LLM_TIMEOUT_SEC=30.0`
- `ROADGUARD_LLM_MAX_RETRIES=2` *(bounded exponential backoff on `429` / `503` / timeouts; auth errors fail immediately)*
- `ROADGUARD_LLM_TEMPERATURE=0.2`
- `ROADGUARD_LLM_MAX_OUTPUT_TOKENS=1536`

---

## 2. Prompt Architecture (`B23`)

Implemented in [`prompts.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/llm/provider/prompts.py):
- **Master System Prompt (`ROADGUARD_SYSTEM_PROMPT`):** Enforces RAG grounding (`[1]`, `[2]`), mandatory tool invocation instead of hallucinating predictions, explicit separation of measured data vs. ML forecasts, `NOT_CALIBRATED` & non-causal SHAP warnings, and transparent reporting when tools return `UNAVAILABLE` or `ERROR`.
- **Task Prompts (`TASK_PROMPT_TEMPLATES`):** `general_road_safety`, `traffic_forecasting`, `accident_risk_interpretation`, `anomaly_interpretation`, and `knowledge_grounded`.

---

## 3. Response Validation (`B24`)

Implemented in [`validator.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/llm/provider/validator.py) (`validate_llm_response`, `StructuredAssistantResponse`):
- Rejects empty responses, malformed JSON, missing required fields (`answer`, `task_type`, `status`), malformed tool outputs, missing citations when retrieved citations were provided, dangling inline `[N]` markers, unsupported `Graph WaveNet` live-prediction claims, and misrepresentation of `NOT_CALIBRATED` risk scores as calibrated crash probabilities.

---

## 4. Available ROADGUARD AI Tools (`B25`)

All tools enforce strict Pydantic `ConfigDict(extra="forbid")` validation in [`registry.py`](file:///e:/PROJECTS/ROADGUARD-1/backend/app/llm/tools/registry.py):

| Tool | Backing ROADGUARD Module / Dataset | Honest Availability & Caveats |
|---|---|---|
| `get_traffic_forecast` | `TrafficForecastEngine` (`XGBoost`, `15/30/60m`) + `metr_la`/`pems_bay` | `OK` for `xgboost`; returns `UNAVAILABLE` for blocked `graph_wavenet` (`A21`); `road_id=None` |
| `get_accident_risk` | `AccidentRiskEngine` + `_build_risk_engine` (`logreg`/`rf`/`xgb`) | `OK`; explicit `NOT_CALIBRATED` relative propensity warning |
| `get_risk_explanation` | `RoadguardExplainer.explain_risk_local` + `standardize_explanation` | `OK`; SHAP drivers carry non-causal disclaimer |
| `get_historical_accidents` | `indian_city_annual_risk_profile.csv` (`50` cities) & MoRTH states CSV | `OK` for listed cities/states; `UNAVAILABLE` for unlisted locations |
| `get_road_details` | `sensor_metadata_inventory.csv` (`532` sensors) | `OK` for telemetry stats; `road_geometry_status=UNAVAILABLE` (`0/532` geocoded, `A14-A16` blocked) |
| `get_weather_conditions` | Audited dataset inventory | Always **`UNAVAILABLE`** (no live or historical weather API/feed integrated) |
| `search_safety_guidelines` | `KnowledgeRetriever` (Hybrid RRF Qdrant) + `select_context_chunks` + `generate_citations` | `OK`; returns cited chunks (`[1]`, `[2]`, ...) |
| `compare_road_segments` | `sensor_metadata_inventory.csv` / `indian_city_annual_risk_profile.csv` | `OK` for `>=2` verified sensor IDs or cities; `UNAVAILABLE` otherwise |
| `generate_risk_report` | Composes `get_accident_risk` + `get_risk_explanation` + optional city & RAG | `OK`; includes `NOT_CALIBRATED` & non-causal disclaimers |

---

## 5. Controlled Workflow & Security Restrictions (`B26–B27`)

```text
User Query
   └─▶ build_prompt_messages + ROADGUARD_SYSTEM_PROMPT + ToolDeclarations
          └─▶ LLM selects tool call(s)
                 └─▶ Closed allowlist check (`ROADGUARD_TOOLS`) + Pydantic `extra="forbid"`
                        └─▶ Executed in isolated backend handler -> `validate_tool_result_structure`
                               └─▶ Structured tool result fed back to LLM -> `validate_llm_response`
```

- **Security Guardrails:** Only the `9` explicitly registered functions may run; arbitrary code execution, filesystem browsing, shell commands, SQL/write operations, and unknown arguments are strictly rejected before execution.
- **Error Taxonomy:** `LLMAuthenticationError` (no retry), `LLMRateLimitError`, `LLMTimeoutError`, `LLMProviderUnavailableError`, plus per-tool `UNAVAILABLE` / `ERROR` envelopes.
