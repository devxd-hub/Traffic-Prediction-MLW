# ROADGUARD — Group B LLM & Orchestration Test Results (`B21–B32`)

**Generated At (UTC):** `2026-12-08T15:13:10.623752+00:00`
**Provider / Model:** `gemini` / `gemini-3.5-flash-lite` (`google-genai 1.67.0`)

## 1. Execution Summary
| Scope | Total | Passed | Failed | Skipped |
|---|---:|---:|---:|---:|
| Offline Mocked / Unit + Local ML/RAG | 14 | 14 | 0 | 0 |
| Live `gemini-3.5-flash-lite` API & E2E | 4 | 4 | 0 | 0 |
| **Combined B21–B32 Suite** | **18** | **18** | **0** | **0** |

## 2. Per-Test Ledger
| Test Case | Layer | Execution Mode | Status | Duration (s) |
|---|---|---|---|---:|
| `test_provider_config_and_error_classification` | `llm_provider_and_tools` | `mocked_or_unit_with_local_ml_rag` | **PASSED** | 0.003 |
| `test_prompt_construction_and_response_validation` | `llm_provider_and_tools` | `mocked_or_unit_with_local_ml_rag` | **PASSED** | 0.001 |
| `test_all_nine_tools_execution_and_validation_and_unavailable_paths` | `llm_provider_and_tools` | `mocked_or_unit_with_local_ml_rag` | **PASSED** | 3.364 |
| `test_controlled_tool_calling_workflow_mocked_and_failure_handling` | `llm_provider_and_tools` | `mocked_or_unit_with_local_ml_rag` | **PASSED** | 0.731 |
| `test_real_gemini_live_tool_calling_integration` | `llm_provider_and_tools` | `real_gemini_live` | **PASSED** | 5.491 |
| `test_unit_provider_retry_classification_secrets_and_context_limits` | `llm_provider_and_tools` | `mocked_or_unit_with_local_ml_rag` | **PASSED** | 1.002 |
| `test_unit_prompts_all_task_types_and_malformed_response_validation` | `llm_provider_and_tools` | `mocked_or_unit_with_local_ml_rag` | **PASSED** | 0.001 |
| `test_unit_all_nine_tools_schema_edge_cases_and_security_boundaries` | `llm_provider_and_tools` | `mocked_or_unit_with_local_ml_rag` | **PASSED** | 1.563 |
| `test_unit_controlled_tool_loop_blocks_dangerous_calls_and_max_rounds` | `llm_provider_and_tools` | `mocked_or_unit_with_local_ml_rag` | **PASSED** | 0.009 |
| `test_real_gemini_forecast_tool_calling_smoke` | `llm_provider_and_tools` | `real_gemini_live` | **PASSED** | 8.188 |
| `test_intent_classifier_all_categories_and_llm_disambiguation` | `intent_and_orchestration` | `mocked_or_unit_with_local_ml_rag` | **PASSED** | 0.003 |
| `test_orchestration_representative_queries_with_real_ml_rag_and_context_separation` | `intent_and_orchestration` | `mocked_or_unit_with_local_ml_rag` | **PASSED** | 2.012 |
| `test_missing_data_validation_failure_and_provider_error_handling` | `intent_and_orchestration` | `mocked_or_unit_with_local_ml_rag` | **PASSED** | 1.473 |
| `test_real_gemini_orchestration_e2e` | `intent_and_orchestration` | `real_gemini_live` | **PASSED** | 15.502 |
| `test_unit_intent_ambiguous_fallback_and_unsupported_requests` | `intent_and_orchestration` | `mocked_or_unit_with_local_ml_rag` | **PASSED** | 0.008 |
| `test_unit_cascading_tool_failure_does_not_fabricate_ok_prediction` | `intent_and_orchestration` | `mocked_or_unit_with_local_ml_rag` | **PASSED** | 0.002 |
| `test_unit_grounding_followups_irrelevant_history_conflict_and_false_assumptions` | `intent_and_orchestration` | `mocked_or_unit_with_local_ml_rag` | **PASSED** | 0.774 |
| `test_real_gemini_risk_shap_and_historical_orchestration_e2e` | `intent_and_orchestration` | `real_gemini_live` | **PASSED** | 13.709 |

## 3. Defects & Limitations Noted During Audit
- validator.py (B24): concealed_tool_unavailability is emitted as WARNING rather than ERROR, and anomaly false-claim phrases ('confirmed incident'/'confirmed crash') lack an explicit validator regex.
- pipeline.py (B20/B30): RoadguardOrchestrator builds circular pseudo_backing from truncated Citation excerpts instead of raw RetrievedChunk objects, and ignores cit_val.metadata_all_valid in OrchestrationResult.status.
- pipeline.py & registry.py (B25/B28/B30): scenario_engine (B33-B37) and report_generator (B38-B39) remain unwired from ROADGUARD_TOOLS and RoadguardOrchestrator.
- registry.py & simulator.py: Per-call KnowledgeRetriever() instantiation opens embedded Qdrant .lock per request (concurrency hazard for Group C) and imports private helpers from training/ml_runner.py.
- config.py (B22): LLMProviderConfig.from_env() reads os.environ directly without auto-loading .env via python-dotenv.
- B26 vs B30 dual architecture: run_controlled_assistant (multi-turn Gemini function calling) and RoadguardOrchestrator (IntentClassifier + Python tools + single-turn synthesis) operate separately.
