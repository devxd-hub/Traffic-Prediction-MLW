/**
 * ROADGUARD Frontend API Client & Live Backend Integration Test Suite (C30–C39).
 *
 * Run unit tests:
 *   node --experimental-strip-types --test tests/api-client-and-integration.test.ts
 * Run against live FastAPI server:
 *   ROADGUARD_LIVE_API_URL=http://127.0.0.1:<port>/api/v1 node --experimental-strip-types --test tests/api-client-and-integration.test.ts
 */

import assert from 'node:assert/strict';
import test from 'node:test';

import {
  ApiClientError,
  apiRequest,
  clearAuthToken,
  fetchAnomalyEvents,
  fetchCurrentUser,
  fetchHealth,
  fetchRiskHotspots,
  fetchRiskSamples,
  fetchTrafficHistory,
  fetchTrafficSensors,
  fetchTrafficWindow,
  getAuthToken,
  loginUser,
  logoutUser,
  postAiChat,
  postAnomalyDetect,
  postKnowledgeSearch,
  postReportGenerate,
  postRiskExplain,
  postRiskPredict,
  postScenarioSimulate,
  postTrafficForecast,
  registerUser,
  resolveApiBaseUrl,
  setAuthToken,
} from '../src/lib/api.ts';

const BASELINE_RISK_12 = {
  Weather: 'Clear',
  Road_Type: 'Highway',
  Time_of_Day: 'Night',
  Traffic_Density: 1.0,
  Speed_Limit: 100.0,
  Number_of_Vehicles: 12.0,
  Driver_Alcohol: 0.0,
  Road_Condition: 'Dry',
  Vehicle_Type: 'Car',
  Driver_Age: 32.0,
  Driver_Experience: 8.0,
  Road_Light_Condition: 'No Light',
};

const VALID_RISK_INPUT = {
  model_id: 'logistic_regression' as const,
  ...BASELINE_RISK_12,
};

// ==============================================================================
// 1. UNIT TESTS — API CLIENT, AUTH TOKENS, TIMEOUTS & ERROR PARSING (C30–C31)
// ==============================================================================

test('C30 API client base URL resolution and token lifecycle', () => {
  assert.equal(resolveApiBaseUrl('http://127.0.0.1:8000/api/v1///'), 'http://127.0.0.1:8000/api/v1');
  assert.equal(resolveApiBaseUrl('http://127.0.0.1:8000'), 'http://127.0.0.1:8000/api/v1');
  assert.equal(resolveApiBaseUrl('http://localhost:8000/'), 'http://localhost:8000/api/v1');
  clearAuthToken();
  assert.equal(getAuthToken(), null);
  setAuthToken('  tok_sample_123  ');
  assert.equal(getAuthToken(), 'tok_sample_123');
  clearAuthToken();
  assert.equal(getAuthToken(), null);
});

test('C30 API client attaches Bearer header, serializes queries, and parses ErrorResponse', async () => {
  const originalFetch = globalThis.fetch;
  let capturedUrl = '';
  let capturedAuth = '';

  globalThis.fetch = (async (input: RequestInfo | URL, init?: RequestInit) => {
    capturedUrl = String(input);
    capturedAuth = String((init?.headers as Record<string, string>)?.Authorization ?? '');
    if (capturedUrl.includes('/fail-422')) {
      return new Response(
        JSON.stringify({
          success: false,
          status: 'ERROR',
          error: {
            code: 'VALIDATION_ERROR',
            message: 'Invalid sensor filter',
            status_code: 422,
            details: [{ loc: 'query.sensor_id', msg: 'invalid' }],
          },
          meta: { api_version: 'v1', timestamp_utc: '2026-12-09T06:00:00Z' },
        }),
        { status: 422, headers: { 'Content-Type': 'application/json' } },
      );
    }
    return new Response(
      JSON.stringify({
        success: true,
        status: 'OK',
        data: { count: 0, filters: {}, records: [], coverage_notes: [] },
        meta: { api_version: 'v1', timestamp_utc: '2026-12-09T06:00:00Z' },
      }),
      { status: 200, headers: { 'Content-Type': 'application/json' } },
    );
  }) as typeof fetch;

  try {
    setAuthToken('jwt.abc.xyz');
    const okRes = await fetchTrafficHistory(
      { dataset_id: 'metr_la', sensor_id: undefined, limit: 10 },
      { baseUrl: 'http://mock.local/api/v1' },
    );
    assert.equal(okRes.success, true);
    assert.equal(capturedUrl, 'http://mock.local/api/v1/traffic/history?dataset_id=metr_la&limit=10');
    assert.equal(capturedAuth, 'Bearer jwt.abc.xyz');

    await assert.rejects(
      () => apiRequest('/fail-422', { baseUrl: 'http://mock.local/api/v1' }),
      (err: unknown) =>
        err instanceof ApiClientError &&
        err.statusCode === 422 &&
        err.code === 'VALIDATION_ERROR' &&
        err.details.length === 1,
    );
  } finally {
    clearAuthToken();
    globalThis.fetch = originalFetch;
  }
});

test('C30 API client enforces timeout and network error wrapping', async () => {
  const originalFetch = globalThis.fetch;
  globalThis.fetch = ((_input: RequestInfo | URL, init?: RequestInit) =>
    new Promise((_resolve, reject) => {
      init?.signal?.addEventListener('abort', () => {
        reject(new DOMException('Aborted', 'AbortError'));
      });
    })) as typeof fetch;

  try {
    await assert.rejects(
      () => apiRequest('/slow', { baseUrl: 'http://mock.local/api/v1', timeoutMs: 25 }),
      (err: unknown) =>
        err instanceof ApiClientError && err.code === 'REQUEST_TIMEOUT' && err.isTimeout === true && err.statusCode === 408,
    );
  } finally {
    globalThis.fetch = originalFetch;
  }
});

// ==============================================================================
// 2. LIVE BACKEND INTEGRATION TESTS (EXERCISES ACTUAL RUNNING FASTAPI BACKEND)
// ==============================================================================

const liveBaseUrl = process.env.ROADGUARD_LIVE_API_URL;

test(
  'C30–C39 live backend integration across Health, Auth, Traffic, Risk/Hotspots/SHAP/Anomalies, RAG/AI, Scenarios & Reports',
  { skip: !liveBaseUrl },
  async () => {
    const opts = { baseUrl: liveBaseUrl! };
    clearAuthToken();

    // 1. Health & Readiness
    const health = await fetchHealth(opts);
    assert.equal(health.success, true);
    assert.ok(health.data && health.data.components.length >= 3);

    // 2. C26 Auth lifecycle through frontend API client
    const email = `fe_test_${Date.now()}@roadguard.local`;
    const reg = await registerUser(
      { email, full_name: 'Frontend E2E User', password: 'FrontendUser!2026' },
      opts,
    );
    assert.equal(reg.data?.role, 'user');

    const tok = await loginUser({ email, password: 'FrontendUser!2026' }, opts);
    assert.ok(tok.data?.access_token);
    assert.equal(getAuthToken(), tok.data?.access_token);

    const me = await fetchCurrentUser(opts);
    assert.equal(me.data?.email, email);

    // 3. C32 Traffic forecast + history
    const fc = await postTrafficForecast(
      { dataset_id: 'metr_la', model: 'xgboost', horizon_minutes: 15, sensor_id: '773869', persist: true },
      opts,
    );
    assert.equal(fc.data?.target_unit, 'mph');
    assert.equal(fc.data?.persisted, true);

    const hist = await fetchTrafficHistory({ dataset_id: 'metr_la', sensor_id: '773869', limit: 10 }, opts);
    assert.ok((hist.data?.count ?? 0) >= 1);

    const sens = await fetchTrafficSensors({ dataset_id: 'metr_la', limit: 10 }, opts);
    assert.equal(sens.data?.geocoded_count, 0);
    assert.ok((sens.data?.count ?? 0) >= 1);

    const win = await fetchTrafficWindow({ dataset_id: 'metr_la', sensor_id: '773869', test_index: 0 }, opts);
    assert.equal(win.data?.steps.length, 12);

    const samp = await fetchRiskSamples({ limit: 3 }, opts);
    assert.equal(samp.data?.samples.length, 3);

    // 4. C33, C34, C35, C36 Risk + Hotspots Map + SHAP + Anomalies
    const rk = await postRiskPredict(VALID_RISK_INPUT, opts);
    assert.equal(rk.data?.is_hypothetical, true);
    assert.ok(rk.data?.calibration_status.includes('NOT_CALIBRATED'));

    const exp = await postRiskExplain(VALID_RISK_INPUT, opts);
    assert.equal(exp.data?.is_causal, false);
    assert.ok((exp.data?.explanation.top_drivers.length ?? 0) >= 1);

    const hot = await fetchRiskHotspots(
      { min_lat: 8.0, min_lon: 68.0, max_lat: 35.0, max_lon: 97.0, include_city_aggregates: true },
      opts,
    );
    assert.equal(hot.data?.srid, 4326);
    assert.ok((hot.data?.total_road_hotspots ?? 0) + (hot.data?.nearby_recorded_accidents.length ?? 0) >= 1);

    const anom = await postAnomalyDetect(
      { dataset_id: 'metr_la', sensor_id: '773869', test_index: 0, persist: true },
      opts,
    );
    assert.equal(anom.data?.is_confirmed_incident, false);
    assert.equal(anom.data?.persisted, true);

    const evs = await fetchAnomalyEvents({ dataset_id: 'metr_la', sensor_id: '773869' }, opts);
    assert.ok((evs.data?.count ?? 0) >= 1);

    // 5. C37 Knowledge search (including canonical category filter) + AI Chat (expect 503 if GEMINI_API_KEY unconfigured)
    const kb = await postKnowledgeSearch(
      { query: 'Motor Vehicles Act speed limits penalty', top_k: 3, category: 'laws_and_regulations' },
      opts,
    );
    assert.ok((kb.data?.total_hits ?? 0) >= 1);
    assert.ok((kb.data?.citations.length ?? 0) >= 1);

    try {
      const chatRes = await postAiChat({ message: 'Find MV Act speeding rules' }, opts);
      assert.ok(chatRes.data?.answer_text);
    } catch (err) {
      // Without GEMINI_API_KEY in test env, backend must return clean 503 SERVICE_UNAVAILABLE
      assert.ok(err instanceof ApiClientError && err.statusCode === 503 && err.code === 'SERVICE_UNAVAILABLE');
    }

    // 6. C38 Scenario comparison & C39 Report generation
    const sim = await postScenarioSimulate(
      {
        scenario_type: 'increased_rainfall',
        domain: 'accident_risk',
        model_id: 'logistic_regression',
        baseline_input: BASELINE_RISK_12,
        include_explanation: true,
        include_knowledge: false,
      },
      opts,
    );
    assert.equal(sim.data?.is_hypothetical, true);
    assert.ok(sim.data && sim.data.feature_changes.length >= 1);

    const rep = await postReportGenerate(
      {
        report_type: 'traffic_forecasting',
        forecast_request: { dataset_id: 'metr_la', model: 'xgboost', horizon_minutes: 15, sensor_id: '773869' },
        include_markdown: true,
      },
      opts,
    );
    assert.equal(rep.data?.validation.valid, true);
    assert.ok(rep.data?.markdown?.includes('# ROADGUARD Traffic Speed Forecast Report'));

    // 7. C26 Logout invalidates token cleanly
    const out = await logoutUser(opts);
    assert.equal(out.data?.revoked, true);
    assert.equal(getAuthToken(), null);
  },
);
