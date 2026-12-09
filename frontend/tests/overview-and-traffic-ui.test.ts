/**
 * Overview & Traffic Intelligence UI, Chart Series, Cache & Responsive Layout Test Suite.
 *
 * Run:
 *   node --experimental-strip-types --test tests/overview-and-traffic-ui.test.ts
 */

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import test from 'node:test';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

import { clearQueryCache, fetchWithQueryCache, getCacheTimestampUtc } from '../src/lib/queryCache.ts';
import {
  buildObservedAndForecastSeries,
  buildWindowForecastSeries,
  formatAxisTime,
  formatShortUtcTime,
  summarizeTrafficHistory,
} from '../src/lib/trafficSeries.ts';
import type { TrafficForecastData, TrafficHistoryRecord } from '../src/types/roadguard.ts';

function makeRecord(overrides: Partial<TrafficHistoryRecord> = {}): TrafficHistoryRecord {
  return {
    observation_id: 1,
    dataset_id: 'metr_la',
    sensor_id: '773869',
    road_id: null,
    observed_at_utc: '2012-06-04T04:45:00+00:00',
    traffic_speed_mph: 64.5,
    measurement_unit: 'mph',
    source_name: 'metr_la_test.npz',
    is_outage_zero: false,
    latitude: null,
    longitude: null,
    srid: 4326,
    metadata: {},
    ...overrides,
  };
}

function makeForecast(overrides: Partial<TrafficForecastData> = {}): TrafficForecastData {
  return {
    prediction_id: 'fc_test_1',
    dataset_id: 'metr_la',
    sensor_id: '773869',
    road_id: null,
    model_name: 'xgboost',
    model_version: 'xgb_v1',
    forecast_horizon_minutes: 15,
    predicted_value: 61.25,
    target_unit: 'mph',
    prediction_timestamp: '2026-12-09T06:00:00+00:00',
    forecast_timestamp: '2012-06-04T05:00:00+00:00',
    prediction_status: 'OK',
    persisted: false,
    warnings: [],
    ...overrides,
  };
}

// ==============================================================================
// 1. DATA INTEGRITY, MISSING OBSERVATIONS & SENSOR ISOLATION TESTS
// ==============================================================================

test('summarizeTrafficHistory preserves missing/invalid speeds and selects chronological latest valid reading', () => {
  const records = [
    makeRecord({ observation_id: 2, observed_at_utc: '2012-06-04T04:50:00+00:00', traffic_speed_mph: null }),
    makeRecord({ observation_id: 1, observed_at_utc: '2012-06-04T04:45:00+00:00', traffic_speed_mph: 62.1 }),
    makeRecord({ observation_id: 3, observed_at_utc: '2012-06-04T04:55:00+00:00', traffic_speed_mph: 58.4 }),
    makeRecord({
      observation_id: 4,
      observed_at_utc: '2012-06-04T05:00:00+00:00',
      traffic_speed_mph: -3, // invalid negative treated as missing, never clamped to 0
    }),
  ];

  const summary = summarizeTrafficHistory(records);
  assert.equal(summary.totalRows, 4);
  assert.equal(summary.validRows, 2);
  assert.equal(summary.missingRows, 2);
  assert.equal(summary.latestValidSpeedMph, 58.4);
  assert.equal(summary.latestObservedAtUtc, '2012-06-04T04:55:00+00:00');
  assert.equal(summary.oldestObservedAtUtc, '2012-06-04T04:45:00+00:00');
});

test('buildObservedAndForecastSeries separates observed and forecast series cleanly without turning nulls into 0', () => {
  const records = [
    makeRecord({ observed_at_utc: '2012-06-04T04:45:00+00:00', traffic_speed_mph: 65.0 }),
    makeRecord({ observed_at_utc: '2012-06-04T04:50:00+00:00', traffic_speed_mph: null }),
    makeRecord({ observed_at_utc: '2012-06-04T04:55:00+00:00', traffic_speed_mph: 63.0 }),
  ];
  const fc = makeForecast({ predicted_value: 60.5 });

  const { points, forecastAttached, mixedSourcesBlocked } = buildObservedAndForecastSeries(records, fc);
  assert.equal(mixedSourcesBlocked, false);
  assert.equal(forecastAttached, true);
  assert.equal(points.length, 4);

  // Null stays null (never 0)
  assert.equal(points[1].observedSpeed, null);
  assert.equal(points[1].isMissing, true);

  // Last observed point anchors dashed forecast trajectory, forecast point has observedSpeed = null
  assert.equal(points[2].observedSpeed, 63);
  assert.equal(points[2].forecastSpeed, 63);
  assert.equal(points[3].observedSpeed, null);
  assert.equal(points[3].forecastSpeed, 60.5);
  assert.equal(points[3].timeLabel, '+15m');
});

test('buildObservedAndForecastSeries refuses mixed sensors/datasets and mismatched sensor forecasts', () => {
  const mixedSensors = [
    makeRecord({ sensor_id: '773869' }),
    makeRecord({ sensor_id: '765171' }),
  ];
  const mixedRes = buildObservedAndForecastSeries(mixedSensors, makeForecast());
  assert.equal(mixedRes.mixedSourcesBlocked, true);
  assert.equal(mixedRes.points.length, 0);

  const singleSensor = [makeRecord({ dataset_id: 'metr_la', sensor_id: '773869' })];
  const wrongForecast = makeForecast({ dataset_id: 'pems_bay', sensor_id: '400001' });
  const mismatchRes = buildObservedAndForecastSeries(singleSensor, wrongForecast);
  assert.equal(mismatchRes.mixedSourcesBlocked, false);
  assert.equal(mismatchRes.forecastAttached, false);
  assert.equal(mismatchRes.points.length, 1);
});

test('buildWindowForecastSeries formats time labels consistently and links forecast horizon', () => {
  const pts = buildWindowForecastSeries(
    [
      { timestamp: '2012-06-04T04:45:00+00:00', traffic_speed: 61.0 },
      { timestamp: '2012-06-04T04:50:00+00:00', traffic_speed: 62.5 },
    ],
    makeForecast({ forecast_horizon_minutes: 30, predicted_value: 59.8 }),
    'metr_la',
    '773869',
  );
  assert.equal(pts.length, 3);
  assert.equal(pts[0].timeLabel, '04:45');
  assert.equal(pts[2].timeLabel, '+30m');
  assert.equal(pts[2].forecastSpeed, 59.8);
  assert.equal(formatAxisTime('bad-date'), 'bad-date');
  assert.equal(formatShortUtcTime(null), 'Unknown');
});

// ==============================================================================
// 2. QUERY CACHE DEDUPLICATION, TTL & FORCE REFRESH TESTS
// ==============================================================================

test('fetchWithQueryCache deduplicates concurrent calls, serves warm cache, and honors forceRefresh', async () => {
  clearQueryCache('unit:');
  let calls = 0;
  const fetcher = async () => {
    calls += 1;
    await new Promise((r) => setTimeout(r, 15));
    return { value: calls };
  };

  const [a, b] = await Promise.all([
    fetchWithQueryCache('unit:k1', fetcher, { ttlMs: 5000 }),
    fetchWithQueryCache('unit:k1', fetcher, { ttlMs: 5000 }),
  ]);
  assert.equal(calls, 1);
  assert.equal(a.data.value, 1);
  assert.equal(b.data.value, 1);
  assert.ok(getCacheTimestampUtc('unit:k1'));

  const warm = await fetchWithQueryCache('unit:k1', fetcher, { ttlMs: 5000 });
  assert.equal(calls, 1);
  assert.equal(warm.fromCache, true);

  const forced = await fetchWithQueryCache('unit:k1', fetcher, { ttlMs: 5000, forceRefresh: true });
  assert.equal(calls, 2);
  assert.equal(forced.fromCache, false);
  assert.equal(forced.data.value, 2);
  clearQueryCache('unit:');
});

// ==============================================================================
// 3. CHART & METRIC COMPONENT RENDERING (LOADING, EMPTY, ERROR, VALID)
// ==============================================================================

test('TrafficChart, TrafficForecastChart & MetricCard render loading, empty, error, and valid states without synthetic data', () => {
  const frontendDir = path.resolve(import.meta.dirname, '..');
  const cacheBase = path.join(frontendDir, '.next', 'cache');
  fs.mkdirSync(cacheBase, { recursive: true });
  const tmpOut = fs.mkdtempSync(path.join(cacheBase, 'rg-ui-test-'));

  try {
    const tscBin = path.join(frontendDir, 'node_modules', 'typescript', 'bin', 'tsc');
    execFileSync(
      process.execPath,
      [
        tscBin,
        '--module',
        'commonjs',
        '--moduleResolution',
        'node',
        '--target',
        'ES2020',
        '--jsx',
        'react-jsx',
        '--esModuleInterop',
        '--skipLibCheck',
        '--outDir',
        tmpOut,
        path.join(frontendDir, 'src', 'app', 'components', 'TrafficChart.tsx'),
        path.join(frontendDir, 'src', 'app', 'components', 'TrafficForecastChart.tsx'),
        path.join(frontendDir, 'src', 'components', 'ui', 'Cards.tsx'),
      ],
      { cwd: frontendDir, stdio: 'pipe' },
    );

    const req = createRequire(import.meta.url);
    const { default: TrafficChart } = req(path.join(tmpOut, 'app', 'components', 'TrafficChart.js'));
    const { default: TrafficForecastChart } = req(path.join(tmpOut, 'app', 'components', 'TrafficForecastChart.js'));
    const { MetricCard } = req(path.join(tmpOut, 'components', 'ui', 'Cards.js'));

    // Loading state
    const loadingHtml = renderToStaticMarkup(
      React.createElement(TrafficChart, { records: [], loading: true }),
    );
    assert.match(loadingHtml, /role="status"/);
    assert.match(loadingHtml, /Loading historical traffic observations/);

    // Empty state (never renders fake numbers)
    const emptyHtml = renderToStaticMarkup(
      React.createElement(TrafficChart, { records: [], loading: false }),
    );
    assert.match(emptyHtml, /No stored traffic observations/);

    // Error state
    const errHtml = renderToStaticMarkup(
      React.createElement(TrafficChart, {
        records: [],
        error: 'Backend unreachable on port 8000',
      }),
    );
    assert.match(errHtml, /role="alert"/);
    assert.match(errHtml, /Backend unreachable on port 8000/);

    // Mixed-sensor protection in chart UI
    const mixedHtml = renderToStaticMarkup(
      React.createElement(TrafficChart, {
        records: [makeRecord({ sensor_id: '1' }), makeRecord({ sensor_id: '2' })],
      }),
    );
    assert.match(mixedHtml, /Mixed sensor series prevented/);

    // Valid chart with forecast + missing observation gap
    const validHtml = renderToStaticMarkup(
      React.createElement(TrafficChart, {
        records: [
          makeRecord({ observed_at_utc: '2012-06-04T04:45:00+00:00', traffic_speed_mph: 65.2 }),
          makeRecord({ observed_at_utc: '2012-06-04T04:50:00+00:00', traffic_speed_mph: null }),
        ],
        forecast: makeForecast({ predicted_value: 61.8 }),
        isStale: true,
      }),
    );
    assert.match(validHtml, /Observed Speed \(mph\)/);
    assert.match(validHtml, /XGBoost Forecast \(\+15m\)/);
    assert.match(validHtml, /1 missing observation\(s\) preserved as gaps/);
    assert.match(validHtml, /Cached \/ Stale/);

    // TrafficForecastChart states
    const fcEmpty = renderToStaticMarkup(
      React.createElement(TrafficForecastChart, { windowData: null, forecast: null }),
    );
    assert.match(fcEmpty, /No forecast trajectory available/);

    const fcValid = renderToStaticMarkup(
      React.createElement(TrafficForecastChart, {
        windowData: {
          dataset_id: 'metr_la',
          sensor_id: '773869',
          road_id: null,
          test_index: 0,
          data_source: 'metr_la_test.npz',
          measurement_unit: 'mph',
          steps: [{ timestamp: '2012-06-04T04:45:00+00:00', traffic_speed: 62.0 }],
        },
        forecast: makeForecast({ predicted_value: 60.4 }),
      }),
    );
    assert.match(fcValid, /12-Step Input Sequence \(mph\)/);
    assert.match(fcValid, /60\.40 mph/);

    // MetricCard unavailable state (never displays "0")
    const unavailableMetricHtml = renderToStaticMarkup(
      React.createElement(MetricCard, {
        title: 'Latest Risk Score',
        value: 'Unavailable',
        foot: 'No persisted score',
        icon: React.createElement('span', null, '!'),
      }),
    );
    assert.match(unavailableMetricHtml, /Unavailable/);
    assert.doesNotMatch(unavailableMetricHtml, />0<\/div>/);
  } finally {
    fs.rmSync(tmpOut, { recursive: true, force: true });
  }
});

// ==============================================================================
// 4. RESPONSIVE STYLESHEET & DESIGN TOKEN CONTRACT VERIFICATION
// ==============================================================================

test('globals.css and tokens.css define responsive breakpoints and editorial palette tokens', () => {
  const frontendDir = path.resolve(import.meta.dirname, '..');
  const globalsCss = fs.readFileSync(path.join(frontendDir, 'src', 'app', 'globals.css'), 'utf8');
  const tokensCss = fs.readFileSync(path.join(frontendDir, 'src', 'styles', 'tokens.css'), 'utf8');

  assert.match(tokensCss, /--rg-coral:\s*#FF4D4D/);
  assert.match(tokensCss, /--rg-cream:\s*#FFF4DE/);
  assert.match(tokensCss, /--rg-charcoal:\s*#202020/);
  assert.match(tokensCss, /--rg-white:\s*#FFFFFF/);

  assert.match(globalsCss, /@media \(max-width:\s*1100px\)/);
  assert.match(globalsCss, /@media \(max-width:\s*768px\)/);
  assert.match(globalsCss, /@media \(max-width:\s*480px\)/);
  assert.match(globalsCss, /@media \(prefers-reduced-motion:\s*reduce\)/);
});
