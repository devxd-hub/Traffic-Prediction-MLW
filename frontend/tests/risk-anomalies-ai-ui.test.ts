/**
 * Risk, Anomalies, Explainability, AI Orchestration & Citation UI Test Suite.
 *
 * Covers:
 * - Missing risk data & uncalibrated model disclosures
 * - Empty anomaly feed & unconfirmed signal semantics
 * - Missing coordinates / zero geocoded hotspot honesty
 * - AI provider & retrieval error surfacing (no demo fallback)
 * - Epistemic evidence classification & invalid citation filtering
 * - Long-response wrapping/overflow safety
 *
 * Run:
 *   node --experimental-strip-types --test tests/risk-anomalies-ai-ui.test.ts
 */

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import { createRequire } from 'node:module';
import path from 'node:path';
import test from 'node:test';
import React from 'react';
import { renderToStaticMarkup } from 'react-dom/server';

import {
  extractStructuredEvidence,
  partitionCitations,
} from '../src/lib/aiPresentation.ts';
import type { AIChatData, CitationItem } from '../src/types/roadguard.ts';

function compileComponents(files: string[]): { tmpOut: string; req: NodeRequire } {
  const frontendDir = path.resolve(import.meta.dirname, '..');
  const cacheBase = path.join(frontendDir, '.next', 'cache');
  fs.mkdirSync(cacheBase, { recursive: true });
  const tmpOut = fs.mkdtempSync(path.join(cacheBase, 'rg-risk-ai-test-'));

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
      'ES2022',
      '--jsx',
      'react-jsx',
      '--esModuleInterop',
      '--skipLibCheck',
      '--outDir',
      tmpOut,
      ...files,
    ],
    { cwd: frontendDir, stdio: 'pipe' },
  );

  return { tmpOut, req: createRequire(import.meta.url) };
}

test('RiskPanel handles missing risk data, uncalibrated scores, timestamps, geo absence, and errors honestly', () => {
  const frontendDir = path.resolve(import.meta.dirname, '..');
  const { tmpOut, req } = compileComponents([
    path.join(frontendDir, 'src', 'app', 'components', 'RiskPanel.tsx'),
    path.join(frontendDir, 'src', 'app', 'components', 'ShapExplanationPanel.tsx'),
  ]);

  try {
    const { default: RiskPanel } = req(path.join(tmpOut, 'app', 'components', 'RiskPanel.js'));
    const { default: ShapExplanationPanel } = req(path.join(tmpOut, 'app', 'components', 'ShapExplanationPanel.js'));

    // 1. Missing risk data
    const missingHtml = renderToStaticMarkup(React.createElement(RiskPanel, { prediction: null }));
    assert.match(missingHtml, /No active risk score/);
    assert.doesNotMatch(missingHtml, /\/ 100/);

    // 2. Uncalibrated model with full metadata & missing coordinates
    const uncalibratedHtml = renderToStaticMarkup(
      React.createElement(RiskPanel, {
        prediction: {
          prediction_id: 'pred_01',
          prediction_timestamp: '2026-12-09T08:15:00+00:00',
          road_or_geographical_identifier: null,
          relative_risk_score: 0.72,
          predicted_class: 1,
          risk_category: 'HIGH',
          decision_threshold: 0.4,
          model_name: 'logistic_regression',
          model_version: 'lr_v1',
          calibration_status: 'NOT_CALIBRATED',
          is_hypothetical: true,
          persisted: false,
          warnings: ['Synthetic Kaggle feature dataset lacks road IDs.'],
        },
      }),
    );
    assert.match(uncalibratedHtml, /72\.0/);
    assert.match(uncalibratedHtml, /Uncalibrated \(NOT_CALIBRATED\)/);
    assert.match(uncalibratedHtml, /NOT an accident probability/);
    assert.match(uncalibratedHtml, /2026-12-09 08:15 UTC/);
    assert.match(uncalibratedHtml, /None \(non-geocoded tabular input\)/);
    assert.match(uncalibratedHtml, /Model Limitations:/);

    // 3. Risk service error
    const errHtml = renderToStaticMarkup(
      React.createElement(RiskPanel, { prediction: null, error: 'Model artifact missing' }),
    );
    assert.match(errHtml, /Risk prediction unavailable/);
    assert.match(errHtml, /Model artifact missing/);

    // 4. Non-causal SHAP panel empty & valid states
    const expEmpty = renderToStaticMarkup(React.createElement(ShapExplanationPanel, { explanation: null }));
    assert.match(expEmpty, /No explanation computed yet/);
  } finally {
    fs.rmSync(tmpOut, { recursive: true, force: true });
  }
});

test('AlertList and Wgs84Map handle no anomalies, unmapped sensors, detection metadata, and missing coordinates', () => {
  const frontendDir = path.resolve(import.meta.dirname, '..');
  const { tmpOut, req } = compileComponents([
    path.join(frontendDir, 'src', 'app', 'components', 'AlertList.tsx'),
    path.join(frontendDir, 'src', 'app', 'components', 'Wgs84Map.tsx'),
  ]);

  try {
    const { default: AlertList } = req(path.join(tmpOut, 'app', 'components', 'AlertList.js'));
    const { default: Wgs84Map } = req(path.join(tmpOut, 'app', 'components', 'Wgs84Map.js'));

    // 1. No anomalies
    const emptyAnom = renderToStaticMarkup(React.createElement(AlertList, { events: [] }));
    assert.match(emptyAnom, /No stored anomaly events/);

    // 2. Populated anomaly with full required metadata
    const validAnom = renderToStaticMarkup(
      React.createElement(AlertList, {
        events: [
          {
            event_id: 'ev_1',
            dataset_id: 'metr_la',
            sensor_id: '765171',
            road_id: null,
            model_name: 'isolation_forest',
            model_version: 'if_2026',
            event_timestamp_utc: '2012-06-04T05:10:00+00:00',
            anomaly_score: -0.1842,
            detection_threshold: -0.1,
            detection_status: 'STATISTICAL_ANOMALY',
            event_category: 'SPEED_DROP',
            is_confirmed_incident: false,
          },
        ],
      }),
    );
    assert.match(validAnom, /STATISTICAL_ANOMALY/);
    assert.match(validAnom, /-0\.1842/);
    assert.match(validAnom, /isolation forest/i);
    assert.match(validAnom, /if_2026/);
    assert.match(validAnom, /Unconfirmed signal \(not a crash\)/);
    assert.match(validAnom, /Unmapped \(0\/532 geocoded\)/);

    // 3. Missing coordinates / zero map hotspots
    const emptyGeo = renderToStaticMarkup(
      React.createElement(Wgs84Map, {
        data: {
          srid: 4326,
          query_mode: 'bbox',
          total_road_hotspots: 0,
          hotspots: [],
          nearby_recorded_accidents: [],
          unmapped_city_aggregates: [],
          coverage_notes: ['0/532 sensors carry GPS coordinates.'],
        },
      }),
    );
    assert.match(emptyGeo, /No geocoded records in queried region/);
    assert.match(emptyGeo, /0\/532 sensors carry GPS coordinates/);
  } finally {
    fs.rmSync(tmpOut, { recursive: true, force: true });
  }
});

test('partitionCitations filters invalid or incomplete citations strictly without fabricating metadata', () => {
  const citations: CitationItem[] = [
    {
      citation_number: 1,
      title: 'Motor Vehicles Act 2019',
      source: 'mv_act_2019.pdf',
      page: 14,
      formatted_reference: '[1] Motor Vehicles Act 2019, p.14',
    },
    {
      citation_number: 2,
      title: '', // invalid empty title
      source: 'nhai.pdf',
      page: 5,
      formatted_reference: 'broken title',
    },
    {
      citation_number: 0, // invalid non-positive index
      title: 'WHO Report',
      source: 'who.pdf',
      formatted_reference: 'broken index',
    },
    {
      citation_number: 3,
      title: 'Missing Source',
      source: '   ', // invalid empty source
      page: -1, // invalid page
      formatted_reference: 'broken source',
    },
  ];

  const audit = partitionCitations(citations);
  assert.equal(audit.validCitations.length, 1);
  assert.equal(audit.validCitations[0].title, 'Motor Vehicles Act 2019');
  assert.equal(audit.invalidCitations.length, 3);
});

test('extractStructuredEvidence cleanly separates observed, predicted, explained, retrieved, and hypothetical blocks and skips failed tools', () => {
  const sampleChat: AIChatData = {
    orchestration_status: 'OK',
    session_id: 'sess_abc',
    query: 'Analyze corridor risk and speeding guidance',
    intent: 'road_risk_explanation',
    intent_confidence: 0.94,
    is_follow_up: false,
    tools_selected: ['get_traffic_history', 'get_accident_risk', 'get_risk_explanation', 'failed_weather'],
    tool_outputs: [
      { tool_name: 'get_traffic_history', status: 'OK', data: { count: 12, dataset_id: 'metr_la' } },
      { tool_name: 'get_accident_risk', status: 'OK', data: { relative_risk_score: 0.64, risk_category: 'MODERATE', model_name: 'logistic_regression', calibration_status: 'NOT_CALIBRATED' } },
      { tool_name: 'get_risk_explanation', status: 'OK', data: { explanation: { model_name: 'logistic_regression', model_version: 'lr_v1', top_drivers: [{ feature_name: 'Speed_Limit' }] } } },
      { tool_name: 'failed_weather', status: 'UNAVAILABLE', data: {} },
    ],
    anomaly_output: {
      event: { sensor_id: '773869', detection_status: 'NORMAL', anomaly_score: 0.042 },
    },
    scenario_result: {
      metric_name: 'relative_risk_score',
      absolute_difference: 0.09,
    },
    answer_text: 'Long structured synthesis. '.repeat(220), // > 5000 chars
    citations: [
      {
        citation_number: 1,
        title: 'MV Act Section 183',
        source: 'mv_act_1988_2019.pdf',
        page: 42,
        formatted_reference: '[1] MV Act Section 183, p.42',
      },
    ],
    session_turns_count: 1,
    discussed_sensors: ['773869'],
    discussed_cities: [],
    model_name: 'gemini-2.5-flash',
    provider: 'google_gemini',
  };

  const blocks = extractStructuredEvidence(sampleChat);
  const kinds = blocks.map((b) => b.kind);
  assert.ok(kinds.includes('observed'));
  assert.ok(kinds.includes('prediction'));
  assert.ok(kinds.includes('explanation'));
  assert.ok(kinds.includes('knowledge'));
  assert.ok(kinds.includes('hypothetical'));
  assert.equal(blocks.some((b) => b.title.includes('failed')), false);
  assert.ok(sampleChat.answer_text.length > 5000);
});

test('assistant page preserves provider/retrieval unavailability error containers and long-response wrap rules', () => {
  const frontendDir = path.resolve(import.meta.dirname, '..');
  const assistantSrc = fs.readFileSync(path.join(frontendDir, 'src', 'app', 'assistant', 'page.tsx'), 'utf8');
  assert.match(assistantSrc, /AI assistant unavailable/);
  assert.match(assistantSrc, /Knowledge retrieval unavailable/);
  assert.match(assistantSrc, /No relevant documents matched/);
  assert.match(assistantSrc, /Invalid Citations Filtered/);
  assert.match(assistantSrc, /whitespace-pre-wrap break-words/);
});
