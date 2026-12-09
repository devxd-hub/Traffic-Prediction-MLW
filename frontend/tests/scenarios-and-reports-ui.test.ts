/**
 * Scenarios & Validated Reports Workspace UI & Contract Test Suite.
 *
 * Run:
 *   node --experimental-strip-types --test tests/scenarios-and-reports-ui.test.ts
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
  extractComparisonValues,
  getDefaultScenarioForDomain,
  isScenarioSupportedForDomain,
  validateScenarioParams,
} from '../src/lib/scenarioHelpers.ts';
import type { ReportGenerateData, ScenarioSimulateData } from '../src/types/roadguard.ts';

function compileComponents(files: string[]): { tmpOut: string; req: NodeRequire } {
  const frontendDir = path.resolve(import.meta.dirname, '..');
  const cacheBase = path.join(frontendDir, '.next', 'cache');
  fs.mkdirSync(cacheBase, { recursive: true });
  const tmpOut = fs.mkdtempSync(path.join(cacheBase, 'rg-scen-rep-test-'));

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

test('Scenario domain compatibility and parameter validation mirror Group B scenario_engine limits', () => {
  assert.equal(isScenarioSupportedForDomain('increased_rainfall', 'accident_risk'), true);
  assert.equal(isScenarioSupportedForDomain('increased_rainfall', 'traffic_forecasting'), false);
  assert.equal(isScenarioSupportedForDomain('increased_traffic_volume', 'traffic_forecasting'), false);
  assert.equal(isScenarioSupportedForDomain('reduced_road_speed', 'traffic_forecasting'), true);
  assert.equal(isScenarioSupportedForDomain('temporary_road_disruption', 'traffic_forecasting'), true);

  assert.equal(getDefaultScenarioForDomain('accident_risk'), 'increased_rainfall');
  assert.equal(getDefaultScenarioForDomain('traffic_forecasting'), 'reduced_road_speed');

  // Unsupported combination rejected cleanly
  assert.match(
    validateScenarioParams({ domain: 'traffic_forecasting', scenarioType: 'increased_rainfall' }) ?? '',
    /not supported/i,
  );

  // Invalid numerical ranges rejected cleanly
  assert.match(
    validateScenarioParams({
      domain: 'accident_risk',
      scenarioType: 'reduced_road_speed',
      speedLimitDelta: 10,
    }) ?? '',
    /strictly negative/i,
  );
  assert.match(
    validateScenarioParams({
      domain: 'traffic_forecasting',
      scenarioType: 'reduced_road_speed',
      speedMultiplier: 1.05,
    }) ?? '',
    /0\.10 and < 1\.00/i,
  );
  assert.match(
    validateScenarioParams({
      domain: 'traffic_forecasting',
      scenarioType: 'temporary_road_disruption',
      disruptionDropMph: 15,
      disruptionSteps: 20,
    }) ?? '',
    /between 1 and 12/i,
  );

  // Valid params return null
  assert.equal(
    validateScenarioParams({
      domain: 'traffic_forecasting',
      scenarioType: 'reduced_road_speed',
      speedMultiplier: 0.75,
    }),
    null,
  );
});

test('extractComparisonValues parses baseline/scenario values and omits non-numeric predictions cleanly', () => {
  const validSim = {
    is_hypothetical: true,
    scenario_config: {},
    domain: 'accident_risk',
    model_name: 'logistic_regression',
    model_version: 'lr_v1',
    baseline_observation: {},
    modified_hypothetical_input: {},
    feature_changes: [],
    baseline_prediction: { relative_risk_score: 0.41234 },
    scenario_prediction: { relative_risk_score: 0.625 },
    absolute_difference: 0.2127,
    percentage_difference: 51.6,
    metric_name: 'relative_risk_score',
    metric_unit: 'relative propensity [0..1]',
    baseline_explanation: null,
    scenario_explanation: null,
    supporting_knowledge_context: '',
    citations: [],
    uncertainty_and_limitations: [],
  } as ScenarioSimulateData;

  const parsed = extractComparisonValues(validSim);
  assert.equal(parsed.baselineValue, 0.4123);
  assert.equal(parsed.scenarioValue, 0.625);
  assert.equal(parsed.unitLabel, 'relative propensity [0..1]');

  const brokenSim = {
    ...validSim,
    baseline_prediction: {},
    scenario_prediction: { predicted_value: 'NaN' },
  };
  const missingParsed = extractComparisonValues(brokenSim);
  assert.equal(missingParsed.baselineValue, null);
  assert.equal(missingParsed.scenarioValue, null);
});

test('ScenarioComparisonChart and ReportDocumentView render clean document structure, validation warnings, and filter invalid citations', () => {
  const frontendDir = path.resolve(import.meta.dirname, '..');
  const { tmpOut, req } = compileComponents([
    path.join(frontendDir, 'src', 'app', 'components', 'ScenarioComparisonChart.tsx'),
    path.join(frontendDir, 'src', 'app', 'components', 'ReportDocumentView.tsx'),
  ]);

  try {
    const { default: ScenarioComparisonChart } = req(
      path.join(tmpOut, 'app', 'components', 'ScenarioComparisonChart.js'),
    );
    const { default: ReportDocumentView } = req(
      path.join(tmpOut, 'app', 'components', 'ReportDocumentView.js'),
    );

    // Chart hides cleanly when either value is missing
    assert.equal(
      renderToStaticMarkup(
        React.createElement(ScenarioComparisonChart, {
          baselineValue: null,
          scenarioValue: 0.6,
          unitLabel: 'propensity',
        }),
      ),
      '',
    );

    // Chart renders crisp comparison heading & unit when values present
    const chartHtml = renderToStaticMarkup(
      React.createElement(ScenarioComparisonChart, {
        baselineValue: 61.5,
        scenarioValue: 49.2,
        unitLabel: 'mph',
      }),
    );
    assert.match(chartHtml, /Baseline vs\. Hypothetical Output \(mph\)/);

    // ReportDocumentView handles valid report + warning issues + invalid citation omission
    const sampleReport: ReportGenerateData = {
      report: {
        report_id: 'rep_12345678',
        report_type: 'traffic_forecasting',
        title: 'ROADGUARD Traffic Speed Forecast Report',
        generated_at_utc: '2026-12-09T09:00:00+00:00',
        model_name: 'xgboost',
        model_version: 'xgb_2026',
        prediction_identifier: 'pred_99',
        sections: {
          overview: 'Short-term speed projection computed from real METR-LA sensor observations.',
          limitations: ['0/532 loop detectors carry GPS coordinates.'],
        },
        citations: [
          {
            citation_number: 1,
            title: 'NHAI Safety Audit Manual',
            source: 'nhai_manual.pdf',
            page: 22,
            formatted_reference: '[1] NHAI Safety Audit Manual, p.22',
          },
          {
            citation_number: 0, // invalid citation filtered out
            title: '',
            source: '',
            formatted_reference: 'broken',
          },
        ],
        source_metadata: {},
      },
      markdown: '# ROADGUARD Traffic Speed Forecast Report',
      validation: {
        valid: false,
        issues: [
          { severity: 'WARNING', code: 'MISSING_WEATHER', message: 'Live weather telemetry unavailable.' },
        ],
      },
    };

    const repHtml = renderToStaticMarkup(
      React.createElement(ReportDocumentView, { data: sampleReport }),
    );
    assert.match(repHtml, /ROADGUARD Traffic Speed Forecast Report/);
    assert.match(repHtml, /Validation: WARNINGS/);
    assert.match(repHtml, /MISSING_WEATHER/);
    assert.match(repHtml, /NHAI Safety Audit Manual/);
    assert.match(repHtml, /1 invalid citation reference\(s\) excluded/);
    assert.match(repHtml, /View Raw Markdown Source/);
  } finally {
    fs.rmSync(tmpOut, { recursive: true, force: true });
  }
});

test('scenarios/page.tsx preserves disabled validation, hypothetical disclosure, and backend error handling', () => {
  const frontendDir = path.resolve(import.meta.dirname, '..');
  const src = fs.readFileSync(path.join(frontendDir, 'src', 'app', 'scenarios', 'page.tsx'), 'utf8');
  assert.match(src, /HYPOTHETICAL COUNTERFACTUAL/);
  assert.match(src, /Scenario simulation failed/);
  assert.match(src, /Report generation error/);
  assert.match(src, /disabled=\{!canRunScenario\}/);
  assert.match(src, /disabled=\{!canGenerateReport\}/);
});
