/**
 * Scenario compatibility catalog & client-side validation aligned 1:1 with
 * backend/app/intelligence/scenario_engine/schemas.py and modifier.py.
 */

import type { ScenarioSimulateData, ScenarioType } from '../types/roadguard';

export type ScenarioDomain = 'accident_risk' | 'traffic_forecasting';

export interface ScenarioMetadata {
  type: ScenarioType;
  label: string;
  supportedDomains: ScenarioDomain[];
  description: string;
  assumptionSummary: string;
}

export const SCENARIO_CATALOG: ScenarioMetadata[] = [
  {
    type: 'increased_rainfall',
    label: 'Increased Rainfall',
    supportedDomains: ['accident_risk'],
    description: 'Sets Weather to Rainy/Stormy and Road_Condition to Wet on tabular accident-risk inputs.',
    assumptionSummary: 'Adverse rain and wet pavement assumption (unsupported by speed-only traffic forecasting models).',
  },
  {
    type: 'increased_traffic_volume',
    label: 'Increased Traffic Volume',
    supportedDomains: ['accident_risk'],
    description: 'Increases Traffic_Density (bounded [0, 3]) and Number_of_Vehicles (bounded [1, 50]).',
    assumptionSummary: 'Assumes higher concurrent vehicle density without altering roadway geometry.',
  },
  {
    type: 'reduced_road_speed',
    label: 'Reduced Road Speed',
    supportedDomains: ['accident_risk', 'traffic_forecasting'],
    description: 'Lowers Speed_Limit (accident_risk) or scales historical 5-min speed steps by speed_multiplier (traffic_forecasting).',
    assumptionSummary: 'Hypothetical speed moderation or slow-down across the observed segment window.',
  },
  {
    type: 'temporary_road_disruption',
    label: 'Temporary Road Disruption',
    supportedDomains: ['accident_risk', 'traffic_forecasting'],
    description: 'Sets Under Construction + density increase (accident_risk) or applies trailing congestion drop (traffic_forecasting).',
    assumptionSummary: 'Simulates acute short-term bottleneck conditions without implying confirmed incidents.',
  },
];

export function isScenarioSupportedForDomain(type: ScenarioType, domain: ScenarioDomain): boolean {
  const item = SCENARIO_CATALOG.find((s) => s.type === type);
  return item ? item.supportedDomains.includes(domain) : false;
}

export function getDefaultScenarioForDomain(domain: ScenarioDomain): ScenarioType {
  return domain === 'accident_risk' ? 'increased_rainfall' : 'reduced_road_speed';
}

export function validateScenarioParams(options: {
  domain: ScenarioDomain;
  scenarioType: ScenarioType;
  speedLimitDelta?: number;
  trafficDensityDelta?: number;
  vehiclesDelta?: number;
  speedMultiplier?: number;
  disruptionDropMph?: number;
  disruptionSteps?: number;
}): string | null {
  if (!isScenarioSupportedForDomain(options.scenarioType, options.domain)) {
    return `Scenario '${options.scenarioType}' is not supported by ${options.domain} model inputs.`;
  }

  if (options.domain === 'accident_risk') {
    if (options.scenarioType === 'reduced_road_speed') {
      const d = options.speedLimitDelta ?? -20;
      if (!Number.isFinite(d) || d >= 0 || d < -150) {
        return 'Speed limit delta must be strictly negative (between -150 and -1 mph/kmh).';
      }
    }
    if (options.scenarioType === 'increased_traffic_volume') {
      const td = options.trafficDensityDelta ?? 1;
      const vd = options.vehiclesDelta ?? 2;
      if (!Number.isFinite(td) || td < 0 || !Number.isFinite(vd) || vd < 0) {
        return 'Traffic density and vehicle count deltas must be zero or positive.';
      }
    }
    if (options.scenarioType === 'temporary_road_disruption') {
      const td = options.trafficDensityDelta ?? 1;
      if (!Number.isFinite(td) || td < 0) {
        return 'Congestion density delta must be non-negative.';
      }
    }
  } else {
    if (options.scenarioType === 'reduced_road_speed') {
      const m = options.speedMultiplier ?? 0.8;
      if (!Number.isFinite(m) || m < 0.1 || m >= 1.0) {
        return 'Speed multiplier for traffic forecasting must be >= 0.10 and < 1.00.';
      }
    }
    if (options.scenarioType === 'temporary_road_disruption') {
      const drop = options.disruptionDropMph ?? 20;
      const steps = options.disruptionSteps ?? 3;
      if (!Number.isFinite(drop) || drop <= 0 || drop > 80) {
        return 'Disruption speed drop must be between 1 and 80 mph.';
      }
      if (!Number.isInteger(steps) || steps < 1 || steps > 12) {
        return 'Disruption trailing steps must be an integer between 1 and 12.';
      }
    }
  }

  return null;
}

export function extractComparisonValues(sim: ScenarioSimulateData): {
  baselineValue: number | null;
  scenarioValue: number | null;
  unitLabel: string;
} {
  const rawBase =
    sim.baseline_prediction.relative_risk_score ?? sim.baseline_prediction.predicted_value;
  const rawScen =
    sim.scenario_prediction.relative_risk_score ?? sim.scenario_prediction.predicted_value;

  const baselineValue =
    typeof rawBase === 'number' && Number.isFinite(rawBase) ? Number(rawBase.toFixed(4)) : null;
  const scenarioValue =
    typeof rawScen === 'number' && Number.isFinite(rawScen) ? Number(rawScen.toFixed(4)) : null;

  return {
    baselineValue,
    scenarioValue,
    unitLabel: sim.metric_unit || sim.metric_name,
  };
}
