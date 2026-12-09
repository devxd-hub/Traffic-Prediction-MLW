/**
 * Pure traffic series & metric formatting helpers.
 * Strictly separates observed telemetry from forecast points and never turns missing/invalid readings into zero.
 */

import type {
  TrafficForecastData,
  TrafficHistoryRecord,
  TrafficObservationStep,
} from '../types/roadguard';

export interface TrafficChartPoint {
  timeLabel: string;
  fullTimestampUtc: string;
  observedSpeed: number | null;
  forecastSpeed: number | null;
  isOutageZero: boolean;
  isMissing: boolean;
  datasetId: string;
  sensorId: string;
}

export interface HistoryCompletenessSummary {
  totalRows: number;
  validRows: number;
  missingRows: number;
  outageZeroRows: number;
  latestValidSpeedMph: number | null;
  latestObservedAtUtc: string | null;
  oldestObservedAtUtc: string | null;
  datasetIds: string[];
  sensorIds: string[];
}

export function formatShortUtcTime(isoUtc?: string | null): string {
  if (!isoUtc || typeof isoUtc !== 'string') return 'Unknown';
  const d = new Date(isoUtc);
  if (Number.isNaN(d.getTime())) {
    return isoUtc.slice(11, 16) || isoUtc;
  }
  const yyyy = d.getUTCFullYear();
  const mm = String(d.getUTCMonth() + 1).padStart(2, '0');
  const dd = String(d.getUTCDate()).padStart(2, '0');
  const hh = String(d.getUTCHours()).padStart(2, '0');
  const min = String(d.getUTCMinutes()).padStart(2, '0');
  return `${yyyy}-${mm}-${dd} ${hh}:${min} UTC`;
}

export function formatAxisTime(isoUtc?: string | null): string {
  if (!isoUtc || typeof isoUtc !== 'string') return '--:--';
  const d = new Date(isoUtc);
  if (Number.isNaN(d.getTime())) {
    return isoUtc.slice(11, 16) || isoUtc;
  }
  const hh = String(d.getUTCHours()).padStart(2, '0');
  const min = String(d.getUTCMinutes()).padStart(2, '0');
  return `${hh}:${min}`;
}

function finiteNonNegativeOrNull(val: unknown): number | null {
  if (typeof val !== 'number' || !Number.isFinite(val) || val < 0) {
    return null;
  }
  return Number(val.toFixed(2));
}

export function summarizeTrafficHistory(records: TrafficHistoryRecord[]): HistoryCompletenessSummary {
  if (!records || records.length === 0) {
    return {
      totalRows: 0,
      validRows: 0,
      missingRows: 0,
      outageZeroRows: 0,
      latestValidSpeedMph: null,
      latestObservedAtUtc: null,
      oldestObservedAtUtc: null,
      datasetIds: [],
      sensorIds: [],
    };
  }

  const sorted = [...records].sort((a, b) =>
    String(a.observed_at_utc).localeCompare(String(b.observed_at_utc)),
  );

  let validRows = 0;
  let missingRows = 0;
  let outageZeroRows = 0;
  let latestValidSpeedMph: number | null = null;
  let latestObservedAtUtc: string | null = null;
  const datasetSet = new Set<string>();
  const sensorSet = new Set<string>();

  for (const row of sorted) {
    if (row.dataset_id) datasetSet.add(row.dataset_id);
    if (row.sensor_id) sensorSet.add(row.sensor_id);
    if (row.is_outage_zero) outageZeroRows += 1;

    const cleanSpeed = finiteNonNegativeOrNull(row.traffic_speed_mph);
    if (cleanSpeed === null) {
      missingRows += 1;
    } else {
      validRows += 1;
      latestValidSpeedMph = cleanSpeed;
      latestObservedAtUtc = row.observed_at_utc;
    }
  }

  return {
    totalRows: sorted.length,
    validRows,
    missingRows,
    outageZeroRows,
    latestValidSpeedMph,
    latestObservedAtUtc: latestObservedAtUtc ?? sorted[sorted.length - 1]?.observed_at_utc ?? null,
    oldestObservedAtUtc: sorted[0]?.observed_at_utc ?? null,
    datasetIds: Array.from(datasetSet),
    sensorIds: Array.from(sensorSet),
  };
}

/**
 * Build chronological observed + optional matching forecast series.
 * Refuses to merge unrelated sensors or datasets if forecast does not match active sensor/dataset.
 */
export function buildObservedAndForecastSeries(
  records: TrafficHistoryRecord[],
  forecast?: TrafficForecastData | null,
): {
  points: TrafficChartPoint[];
  forecastAttached: boolean;
  mixedSourcesBlocked: boolean;
} {
  const sorted = [...records].sort((a, b) =>
    String(a.observed_at_utc).localeCompare(String(b.observed_at_utc)),
  );

  const uniqueDatasets = new Set(sorted.map((r) => r.dataset_id).filter(Boolean));
  const uniqueSensors = new Set(sorted.map((r) => r.sensor_id).filter(Boolean));
  if (uniqueDatasets.size > 1 || uniqueSensors.size > 1) {
    return {
      points: [],
      forecastAttached: false,
      mixedSourcesBlocked: true,
    };
  }

  const points: TrafficChartPoint[] = sorted.map((r) => {
    const clean = finiteNonNegativeOrNull(r.traffic_speed_mph);
    return {
      timeLabel: formatAxisTime(r.observed_at_utc),
      fullTimestampUtc: formatShortUtcTime(r.observed_at_utc),
      observedSpeed: clean,
      forecastSpeed: null,
      isOutageZero: Boolean(r.is_outage_zero),
      isMissing: clean === null,
      datasetId: r.dataset_id,
      sensorId: r.sensor_id,
    };
  });

  const cleanForecast = forecast ? finiteNonNegativeOrNull(forecast.predicted_value) : null;
  if (!forecast || cleanForecast === null) {
    return { points, forecastAttached: false, mixedSourcesBlocked: false };
  }

  // Never attach forecast onto a different sensor or dataset series
  const activeDs = sorted[0]?.dataset_id;
  const activeSid = sorted[0]?.sensor_id;
  if (
    (activeDs && activeDs !== forecast.dataset_id) ||
    (activeSid && activeSid !== forecast.sensor_id)
  ) {
    return { points, forecastAttached: false, mixedSourcesBlocked: false };
  }

  // Anchor dashed Coral connector smoothly from the final valid observation when contiguous
  if (points.length > 0) {
    const lastIdx = points.length - 1;
    if (points[lastIdx].observedSpeed !== null) {
      points[lastIdx] = {
        ...points[lastIdx],
        forecastSpeed: points[lastIdx].observedSpeed,
      };
    }
  }

  const fTs = forecast.forecast_timestamp ?? forecast.prediction_timestamp;
  points.push({
    timeLabel: `+${forecast.forecast_horizon_minutes}m`,
    fullTimestampUtc: `${formatShortUtcTime(fTs)} (+${forecast.forecast_horizon_minutes}m Forecast)`,
    observedSpeed: null,
    forecastSpeed: cleanForecast,
    isOutageZero: false,
    isMissing: false,
    datasetId: forecast.dataset_id,
    sensorId: forecast.sensor_id,
  });

  return { points, forecastAttached: true, mixedSourcesBlocked: false };
}

/**
 * Build dedicated forecast context sequence from GET /traffic/window + POST /traffic/forecast.
 */
export function buildWindowForecastSeries(
  steps: TrafficObservationStep[],
  forecast: TrafficForecastData | null,
  datasetId: string,
  sensorId: string,
): TrafficChartPoint[] {
  const points: TrafficChartPoint[] = steps.map((st) => {
    const clean = finiteNonNegativeOrNull(st.traffic_speed);
    return {
      timeLabel: formatAxisTime(st.timestamp),
      fullTimestampUtc: formatShortUtcTime(st.timestamp),
      observedSpeed: clean,
      forecastSpeed: null,
      isOutageZero: clean === 0,
      isMissing: clean === null,
      datasetId,
      sensorId,
    };
  });

  const cleanForecast = forecast ? finiteNonNegativeOrNull(forecast.predicted_value) : null;
  if (!forecast || cleanForecast === null) {
    return points;
  }

  if (forecast.dataset_id !== datasetId || forecast.sensor_id !== sensorId) {
    return points;
  }

  if (points.length > 0) {
    const lastIdx = points.length - 1;
    if (points[lastIdx].observedSpeed !== null) {
      points[lastIdx] = {
        ...points[lastIdx],
        forecastSpeed: points[lastIdx].observedSpeed,
      };
    }
  }

  const fTs = forecast.forecast_timestamp ?? forecast.prediction_timestamp;
  points.push({
    timeLabel: `+${forecast.forecast_horizon_minutes}m`,
    fullTimestampUtc: `${formatShortUtcTime(fTs)} (+${forecast.forecast_horizon_minutes}m Forecast)`,
    observedSpeed: null,
    forecastSpeed: cleanForecast,
    isOutageZero: false,
    isMissing: false,
    datasetId: forecast.dataset_id,
    sensorId: forecast.sensor_id,
  });

  return points;
}
