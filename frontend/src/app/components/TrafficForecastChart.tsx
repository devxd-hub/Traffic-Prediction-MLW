'use client';

import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ROADGUARD_PALETTE } from '../../styles/design-system';
import {
  buildWindowForecastSeries,
  formatShortUtcTime,
  type TrafficChartPoint,
} from '../../lib/trafficSeries';
import type { TrafficForecastData, TrafficWindowData } from '../../types/roadguard';
import { ChartContainer, EmptyState, ErrorState, LoadingState, StatusBadge } from '../../components/ui';

function ForecastTooltip({
  active,
  payload,
}: {
  active?: boolean;
  payload?: Array<{ payload: TrafficChartPoint }>;
}) {
  if (!active || !payload || payload.length === 0) return null;
  const pt = payload[0]?.payload;
  if (!pt) return null;

  return (
    <div className="rounded-xl border border-[var(--rg-charcoal)] bg-[var(--rg-charcoal)] px-3 py-2 text-xs text-white shadow-md">
      <div className="font-semibold text-[var(--rg-cream)]">{pt.fullTimestampUtc}</div>
      {pt.observedSpeed !== null ? (
        <div className="mt-1">
          Context Input: <strong className="rg-tabular">{pt.observedSpeed.toFixed(2)} mph</strong>
        </div>
      ) : null}
      {pt.forecastSpeed !== null && pt.observedSpeed === null ? (
        <div className="mt-1 text-[#FFBABA]">
          Predicted Output: <strong className="rg-tabular text-[#FF4D4D]">{pt.forecastSpeed.toFixed(2)} mph</strong>
        </div>
      ) : null}
    </div>
  );
}

export default function TrafficForecastChart({
  windowData,
  forecast,
  loading,
  error,
  code,
}: {
  windowData: TrafficWindowData | null;
  forecast: TrafficForecastData | null;
  loading?: boolean;
  error?: string | null;
  code?: string | null;
}) {
  const datasetId = windowData?.dataset_id ?? forecast?.dataset_id ?? 'metr_la';
  const sensorId = windowData?.sensor_id ?? forecast?.sensor_id ?? '';
  const steps = windowData?.steps ?? [];
  const points = buildWindowForecastSeries(steps, forecast, datasetId, sensorId);

  const lastInput = steps.length > 0 ? steps[steps.length - 1]?.traffic_speed : null;
  const delta =
    forecast && typeof lastInput === 'number' && Number.isFinite(lastInput)
      ? forecast.predicted_value - lastInput
      : null;

  return (
    <ChartContainer
      title="XGBoost Horizon Forecast Trajectory"
      subtitle="12-step (60-minute) held-out context sequence feeding the active Group A forecast model."
      headerRight={
        forecast ? (
          <StatusBadge tone="purple" dot>
            {forecast.predicted_value.toFixed(2)} {forecast.target_unit} (+{forecast.forecast_horizon_minutes}m)
          </StatusBadge>
        ) : undefined
      }
      footer={
        forecast ? (
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span>
              Model: {forecast.model_name} ({forecast.model_version}) · Target at{' '}
              {formatShortUtcTime(forecast.forecast_timestamp ?? forecast.prediction_timestamp)}
            </span>
            <span>
              {delta !== null
                ? `Delta from last input step: ${delta >= 0 ? '+' : ''}${delta.toFixed(2)} ${forecast.target_unit}`
                : `Status: ${forecast.prediction_status}`}
            </span>
          </div>
        ) : (
          <span>No forecast output computed yet. Select a sensor and horizon to run inference.</span>
        )
      }
    >
      {loading ? (
        <LoadingState message="Running XGBoost forecast inference and extracting 12-step input window..." />
      ) : error ? (
        <ErrorState title="Forecast generation failed" message={error} code={code} />
      ) : points.length === 0 ? (
        <EmptyState
          title="No forecast trajectory available"
          message="Select a dataset, verified sensor ID, and forecast horizon to run real Group A inference."
        />
      ) : (
        <div className="space-y-2.5">
          <div className="flex flex-wrap items-center gap-5 text-xs text-[var(--rg-ink-muted)]">
            <span className="inline-flex items-center gap-2 font-medium text-[var(--rg-charcoal)]">
              <span className="inline-block h-0.5 w-5 bg-[var(--rg-charcoal)]" aria-hidden="true" />
              12-Step Input Sequence (mph)
            </span>
            {forecast ? (
              <span className="inline-flex items-center gap-2 font-medium text-[var(--rg-purple)]">
                <span
                  className="inline-block h-0.5 w-5 border-t-2 border-dashed border-[var(--rg-purple)]"
                  aria-hidden="true"
                />
                Model Prediction (+{forecast.forecast_horizon_minutes}m)
              </span>
            ) : null}
          </div>

          <div className="chart-wrap">
            <ResponsiveContainer width="100%" height={246}>
              <LineChart data={points} margin={{ top: 10, right: 16, left: -10, bottom: 0 }}>
                <CartesianGrid stroke={ROADGUARD_PALETTE.chart.gridLine} strokeDasharray="3 3" vertical={false} />
                <XAxis
                  dataKey="timeLabel"
                  tick={{ fill: ROADGUARD_PALETTE.chart.axisLabel, fontSize: 11 }}
                  axisLine={{ stroke: ROADGUARD_PALETTE.surfaces.borderDefault }}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fill: ROADGUARD_PALETTE.chart.axisLabel, fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                  unit=" mph"
                  width={56}
                />
                <Tooltip content={<ForecastTooltip />} />
                <Line
                  type="monotone"
                  dataKey="observedSpeed"
                  name="12-Step Input (mph)"
                  stroke={ROADGUARD_PALETTE.brand.charcoalBlack}
                  strokeWidth={2.5}
                  connectNulls={false}
                  dot={{ r: 3.5, fill: ROADGUARD_PALETTE.brand.teal, stroke: '#17140D', strokeWidth: 1.5 }}
                  isAnimationActive={false}
                />
                <Line
                  type="linear"
                  dataKey="forecastSpeed"
                  name="Forecast Output (mph)"
                  stroke={ROADGUARD_PALETTE.brand.purple}
                  strokeWidth={3}
                  strokeDasharray="6 4"
                  connectNulls={false}
                  dot={{ r: 5.5, fill: ROADGUARD_PALETTE.brand.mustard, stroke: '#17140D', strokeWidth: 2 }}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </ChartContainer>
  );
}
