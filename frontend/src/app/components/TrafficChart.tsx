'use client';

import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ROADGUARD_PALETTE } from '../../styles/design-system';
import {
  buildObservedAndForecastSeries,
  formatShortUtcTime,
  summarizeTrafficHistory,
  type TrafficChartPoint,
} from '../../lib/trafficSeries';
import type { TrafficForecastData, TrafficHistoryRecord } from '../../types/roadguard';
import { ChartContainer, EmptyState, ErrorState, LoadingState, StatusBadge } from '../../components/ui';

function TrafficTooltipContent({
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
    <div className="rounded-xl border border-[var(--rg-charcoal)] bg-[var(--rg-charcoal)] px-3 py-2.5 text-xs text-white shadow-md">
      <div className="font-semibold text-[var(--rg-cream)]">{pt.fullTimestampUtc}</div>
      <div className="mt-1 text-[11px] text-[#C7BEB0]">
        {pt.datasetId} · Sensor {pt.sensorId}
      </div>
      <div className="mt-1.5 space-y-1">
        {pt.observedSpeed !== null ? (
          <div className="flex items-center justify-between gap-4">
            <span className="text-[#DDD5C7]">Observed:</span>
            <strong className="rg-tabular text-white">{pt.observedSpeed.toFixed(2)} mph</strong>
          </div>
        ) : pt.isMissing ? (
          <div className="flex items-center justify-between gap-4">
            <span className="text-[#DDD5C7]">Observed:</span>
            <strong className="text-[#FCD34D]">Missing reading</strong>
          </div>
        ) : null}

        {pt.forecastSpeed !== null && pt.observedSpeed === null ? (
          <div className="flex items-center justify-between gap-4">
            <span className="text-[#FFBABA]">XGBoost Forecast:</span>
            <strong className="rg-tabular text-[#FF4D4D]">{pt.forecastSpeed.toFixed(2)} mph</strong>
          </div>
        ) : null}

        {pt.isOutageZero ? (
          <div className="text-[11px] text-[#FCD34D]">Zero-reading sensor outage flag</div>
        ) : null}
      </div>
    </div>
  );
}

export default function TrafficChart({
  title = 'Traffic Speed History & Forecast Trend',
  subtitle,
  records,
  forecast,
  loading,
  error,
  hideForecastSeries = false,
  isStale = false,
}: {
  title?: string;
  subtitle?: string;
  records: TrafficHistoryRecord[];
  forecast?: TrafficForecastData | null;
  loading?: boolean;
  error?: string | null;
  hideForecastSeries?: boolean;
  isStale?: boolean;
}) {
  const summary = summarizeTrafficHistory(records);
  const { points, forecastAttached, mixedSourcesBlocked } = buildObservedAndForecastSeries(
    records,
    hideForecastSeries ? null : forecast,
  );

  const activeSensor = summary.sensorIds[0] ?? forecast?.sensor_id ?? null;
  const activeDataset = summary.datasetIds[0] ?? forecast?.dataset_id ?? null;
  const resolvedSubtitle =
    subtitle ??
    (activeSensor && activeDataset
      ? `Observed loop-detector speed series for ${activeDataset} sensor ${activeSensor} (mph).`
      : 'Verified historical sensor telemetry from stored observations (mph).');

  return (
    <ChartContainer
      title={title}
      subtitle={resolvedSubtitle}
      headerRight={
        <div className="flex flex-wrap items-center gap-1.5">
          {isStale ? <StatusBadge tone="degraded">Cached / Stale</StatusBadge> : null}
          {forecast && forecastAttached ? (
            <StatusBadge tone="coral" dot>
              +{forecast.forecast_horizon_minutes}m Forecast: {forecast.predicted_value.toFixed(1)} {forecast.target_unit}
            </StatusBadge>
          ) : summary.latestValidSpeedMph !== null ? (
            <StatusBadge tone="neutral">
              Latest: {summary.latestValidSpeedMph.toFixed(1)} mph
            </StatusBadge>
          ) : null}
        </div>
      }
      footer={
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span>
            Unit: mph ·{' '}
            {summary.oldestObservedAtUtc && summary.latestObservedAtUtc
              ? `Window: ${formatShortUtcTime(summary.oldestObservedAtUtc)} -> ${formatShortUtcTime(summary.latestObservedAtUtc)}`
              : 'No active timestamp span'}
          </span>
          <span>
            {summary.missingRows > 0
              ? `${summary.missingRows} missing observation(s) preserved as gaps · `
              : ''}
            {summary.outageZeroRows > 0
              ? `${summary.outageZeroRows} outage-zero point(s) · `
              : ''}
            road_id = null (0/532 geocoded)
          </span>
        </div>
      }
    >
      {loading ? (
        <LoadingState message="Loading historical traffic observations..." />
      ) : error ? (
        <ErrorState title="Traffic history unavailable" message={error} />
      ) : mixedSourcesBlocked ? (
        <ErrorState
          title="Mixed sensor series prevented"
          message="Multiple sensors or datasets were returned together. Select a single sensor and dataset to render a coherent series."
        />
      ) : points.length === 0 ? (
        <EmptyState
          title="No stored traffic observations"
          message="Zero historical records matched the selected dataset, sensor, or UTC window."
        />
      ) : (
        <div className="space-y-2.5">
          <div className="flex flex-wrap items-center gap-5 text-xs text-[var(--rg-ink-muted)]">
            <span className="inline-flex items-center gap-2 font-medium text-[var(--rg-charcoal)]">
              <span className="inline-block h-0.5 w-5 bg-[var(--rg-charcoal)]" aria-hidden="true" />
              Observed Speed (mph)
            </span>
            {forecastAttached ? (
              <span className="inline-flex items-center gap-2 font-medium text-[var(--rg-coral)]">
                <span
                  className="inline-block h-0.5 w-5 border-t-2 border-dashed border-[var(--rg-coral)]"
                  aria-hidden="true"
                />
                XGBoost Forecast (+{forecast?.forecast_horizon_minutes}m)
              </span>
            ) : null}
          </div>

          <div className="chart-wrap">
            <ResponsiveContainer width="100%" height={246}>
              <ComposedChart data={points} margin={{ top: 10, right: 14, left: -10, bottom: 0 }}>
                <defs>
                  <linearGradient id="rgObservedFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor={ROADGUARD_PALETTE.brand.charcoalBlack} stopOpacity={0.14} />
                    <stop offset="100%" stopColor={ROADGUARD_PALETTE.brand.charcoalBlack} stopOpacity={0.01} />
                  </linearGradient>
                </defs>
                <CartesianGrid stroke={ROADGUARD_PALETTE.chart.gridLine} strokeDasharray="3 3" vertical={false} />
                <XAxis
                  dataKey="timeLabel"
                  tick={{ fill: ROADGUARD_PALETTE.chart.axisLabel, fontSize: 11 }}
                  axisLine={{ stroke: ROADGUARD_PALETTE.surfaces.borderDefault }}
                  tickLine={false}
                  minTickGap={22}
                />
                <YAxis
                  tick={{ fill: ROADGUARD_PALETTE.chart.axisLabel, fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                  unit=" mph"
                  width={56}
                />
                <Tooltip content={<TrafficTooltipContent />} />
                <Area
                  type="monotone"
                  dataKey="observedSpeed"
                  name="Observed (mph)"
                  stroke={ROADGUARD_PALETTE.chart.observedLine}
                  strokeWidth={2}
                  fill="url(#rgObservedFill)"
                  connectNulls={false}
                  dot={false}
                  activeDot={{ r: 4, fill: ROADGUARD_PALETTE.brand.charcoalBlack, stroke: '#FFFFFF', strokeWidth: 2 }}
                  isAnimationActive={false}
                />
                {forecastAttached ? (
                  <Line
                    type="linear"
                    dataKey="forecastSpeed"
                    name="Forecast (mph)"
                    stroke={ROADGUARD_PALETTE.brand.coralRed}
                    strokeWidth={2.5}
                    strokeDasharray="5 4"
                    connectNulls={false}
                    dot={{ r: 5, fill: ROADGUARD_PALETTE.brand.coralRed, stroke: '#FFFFFF', strokeWidth: 2 }}
                    activeDot={{ r: 6, fill: ROADGUARD_PALETTE.brand.coralRed, stroke: '#202020', strokeWidth: 2 }}
                    isAnimationActive={false}
                  />
                ) : null}
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </ChartContainer>
  );
}
