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
import { Button, ChartContainer, ErrorState, LoadingState, StatusBadge } from '../../components/ui';

function EmptyTrafficSensorVector() {
  return (
    <svg
      viewBox="0 0 220 78"
      fill="none"
      aria-hidden="true"
      className="mx-auto mb-3 h-[72px] w-[204px] rounded-[12px] border-2 border-[#17140D] bg-white"
    >
      {/* Empty chart area */}
      <line x1="18" y1="22" x2="122" y2="22" stroke="#17140D" strokeOpacity="0.14" strokeDasharray="4 4" />
      <line x1="18" y1="38" x2="122" y2="38" stroke="#17140D" strokeOpacity="0.14" strokeDasharray="4 4" />
      <line x1="18" y1="54" x2="122" y2="54" stroke="#17140D" strokeWidth="1.8" />
      <line x1="18" y1="14" x2="18" y2="54" stroke="#17140D" strokeWidth="1.8" />
      {/* Mini road & traffic sensor node */}
      <rect x="136" y="16" width="68" height="44" rx="8" fill="#FBF7EE" stroke="#17140D" strokeWidth="1.8" />
      <rect x="142" y="34" width="56" height="16" rx="4" fill="#2E2920" stroke="#17140D" strokeWidth="1.5" />
      <line x1="146" y1="42" x2="194" y2="42" stroke="#FFC531" strokeWidth="1.5" strokeDasharray="5 4" />
      <circle cx="170" cy="24" r="6" fill="#12B3A4" stroke="#17140D" strokeWidth="1.8" />
      <circle cx="170" cy="24" r="2" fill="#FFFFFF" />
    </svg>
  );
}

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
  onRetry,
}: {
  title?: string;
  subtitle?: string;
  records: TrafficHistoryRecord[];
  forecast?: TrafficForecastData | null;
  loading?: boolean;
  error?: string | null;
  hideForecastSeries?: boolean;
  isStale?: boolean;
  onRetry?: () => void;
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
            <StatusBadge tone="purple" dot>
              +{forecast.forecast_horizon_minutes}m Forecast: {forecast.predicted_value.toFixed(1)} {forecast.target_unit}
            </StatusBadge>
          ) : summary.latestValidSpeedMph !== null ? (
            <StatusBadge tone="teal" dot>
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
            Sensor telemetry (GPS pending)
          </span>
        </div>
      }
    >
      {loading ? (
        <LoadingState message="Loading historical traffic observations..." />
      ) : error ? (
        <ErrorState
          title="Traffic history unavailable"
          message={error}
          action={
            onRetry ? (
              <Button variant="outline" size="sm" onClick={onRetry}>
                Retry Connection
              </Button>
            ) : undefined
          }
        />
      ) : mixedSourcesBlocked ? (
        <ErrorState
          title="Mixed sensor series prevented"
          message="Multiple sensors or datasets were returned together. Select a single sensor and dataset to render a coherent series."
        />
      ) : points.length === 0 ? (
        <div className="rounded-[14px] border-2 border-[var(--rg-ink)] bg-[var(--rg-cream-elevated)] px-5 py-6 text-center shadow-[2px_2px_0_0_#17140D]">
          <EmptyTrafficSensorVector />
          <div className="rg-font-display text-sm font-bold text-[var(--rg-ink)]">
            No stored traffic observations
          </div>
          <p className="mx-auto mt-1 max-w-[46ch] text-xs leading-relaxed text-[var(--rg-ink-muted)]">
            Historical traffic records matching the selected dataset, sensor and time range are not
            currently available.
          </p>
          {onRetry ? (
            <div className="mt-3 flex justify-center">
              <Button variant="outline" size="sm" onClick={onRetry}>
                Check Data Connection
              </Button>
            </div>
          ) : null}
        </div>
      ) : (
        <div className="space-y-2.5">
          <div className="flex flex-wrap items-center gap-5 text-xs text-[var(--rg-ink-muted)]">
            <span className="inline-flex items-center gap-2 font-medium text-[var(--rg-charcoal)]">
              <span className="inline-block h-0.5 w-5 bg-[var(--rg-charcoal)]" aria-hidden="true" />
              Observed Speed (mph)
            </span>
            {forecastAttached ? (
              <span className="inline-flex items-center gap-2 font-medium text-[var(--rg-purple)]">
                <span
                  className="inline-block h-0.5 w-5 border-t-2 border-dashed border-[var(--rg-purple)]"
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
                    <stop offset="0%" stopColor={ROADGUARD_PALETTE.brand.teal} stopOpacity={0.22} />
                    <stop offset="100%" stopColor={ROADGUARD_PALETTE.brand.teal} stopOpacity={0.02} />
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
                  stroke={ROADGUARD_PALETTE.brand.charcoalBlack}
                  strokeWidth={2.5}
                  fill="url(#rgObservedFill)"
                  connectNulls={false}
                  dot={false}
                  activeDot={{ r: 4.5, fill: ROADGUARD_PALETTE.brand.teal, stroke: '#17140D', strokeWidth: 2 }}
                  isAnimationActive={false}
                />
                {forecastAttached ? (
                  <Line
                    type="linear"
                    dataKey="forecastSpeed"
                    name="Forecast (mph)"
                    stroke={ROADGUARD_PALETTE.brand.purple}
                    strokeWidth={2.8}
                    strokeDasharray="6 4"
                    connectNulls={false}
                    dot={{ r: 5, fill: ROADGUARD_PALETTE.brand.mustard, stroke: '#17140D', strokeWidth: 2 }}
                    activeDot={{ r: 6.5, fill: ROADGUARD_PALETTE.brand.purple, stroke: '#FFFFFF', strokeWidth: 2 }}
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
