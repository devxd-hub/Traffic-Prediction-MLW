'use client';

import { useCallback, useEffect, useState } from 'react';
import Link from 'next/link';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BookOpen,
  BotMessageSquare,
  Clock,
  FileBarChart2,
  MapPin,
  RefreshCw,
  ServerCrash,
  ShieldAlert,
  Sparkles,
  TrendingUp,
} from 'lucide-react';
import AppShell from './components/AppShell';
import TrafficChart from './components/TrafficChart';
import RiskPanel from './components/RiskPanel';
import AlertList from './components/AlertList';
import {
  AlertBanner,
  Button,
  DataCard,
  ErrorState,
  IconChip,
  LoadingState,
  MetricCard,
  SectionHeading,
  StatusBadge,
  toneFromStatus,
} from '../components/ui';
import {
  fetchAnomalyEvents,
  fetchHealth,
  fetchRiskSamples,
  fetchTrafficHistory,
  postTrafficForecast,
  resolveApiBaseUrl,
} from '../lib/api';
import { fetchWithQueryCache } from '../lib/queryCache';
import { formatShortUtcTime, summarizeTrafficHistory } from '../lib/trafficSeries';
import { formatApiErrorMessage } from '../lib/useAsyncAction';
import type {
  AnomalyEvent,
  HealthCheckData,
  RiskPredictionData,
  TrafficForecastData,
  TrafficHistoryRecord,
} from '../types/roadguard';

const OVERVIEW_CACHE_TTL_MS = 30_000;

export default function HomeOverviewPage() {
  const [health, setHealth] = useState<HealthCheckData | null>(null);
  const [healthErr, setHealthErr] = useState<string | null>(null);
  const [history, setHistory] = useState<TrafficHistoryRecord[]>([]);
  const [anomalies, setAnomalies] = useState<AnomalyEvent[]>([]);
  const [forecast, setForecast] = useState<TrafficForecastData | null>(null);
  const [latestRisk, setLatestRisk] = useState<RiskPredictionData | null>(null);

  const [loading, setLoading] = useState<boolean>(true);
  const [lastUpdatedUtc, setLastUpdatedUtc] = useState<string | null>(null);
  const [lastAttemptUtc, setLastAttemptUtc] = useState<string | null>(null);
  const [servedFromCache, setServedFromCache] = useState<boolean>(false);
  const [refreshFeedback, setRefreshFeedback] = useState<{
    tone: 'success' | 'error';
    message: string;
  } | null>(null);

  const [historyErr, setHistoryErr] = useState<string | null>(null);
  const [anomalyErr, setAnomalyErr] = useState<string | null>(null);
  const [riskErr, setRiskErr] = useState<string | null>(null);
  const [forecastBusy, setForecastBusy] = useState<boolean>(false);
  const [forecastErr, setForecastErr] = useState<string | null>(null);

  const loadDashboard = useCallback(async (forceRefresh = false) => {
    setLoading(true);
    setLastAttemptUtc(new Date().toISOString());
    if (forceRefresh) setRefreshFeedback(null);
    setHealthErr(null);
    setHistoryErr(null);
    setAnomalyErr(null);
    setForecastErr(null);
    setRiskErr(null);

    const cacheOpts = { ttlMs: OVERVIEW_CACHE_TTL_MS, forceRefresh };

    const [hRes, histRes, anomRes, fcRes, rkRes] = await Promise.allSettled([
      fetchWithQueryCache('overview:health', () => fetchHealth({ timeoutMs: 8000 }), cacheOpts),
      fetchWithQueryCache(
        'overview:history:metr_la:773869:24',
        () => fetchTrafficHistory({ dataset_id: 'metr_la', sensor_id: '773869', limit: 24 }),
        cacheOpts,
      ),
      fetchWithQueryCache(
        'overview:anomalies:8',
        () => fetchAnomalyEvents({ limit: 8 }),
        cacheOpts,
      ),
      fetchWithQueryCache(
        'overview:forecast:metr_la:773869:15',
        () =>
          postTrafficForecast({
            dataset_id: 'metr_la',
            model: 'xgboost',
            horizon_minutes: 15,
            sensor_id: '773869',
            test_index: 0,
          }),
        cacheOpts,
      ),
      fetchWithQueryCache(
        'overview:risk_samples:1',
        () => fetchRiskSamples({ limit: 1 }),
        cacheOpts,
      ),
    ]);

    let newestSync: string | null = null;
    let anyCached = false;

    if (hRes.status === 'fulfilled') {
      setHealth(hRes.value.data.data ?? null);
      newestSync = hRes.value.fetchedAtUtc;
      anyCached = anyCached || hRes.value.fromCache;
    } else {
      setHealth(null);
      setHealthErr(formatApiErrorMessage(hRes.reason).message);
    }

    if (histRes.status === 'fulfilled') {
      setHistory(histRes.value.data.data?.records ?? []);
      newestSync = newestSync ?? histRes.value.fetchedAtUtc;
      anyCached = anyCached || histRes.value.fromCache;
    } else {
      setHistory([]);
      setHistoryErr(formatApiErrorMessage(histRes.reason).message);
    }

    if (anomRes.status === 'fulfilled') {
      setAnomalies(anomRes.value.data.data?.events ?? []);
      newestSync = newestSync ?? anomRes.value.fetchedAtUtc;
      anyCached = anyCached || anomRes.value.fromCache;
    } else {
      setAnomalies([]);
      setAnomalyErr(formatApiErrorMessage(anomRes.reason).message);
    }

    if (fcRes.status === 'fulfilled') {
      setForecast(fcRes.value.data.data ?? null);
      newestSync = newestSync ?? fcRes.value.fetchedAtUtc;
      anyCached = anyCached || fcRes.value.fromCache;
    } else {
      setForecast(null);
      setForecastErr(formatApiErrorMessage(fcRes.reason).message);
    }

    if (rkRes.status === 'fulfilled') {
      newestSync = newestSync ?? rkRes.value.fetchedAtUtc;
      anyCached = anyCached || rkRes.value.fromCache;
      const lp = rkRes.value.data.data?.latest_prediction;
      if (lp && typeof lp === 'object') {
        setLatestRisk({
          prediction_id: String(lp.prediction_id ?? 'db_prediction'),
          relative_risk_score: Number(lp.predicted_value ?? 0),
          predicted_class: Number(lp.predicted_class ?? 0),
          risk_category: String(lp.risk_category ?? 'unknown'),
          decision_threshold: Number(lp.decision_threshold ?? 0.4),
          model_name: String(lp.model_name ?? 'logistic_regression'),
          model_version: String(lp.model_version ?? ''),
          calibration_status: String(lp.calibration_status ?? 'NOT_CALIBRATED'),
          is_hypothetical: Boolean(lp.is_hypothetical ?? true),
          persisted: true,
          warnings: Array.isArray((lp.output_metadata as Record<string, unknown> | undefined)?.warnings)
            ? ((lp.output_metadata as Record<string, unknown>).warnings as string[])
            : [],
        });
      } else {
        setLatestRisk(null);
      }
    } else {
      setLatestRisk(null);
      setRiskErr(formatApiErrorMessage(rkRes.reason).message);
    }

    setLastUpdatedUtc(newestSync);
    setServedFromCache(anyCached);
    if (forceRefresh) {
      const anyFulfilled =
        hRes.status === 'fulfilled' ||
        histRes.status === 'fulfilled' ||
        anomRes.status === 'fulfilled' ||
        fcRes.status === 'fulfilled' ||
        rkRes.status === 'fulfilled';
      setRefreshFeedback(
        anyFulfilled
          ? { tone: 'success', message: 'Dashboard refreshed from ROADGUARD API.' }
          : { tone: 'error', message: 'Refresh attempt could not reach the ROADGUARD backend.' },
      );
    }
    setLoading(false);
  }, []);

  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect
    void loadDashboard(false);
  }, [loadDashboard]);

  async function runQuickForecast() {
    setForecastBusy(true);
    setForecastErr(null);
    try {
      const res = await fetchWithQueryCache(
        'overview:forecast:metr_la:773869:15',
        () =>
          postTrafficForecast({
            dataset_id: 'metr_la',
            model: 'xgboost',
            horizon_minutes: 15,
            sensor_id: '773869',
            test_index: 0,
          }),
        { ttlMs: OVERVIEW_CACHE_TTL_MS, forceRefresh: true },
      );
      setForecast(res.data.data ?? null);
      setLastUpdatedUtc(res.fetchedAtUtc);
      setServedFromCache(false);
    } catch (err) {
      setForecastErr(formatApiErrorMessage(err).message);
    } finally {
      setForecastBusy(false);
    }
  }

  const isOffline = Boolean(healthErr && historyErr && forecastErr && riskErr && anomalyErr);

  const historySummary = summarizeTrafficHistory(history);
  const latestMeasurementDisplay =
    !historyErr && historySummary.latestValidSpeedMph !== null
      ? `${historySummary.latestValidSpeedMph.toFixed(1)} mph`
      : 'Unavailable';

  const forecastDisplay =
    !forecastErr && forecast && Number.isFinite(forecast.predicted_value)
      ? `${forecast.predicted_value.toFixed(1)} ${forecast.target_unit}`
      : 'Unavailable';

  const riskDisplay =
    !riskErr && latestRisk && Number.isFinite(latestRisk.relative_risk_score)
      ? `${(latestRisk.relative_risk_score * 100).toFixed(1)} / 100`
      : 'Unavailable';

  const flaggedAnomalies = anomalies.filter(
    (e) =>
      e.detection_status === 'STATISTICAL_ANOMALY' ||
      e.detection_status === 'POSSIBLE_TRAFFIC_DISRUPTION',
  ).length;

  const anomalyDisplay = anomalyErr ? 'Unavailable' : `${anomalies.length} Logged`;
  const readyCount = health ? health.components.filter((c) => c.status === 'READY').length : 0;

  return (
    <AppShell>
      <SectionHeading
        eyebrow="Operational Overview"
        eyebrowColor="purple"
        title="Traffic & Safety Intelligence"
        subtitle="Real-time snapshot of sensor speeds, corridor forecasts, accident risk scoring, and detected anomalies."
        actions={
          <div className="flex flex-wrap items-center gap-2.5">
            {lastUpdatedUtc ? (
              <StatusBadge tone={servedFromCache ? 'degraded' : 'teal'} dot>
                <Clock size={12} aria-hidden="true" />
                <span>
                  {servedFromCache ? 'Cached · ' : 'Updated · '}
                  {formatShortUtcTime(lastUpdatedUtc)}
                </span>
              </StatusBadge>
            ) : (
              <StatusBadge tone={loading ? 'degraded' : 'coral'} dot>
                <span>{loading ? 'CONNECTING' : 'OFFLINE'}</span>
              </StatusBadge>
            )}
            <Button
              variant="primary"
              size="sm"
              onClick={() => void loadDashboard(true)}
              disabled={loading}
            >
              <RefreshCw size={14} className={loading ? 'animate-spin' : ''} aria-hidden="true" />
              <span>{loading ? 'Refreshing...' : 'Refresh'}</span>
            </Button>
          </div>
        }
      />

      {refreshFeedback ? (
        <div className="mb-5">
          <AlertBanner
            tone={refreshFeedback.tone}
            title={refreshFeedback.tone === 'success' ? 'Sync Complete' : 'Sync Failed'}
            message={refreshFeedback.message}
          />
        </div>
      ) : null}

      {loading && !lastUpdatedUtc ? (
        <div className="mb-5">
          <LoadingState message="Connecting to ROADGUARD backend and loading live telemetry..." />
        </div>
      ) : null}

      {isOffline && !loading ? (
        <div
          role="region"
          aria-label="Backend connection status"
          className="mb-5 rounded-[18px] border-[2.5px] border-[#17140D] bg-white p-5 shadow-[5px_5px_0_0_#17140D]"
        >
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="flex items-start gap-3.5 min-w-0">
              <IconChip color="coral" size="md">
                <ServerCrash size={20} />
              </IconChip>
              <div className="min-w-0 space-y-1.5">
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="rg-font-display text-base font-extrabold text-[#17140D]">
                    Live backend connection unavailable.
                  </h2>
                  <StatusBadge tone="coral" dot>
                    OFFLINE
                  </StatusBadge>
                </div>
                <p className="max-w-[68ch] text-xs leading-relaxed text-[#524B40]">
                  Connect the ROADGUARD API service to load traffic observations, forecasts, risk
                  assessments and anomaly events.
                </p>
                <div className="flex flex-wrap items-center gap-x-4 gap-y-1 pt-0.5 text-[11px] text-[#6A6154]">
                  <span>
                    Endpoint: <code className="font-mono text-[#17140D]">{resolveApiBaseUrl()}</code>
                  </span>
                  {lastAttemptUtc ? (
                    <span>Last connection attempt: {formatShortUtcTime(lastAttemptUtc)}</span>
                  ) : null}
                  <span>Health check path: /api/v1/health</span>
                </div>
              </div>
            </div>

            <Button
              variant="primary"
              size="sm"
              onClick={() => void loadDashboard(true)}
              disabled={loading}
              className="shrink-0"
            >
              <RefreshCw size={14} className={loading ? 'animate-spin' : ''} aria-hidden="true" />
              <span>Retry Connection</span>
            </Button>
          </div>
        </div>
      ) : null}

      <div className="grid-metrics">
        <MetricCard
          tone="charcoal"
          accentColor="teal"
          title="Latest Traffic Measurement"
          value={latestMeasurementDisplay}
          trend={historySummary.latestValidSpeedMph !== null && !historyErr ? 'Observed' : undefined}
          trendTone="teal"
          foot={
            historySummary.latestObservedAtUtc
              ? `Sensor 773869 · ${formatShortUtcTime(historySummary.latestObservedAtUtc)}`
              : 'Awaiting traffic data'
          }
          icon={<Activity size={17} />}
        />

        <MetricCard
          accentColor="purple"
          title="XGBoost Forecast (+15m)"
          value={forecastDisplay}
          trend={forecast ? `+${forecast.forecast_horizon_minutes}m Horizon` : undefined}
          trendTone="purple"
          foot={
            forecast
              ? `${forecast.model_name} · Sensor ${forecast.sensor_id}`
              : 'Forecast unavailable'
          }
          icon={<TrendingUp size={17} />}
        />

        <MetricCard
          accentColor="coral"
          title="Latest Risk Score"
          value={riskDisplay}
          trend={latestRisk ? latestRisk.risk_category : undefined}
          trendTone="hypothetical"
          foot={
            latestRisk
              ? 'Scenario-based propensity (uncalibrated)'
              : 'No risk assessment available'
          }
          icon={<ShieldAlert size={17} />}
        />

        <MetricCard
          accentColor="mustard"
          title="Anomaly Events"
          value={anomalyDisplay}
          trend={anomalyErr ? undefined : `${flaggedAnomalies} Flagged`}
          trendTone={flaggedAnomalies > 0 ? 'coral' : 'teal'}
          foot={
            anomalyErr
              ? 'No anomaly observations available'
              : anomalies.length === 0
                ? 'Zero anomaly detections returned'
                : 'Unconfirmed statistical outliers'
          }
          icon={<AlertTriangle size={17} />}
        />
      </div>

      {forecastErr && !isOffline ? (
        <div className="mt-5">
          <ErrorState
            title="Live forecast request failed"
            message={forecastErr}
            action={
              <Button
                variant="primary"
                size="sm"
                onClick={() => void runQuickForecast()}
                disabled={forecastBusy}
              >
                Retry
              </Button>
            }
          />
        </div>
      ) : null}

      <div className="main-grid">
        <TrafficChart
          records={history}
          forecast={forecast}
          loading={loading}
          error={historyErr && !forecast && !isOffline ? historyErr : null}
          isStale={servedFromCache}
          onRetry={() => void loadDashboard(true)}
        />

        <div className="space-y-5">
          <RiskPanel prediction={latestRisk} loading={loading} error={isOffline ? null : riskErr} tone="charcoal" />

          <DataCard tone="white">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="panel-title">System Readiness</div>
              {health ? (
                <StatusBadge tone={toneFromStatus(health.overall_status)} dot>
                  {health.overall_status} ({readyCount}/{health.components.length})
                </StatusBadge>
              ) : (
                <StatusBadge tone="neutral" dot>
                  {loading ? 'CONNECTING' : 'UNAVAILABLE'}
                </StatusBadge>
              )}
            </div>
            <div className="panel-subtitle">
              Backend services reported by <code className="font-mono">/api/v1/health</code>
              {lastUpdatedUtc ? ` · Checked ${formatShortUtcTime(lastUpdatedUtc)}` : ''}
            </div>

            <div className="mt-3 space-y-2">
              {!health ? (
                <div className="rounded-[12px] border-2 border-[var(--rg-border-default)] bg-[var(--rg-cream-elevated)] px-3.5 py-3 text-xs text-[var(--rg-ink-muted)]">
                  Individual component readiness cannot be verified while the ROADGUARD API is
                  disconnected.
                </div>
              ) : (
                health.components.map((comp) => (
                  <div className="status-row" key={comp.name}>
                    <div className="min-w-0 flex-1">
                      <div className="font-semibold capitalize text-[var(--rg-charcoal)]">
                        {comp.name.replaceAll('_', ' ')}
                      </div>
                      {comp.detail ? (
                        <div className="truncate text-[11px] text-[var(--rg-ink-muted)]" title={comp.detail}>
                          {comp.detail}
                        </div>
                      ) : null}
                    </div>
                    <StatusBadge tone={toneFromStatus(comp.status)} dot>
                      {comp.status}
                    </StatusBadge>
                  </div>
                ))
              )}
            </div>

            <div className="footer-note flex flex-wrap items-center justify-between gap-2">
              <span>Coverage: 532 traffic sensors · 87 MoRTH 2024 crash zones</span>
              {lastAttemptUtc ? (
                <span>Last check: {formatShortUtcTime(lastAttemptUtc)}</span>
              ) : null}
            </div>
          </DataCard>
        </div>
      </div>

      <div className="mt-5">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <div className="text-xs font-semibold text-[var(--rg-ink-muted)]">
            {anomalies.length > 0
              ? `Showing ${Math.min(5, anomalies.length)} most recent anomaly detections`
              : 'Recent anomaly detections'}
          </div>
          <Link
            href="/risk"
            className="text-xs font-semibold text-[var(--rg-charcoal)] underline decoration-[var(--rg-coral)] underline-offset-4 hover:text-[var(--rg-coral)]"
          >
            Inspect risk &amp; full anomaly log &rarr;
          </Link>
        </div>
        <AlertList events={anomalies.slice(0, 5)} loading={loading} error={isOffline ? null : anomalyErr} />
      </div>

      {/* Analytical Modules Directory */}
      <section aria-label="Analytical workspace modules" className="mt-6">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2 className="rg-font-display text-base font-extrabold text-[var(--rg-ink)]">
            Analytical Workspaces
          </h2>
          <span className="text-xs font-medium text-[var(--rg-ink-muted)]">
            Direct access to ROADGUARD ML, Geospatial, RAG &amp; Reporting modules
          </span>
        </div>

        <div className="grid gap-3.5 sm:grid-cols-2 lg:grid-cols-5">
          {[
            {
              href: '/risk?view=geo',
              title: 'Hotspot Analysis',
              desc: 'WGS84 crash centroids & road segments',
              chip: 'rg-icon-chip-coral',
              icon: MapPin,
            },
            {
              href: '/risk?view=explain',
              title: 'Explainable AI',
              desc: 'Local SHAP feature attributions',
              chip: 'rg-icon-chip-purple',
              icon: Sparkles,
            },
            {
              href: '/assistant?panel=knowledge',
              title: 'Safety Knowledge',
              desc: 'Hybrid RAG regulations & research',
              chip: 'rg-icon-chip-sky',
              icon: BookOpen,
            },
            {
              href: '/assistant?panel=chat',
              title: 'AI Assistant',
              desc: 'Grounded tool-calling synthesis',
              chip: 'rg-icon-chip-violet',
              icon: BotMessageSquare,
            },
            {
              href: '/scenarios?tab=reports',
              title: 'Validated Reports',
              desc: 'What-if simulations & JSON/MD export',
              chip: 'rg-icon-chip-mustard',
              icon: FileBarChart2,
            },
          ].map(({ href, title, desc, chip, icon: Icon }) => (
            <Link
              key={href}
              href={href}
              className="group flex flex-col justify-between rounded-[16px] border-2 border-[var(--rg-ink)] bg-white p-4 shadow-[3px_3px_0_0_#17140D] transition-[transform,box-shadow] duration-150 hover:translate-x-[2px] hover:translate-y-[2px] hover:shadow-[1px_1px_0_0_#17140D]"
            >
              <div className="flex items-start justify-between gap-2">
                <span className={`rg-icon-chip rg-icon-chip-sm ${chip}`}>
                  <Icon size={15} />
                </span>
                <ArrowRight
                  size={15}
                  aria-hidden="true"
                  className="text-[var(--rg-ink-muted)] transition-transform duration-150 group-hover:translate-x-0.5 group-hover:text-[var(--rg-purple)]"
                />
              </div>
              <div className="mt-3">
                <div className="rg-font-display text-sm font-bold text-[var(--rg-ink)]">{title}</div>
                <p className="mt-0.5 text-xs text-[var(--rg-ink-muted)]">{desc}</p>
              </div>
            </Link>
          ))}
        </div>
      </section>
    </AppShell>
  );
}
