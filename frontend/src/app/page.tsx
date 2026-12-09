'use client';

import { useCallback, useEffect, useState } from 'react';
import Link from 'next/link';
import {
  Activity,
  AlertTriangle,
  Clock,
  RefreshCw,
  ShieldAlert,
  TrendingUp,
} from 'lucide-react';
import AppShell from './components/AppShell';
import TrafficChart from './components/TrafficChart';
import RiskPanel from './components/RiskPanel';
import AlertList from './components/AlertList';
import {
  Button,
  DataCard,
  ErrorState,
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
  const [servedFromCache, setServedFromCache] = useState<boolean>(false);

  const [historyErr, setHistoryErr] = useState<string | null>(null);
  const [anomalyErr, setAnomalyErr] = useState<string | null>(null);
  const [riskErr, setRiskErr] = useState<string | null>(null);
  const [forecastBusy, setForecastBusy] = useState<boolean>(false);
  const [forecastErr, setForecastErr] = useState<string | null>(null);

  const loadDashboard = useCallback(async (forceRefresh = false) => {
    setLoading(true);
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

  const historySummary = summarizeTrafficHistory(history);
  const latestMeasurementDisplay = historyErr
    ? 'Unavailable'
    : historySummary.latestValidSpeedMph !== null
      ? `${historySummary.latestValidSpeedMph.toFixed(1)} mph`
      : 'Unavailable';

  const forecastDisplay = forecastErr
    ? 'Unavailable'
    : forecast && Number.isFinite(forecast.predicted_value)
      ? `${forecast.predicted_value.toFixed(1)} ${forecast.target_unit}`
      : 'Unavailable';

  const riskDisplay = riskErr
    ? 'Unavailable'
    : latestRisk && Number.isFinite(latestRisk.relative_risk_score)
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
        title="Traffic & Safety Intelligence"
        subtitle="Real-time operational snapshot across sensor speed telemetry, XGBoost corridor forecasts, uncalibrated risk scoring, anomaly events, and backend readiness."
        actions={
          <div className="flex flex-wrap items-center gap-2.5">
            {lastUpdatedUtc ? (
              <StatusBadge tone={servedFromCache ? 'degraded' : 'neutral'}>
                <Clock size={12} aria-hidden="true" />
                <span>
                  {servedFromCache ? 'Cached · ' : 'Updated · '}
                  {formatShortUtcTime(lastUpdatedUtc)}
                </span>
              </StatusBadge>
            ) : null}
            <Button
              variant="secondary"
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

      {loading && !lastUpdatedUtc ? (
        <div className="mb-5">
          <LoadingState message="Synchronizing overview panels with ROADGUARD API..." />
        </div>
      ) : null}

      <div className="grid-metrics">
        <MetricCard
          tone="charcoal"
          accentCoral
          title="Latest Traffic Measurement"
          value={latestMeasurementDisplay}
          foot={
            historySummary.latestObservedAtUtc
              ? `Sensor 773869 (metr_la) · ${formatShortUtcTime(historySummary.latestObservedAtUtc)}`
              : historyErr ?? 'No stored observation rows available'
          }
          icon={<Activity size={17} />}
        />

        <MetricCard
          title="XGBoost Forecast (+15m)"
          value={forecastDisplay}
          trend={forecast ? `+${forecast.forecast_horizon_minutes}m Horizon` : undefined}
          trendTone="coral"
          foot={
            forecast
              ? `${forecast.model_name} (${forecast.model_version}) · Sensor ${forecast.sensor_id}`
              : forecastErr ?? 'Forecast inference unavailable'
          }
          icon={<TrendingUp size={17} />}
        />

        <MetricCard
          title="Latest Risk Score"
          value={riskDisplay}
          trend={latestRisk ? latestRisk.risk_category : undefined}
          trendTone="hypothetical"
          foot={
            latestRisk
              ? `${latestRisk.calibration_status} · Hypothetical scenario`
              : riskErr ?? 'No persisted risk evaluation'
          }
          icon={<ShieldAlert size={17} />}
        />

        <MetricCard
          title="Anomaly Events"
          value={anomalyDisplay}
          trend={anomalyErr ? undefined : `${flaggedAnomalies} Flagged`}
          trendTone={flaggedAnomalies > 0 ? 'coral' : 'neutral'}
          foot={
            anomalyErr ??
            'IsolationForest events (is_confirmed_incident = false)'
          }
          icon={<AlertTriangle size={17} />}
        />
      </div>

      {forecastErr ? (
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
          error={historyErr && !forecast ? historyErr : null}
          isStale={servedFromCache}
        />

        <div className="space-y-5">
          <RiskPanel prediction={latestRisk} loading={loading} error={riskErr} tone="charcoal" />

          <DataCard tone="white">
            <div className="flex items-center justify-between gap-2">
              <div className="panel-title">Model Status &amp; Readiness</div>
              {health ? (
                <StatusBadge tone={toneFromStatus(health.overall_status)} dot>
                  {health.overall_status} ({readyCount}/{health.components.length})
                </StatusBadge>
              ) : (
                <StatusBadge tone="coral" dot>
                  OFFLINE
                </StatusBadge>
              )}
            </div>
            <div className="panel-subtitle">
              Live service and dataset coverage checks from GET /api/v1/health
            </div>

            <div className="mt-3 space-y-2">
              {!health ? (
                <ErrorState
                  title="Health endpoint unreachable"
                  message={
                    healthErr ??
                    'Start FastAPI on port 8000 or verify NEXT_PUBLIC_API_BASE_URL.'
                  }
                />
              ) : (
                health.components.map((comp) => (
                  <div className="status-row" key={comp.name} title={comp.detail}>
                    <span className="font-medium capitalize text-[var(--rg-charcoal)]">
                      {comp.name.replaceAll('_', ' ')}
                    </span>
                    <StatusBadge tone={toneFromStatus(comp.status)} dot>
                      {comp.status}
                    </StatusBadge>
                  </div>
                ))
              )}
            </div>

            <div className="footer-note">
              Coverage: 532 sensors (0/532 geocoded; graph models blocked), 87 MoRTH 2024 crash centroids, live weather unavailable.
            </div>
          </DataCard>
        </div>
      </div>

      <div className="mt-5">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <div className="text-xs font-semibold text-[var(--rg-ink-muted)]">
            Showing {Math.min(5, anomalies.length)} most recent anomaly detections
          </div>
          <Link
            href="/risk"
            className="text-xs font-semibold text-[var(--rg-charcoal)] underline decoration-[var(--rg-coral)] underline-offset-4 hover:text-[var(--rg-coral)]"
          >
            Inspect risk &amp; full anomaly log &rarr;
          </Link>
        </div>
        <AlertList events={anomalies.slice(0, 5)} loading={loading} error={anomalyErr} />
      </div>
    </AppShell>
  );
}
