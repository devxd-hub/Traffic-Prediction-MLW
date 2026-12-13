'use client';

import { useCallback, useEffect, useMemo, useState } from 'react';
import { Activity, Clock, Compass, Play, RefreshCw } from 'lucide-react';
import AppShell from '../components/AppShell';
import TrafficChart from '../components/TrafficChart';
import TrafficForecastChart from '../components/TrafficForecastChart';
import Wgs84Map from '../components/Wgs84Map';
import {
  Button,
  Checkbox,
  DataCard,
  ErrorState,
  FormField,
  Input,
  MetricCard,
  SectionHeading,
  Select,
  StatusBadge,
  Tabs,
} from '../../components/ui';
import {
  fetchRiskHotspots,
  fetchTrafficHistory,
  fetchTrafficSensors,
  fetchTrafficWindow,
  postTrafficForecast,
} from '../../lib/api';
import { fetchWithQueryCache } from '../../lib/queryCache';
import { formatShortUtcTime, summarizeTrafficHistory } from '../../lib/trafficSeries';
import { formatApiErrorMessage } from '../../lib/useAsyncAction';
import type {
  RiskHotspotsData,
  TrafficForecastData,
  TrafficHistoryRecord,
  TrafficSensorSummary,
  TrafficWindowData,
} from '../../types/roadguard';

const TRAFFIC_CACHE_TTL_MS = 30_000;

export default function TrafficAndMapPage() {
  const [datasetId, setDatasetId] = useState<'metr_la' | 'pems_bay'>('metr_la');
  const [modelName, setModelName] = useState<string>('xgboost');
  const [horizon, setHorizon] = useState<15 | 30 | 60>(15);
  const [sensorId, setSensorId] = useState<string>('773869');
  const [sensors, setSensors] = useState<TrafficSensorSummary[]>([]);
  const [sensorsErr, setSensorsErr] = useState<string | null>(null);
  const [testIndex, setTestIndex] = useState<number>(0);
  const [persistForecast, setPersistForecast] = useState<boolean>(false);

  const [forecast, setForecast] = useState<TrafficForecastData | null>(null);
  const [windowData, setWindowData] = useState<TrafficWindowData | null>(null);
  const [fcLoading, setFcLoading] = useState<boolean>(true);
  const [fcError, setFcError] = useState<string | null>(null);
  const [fcCode, setFcCode] = useState<string | null>(null);

  const [startUtc, setStartUtc] = useState<string>('');
  const [endUtc, setEndUtc] = useState<string>('');
  const [historyLimit, setHistoryLimit] = useState<24 | 48 | 100>(48);
  const [history, setHistory] = useState<TrafficHistoryRecord[]>([]);
  const [histLoading, setHistLoading] = useState<boolean>(true);
  const [histError, setHistError] = useState<string | null>(null);

  const [lastUpdatedUtc, setLastUpdatedUtc] = useState<string | null>(null);
  const [servedFromCache, setServedFromCache] = useState<boolean>(false);

  // Spatial map state (SRID 4326)
  const [queryMode, setQueryMode] = useState<'bbox' | 'radius'>('bbox');
  const [minLat, setMinLat] = useState<string>('8.00');
  const [minLon, setMinLon] = useState<string>('68.00');
  const [maxLat, setMaxLat] = useState<string>('35.00');
  const [maxLon, setMaxLon] = useState<string>('97.00');
  const [centerLat, setCenterLat] = useState<string>('28.5450');
  const [centerLon, setCenterLon] = useState<string>('77.1200');
  const [radiusM, setRadiusM] = useState<string>('50000');
  const [hotspots, setHotspots] = useState<RiskHotspotsData | null>(null);
  const [mapLoading, setMapLoading] = useState<boolean>(true);
  const [mapError, setMapError] = useState<string | null>(null);

  const loadTrafficIntelligence = useCallback(
    async (
      ds: 'metr_la' | 'pems_bay',
      sid: string,
      opts?: { forceRefresh?: boolean; skipLoadingState?: boolean },
    ) => {
      const cleanSid = sid.trim();
      if (!opts?.skipLoadingState) {
        setHistLoading(true);
        setFcLoading(true);
        setHistError(null);
        setFcError(null);
        setFcCode(null);
      }

      const forceRefresh = Boolean(opts?.forceRefresh) || persistForecast;
      const cacheCfg = { ttlMs: TRAFFIC_CACHE_TTL_MS, forceRefresh };

      const histKey = `traffic:history:${ds}:${cleanSid}:${startUtc.trim()}:${endUtc.trim()}:${historyLimit}`;
      const winKey = `traffic:window:${ds}:${cleanSid}:${testIndex}`;
      const fcKey = `traffic:forecast:${ds}:${modelName}:${horizon}:${cleanSid}:${testIndex}`;

      const [histRes, winRes, fcRes] = await Promise.allSettled([
        fetchWithQueryCache(
          histKey,
          () =>
            fetchTrafficHistory({
              dataset_id: ds,
              sensor_id: cleanSid || undefined,
              start_utc: startUtc.trim() || undefined,
              end_utc: endUtc.trim() || undefined,
              limit: historyLimit,
            }),
          cacheCfg,
        ),
        fetchWithQueryCache(
          winKey,
          () =>
            fetchTrafficWindow({
              dataset_id: ds,
              sensor_id: cleanSid || undefined,
              test_index: testIndex,
            }),
          cacheCfg,
        ),
        fetchWithQueryCache(
          fcKey,
          () =>
            postTrafficForecast({
              dataset_id: ds,
              model: modelName.trim(),
              horizon_minutes: horizon,
              sensor_id: cleanSid || null,
              test_index: testIndex,
              persist: persistForecast,
            }),
          cacheCfg,
        ),
      ]);

      let newestSync: string | null = null;
      let anyCached = false;

      if (histRes.status === 'fulfilled') {
        setHistory(histRes.value.data.data?.records ?? []);
        newestSync = histRes.value.fetchedAtUtc;
        anyCached = anyCached || histRes.value.fromCache;
      } else {
        setHistory([]);
        setHistError(formatApiErrorMessage(histRes.reason).message);
      }

      if (winRes.status === 'fulfilled') {
        setWindowData(winRes.value.data.data ?? null);
        newestSync = newestSync ?? winRes.value.fetchedAtUtc;
        anyCached = anyCached || winRes.value.fromCache;
      } else {
        setWindowData(null);
      }

      if (fcRes.status === 'fulfilled') {
        setForecast(fcRes.value.data.data ?? null);
        newestSync = newestSync ?? fcRes.value.fetchedAtUtc;
        anyCached = anyCached || fcRes.value.fromCache;
      } else {
        const { message, code } = formatApiErrorMessage(fcRes.reason);
        setForecast(null);
        setFcError(message);
        setFcCode(code);
      }

      if (newestSync) setLastUpdatedUtc(newestSync);
      setServedFromCache(anyCached);
      setHistLoading(false);
      setFcLoading(false);
    },
    [endUtc, historyLimit, horizon, modelName, persistForecast, startUtc, testIndex],
  );

  // Load dataset-scoped sensor inventory cleanly
  useEffect(() => {
    let active = true;
    fetchWithQueryCache(
      `traffic:sensors:${datasetId}`,
      () => fetchTrafficSensors({ dataset_id: datasetId, limit: 532 }),
      { ttlMs: 120_000 },
    )
      .then((res) => {
        if (!active) return;
        setSensors(res.data.data?.sensors ?? []);
        setSensorsErr(null);
      })
      .catch((err) => {
        if (!active) return;
        setSensors([]);
        setSensorsErr(formatApiErrorMessage(err).message);
      });
    return () => {
      active = false;
    };
  }, [datasetId]);

  // Initial load on mount (loading states start true; setters execute only after promise resolution)
  useEffect(() => {
    let active = true;
    const cacheCfg = { ttlMs: TRAFFIC_CACHE_TTL_MS };
    Promise.allSettled([
      fetchWithQueryCache(
        'traffic:history:metr_la:773869:::48',
        () => fetchTrafficHistory({ dataset_id: 'metr_la', sensor_id: '773869', limit: 48 }),
        cacheCfg,
      ),
      fetchWithQueryCache(
        'traffic:window:metr_la:773869:0',
        () => fetchTrafficWindow({ dataset_id: 'metr_la', sensor_id: '773869', test_index: 0 }),
        cacheCfg,
      ),
      fetchWithQueryCache(
        'traffic:forecast:metr_la:xgboost:15:773869:0',
        () =>
          postTrafficForecast({
            dataset_id: 'metr_la',
            model: 'xgboost',
            horizon_minutes: 15,
            sensor_id: '773869',
            test_index: 0,
            persist: false,
          }),
        cacheCfg,
      ),
      fetchWithQueryCache(
        'traffic:hotspots:india_bbox',
        () =>
          fetchRiskHotspots({
            min_lat: 8.0,
            min_lon: 68.0,
            max_lat: 35.0,
            max_lon: 97.0,
            include_city_aggregates: true,
            limit: 50,
          }),
        cacheCfg,
      ),
    ]).then(([histRes, winRes, fcRes, hsRes]) => {
      if (!active) return;
      let newestSync: string | null = null;
      let anyCached = false;

      if (histRes.status === 'fulfilled') {
        setHistory(histRes.value.data.data?.records ?? []);
        newestSync = histRes.value.fetchedAtUtc;
        anyCached = anyCached || histRes.value.fromCache;
      } else {
        setHistory([]);
        setHistError(formatApiErrorMessage(histRes.reason).message);
      }

      if (winRes.status === 'fulfilled') {
        setWindowData(winRes.value.data.data ?? null);
        newestSync = newestSync ?? winRes.value.fetchedAtUtc;
        anyCached = anyCached || winRes.value.fromCache;
      } else {
        setWindowData(null);
      }

      if (fcRes.status === 'fulfilled') {
        setForecast(fcRes.value.data.data ?? null);
        newestSync = newestSync ?? fcRes.value.fetchedAtUtc;
        anyCached = anyCached || fcRes.value.fromCache;
      } else {
        const { message, code } = formatApiErrorMessage(fcRes.reason);
        setForecast(null);
        setFcError(message);
        setFcCode(code);
      }

      if (hsRes.status === 'fulfilled') {
        setHotspots(hsRes.value.data.data ?? null);
      } else {
        setMapError(formatApiErrorMessage(hsRes.reason).message);
      }

      if (newestSync) setLastUpdatedUtc(newestSync);
      setServedFromCache(anyCached);
      setHistLoading(false);
      setFcLoading(false);
      setMapLoading(false);
    });
    return () => {
      active = false;
    };
  }, []);

  const activeSensorMeta = useMemo(
    () => sensors.find((s) => s.sensor_id === sensorId.trim()) ?? null,
    [sensors, sensorId],
  );
  const historySummary = useMemo(() => summarizeTrafficHistory(history), [history]);

  async function handleDatasetSwitch(nextDataset: 'metr_la' | 'pems_bay') {
    const defaultSensor = nextDataset === 'metr_la' ? '773869' : '400001';
    setDatasetId(nextDataset);
    setSensorId(defaultSensor);
    setStartUtc('');
    setEndUtc('');
    await loadTrafficIntelligence(nextDataset, defaultSensor);
  }

  async function handleRunSubmit(e: React.FormEvent) {
    e.preventDefault();
    await loadTrafficIntelligence(datasetId, sensorId, { forceRefresh: true });
  }

  async function handleFetchHistoryOnly() {
    setHistLoading(true);
    setHistError(null);
    try {
      const key = `traffic:history:${datasetId}:${sensorId.trim()}:${startUtc.trim()}:${endUtc.trim()}:${historyLimit}`;
      const res = await fetchWithQueryCache(
        key,
        () =>
          fetchTrafficHistory({
            dataset_id: datasetId,
            sensor_id: sensorId.trim() || undefined,
            start_utc: startUtc.trim() || undefined,
            end_utc: endUtc.trim() || undefined,
            limit: historyLimit,
          }),
        { ttlMs: TRAFFIC_CACHE_TTL_MS, forceRefresh: true },
      );
      setHistory(res.data.data?.records ?? []);
      setLastUpdatedUtc(res.fetchedAtUtc);
      setServedFromCache(false);
    } catch (err) {
      setHistError(formatApiErrorMessage(err).message);
    } finally {
      setHistLoading(false);
    }
  }

  async function handleQueryMap(e: React.FormEvent) {
    e.preventDefault();
    setMapLoading(true);
    setMapError(null);
    try {
      const res =
        queryMode === 'bbox'
          ? await fetchRiskHotspots({
              min_lat: Number(minLat),
              min_lon: Number(minLon),
              max_lat: Number(maxLat),
              max_lon: Number(maxLon),
              include_city_aggregates: true,
              limit: 50,
            })
          : await fetchRiskHotspots({
              latitude: Number(centerLat),
              longitude: Number(centerLon),
              radius_m: Number(radiusM),
              include_city_aggregates: true,
              limit: 50,
            });
      setHotspots(res.data ?? null);
    } catch (err) {
      setMapError(formatApiErrorMessage(err).message);
    } finally {
      setMapLoading(false);
    }
  }

  return (
    <AppShell>
      <SectionHeading
        eyebrow="Traffic Intelligence"
        eyebrowColor="purple"
        title="Sensor Telemetry & Speed Forecasting"
        subtitle="Inspect stored historical traffic speeds (mph) and XGBoost forecasts per individual sensor and dataset without merging unrelated sources."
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
            ) : null}
            <Button
              variant="primary"
              size="sm"
              onClick={() => void loadTrafficIntelligence(datasetId, sensorId, { forceRefresh: true })}
              disabled={fcLoading || histLoading}
            >
              <RefreshCw
                size={14}
                className={fcLoading || histLoading ? 'animate-spin' : ''}
                aria-hidden="true"
              />
              <span>Refresh</span>
            </Button>
          </div>
        }
      />

      {/* Focused Traffic Summary Metrics */}
      <div className="grid-metrics mb-5">
        <MetricCard
          tone="charcoal"
          accentColor="teal"
          title="Latest Valid Observation"
          value={
            histError
              ? '—'
              : historySummary.latestValidSpeedMph !== null
                ? `${historySummary.latestValidSpeedMph.toFixed(1)} mph`
                : '—'
          }
          foot={
            historySummary.latestObservedAtUtc
              ? `${datasetId} #${sensorId} · ${formatShortUtcTime(historySummary.latestObservedAtUtc)}`
              : histError
                ? 'Waiting for live connection'
                : 'No valid readings in range'
          }
          icon={<Activity size={17} />}
        />

        <MetricCard
          accentColor="purple"
          title={`Forecast (+${horizon}m)`}
          value={
            fcError
              ? '—'
              : forecast && Number.isFinite(forecast.predicted_value)
                ? `${forecast.predicted_value.toFixed(2)} ${forecast.target_unit}`
                : '—'
          }
          trend={forecast ? forecast.model_name : undefined}
          trendTone="purple"
          foot={
            forecast
              ? `Version ${forecast.model_version} · ${formatShortUtcTime(forecast.forecast_timestamp ?? forecast.prediction_timestamp)}`
              : fcError
                ? 'Waiting for live connection'
                : 'Run forecast to score'
          }
          icon={<Play size={17} />}
        />

        <MetricCard
          accentColor="mustard"
          title="Data Availability"
          value={histError ? '—' : `${historySummary.validRows} / ${historySummary.totalRows}`}
          trend={
            historySummary.missingRows > 0
              ? `${historySummary.missingRows} Gaps`
              : activeSensorMeta
                ? `${activeSensorMeta.zero_reading_pct}% Zero-Outage`
                : undefined
          }
          trendTone={historySummary.missingRows > 0 ? 'degraded' : 'teal'}
          foot={
            activeSensorMeta
              ? `Archive span: ${activeSensorMeta.observation_count.toLocaleString()} steps`
              : 'Measured completeness for active query'
          }
          icon={<Activity size={17} />}
        />

        <MetricCard
          accentColor="sky"
          title="Sensor Geocoding"
          value="0 / 532"
          trend="GPS Pending"
          trendTone="degraded"
          foot="Map coordinates pending · Sensor forecasting active"
          icon={<Compass size={17} />}
        />
      </div>

      {/* Controls + Historical Series Chart */}
      <div className="grid gap-5 lg:grid-cols-12">
        <DataCard tone="white" className="lg:col-span-4">
          <form onSubmit={handleRunSubmit} className="space-y-3.5 text-xs">
            <div className="panel-title flex items-center gap-2">
              <Activity size={16} className="text-[var(--rg-coral)]" aria-hidden="true" />
              Sensor &amp; Forecast Controls
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <div className="sm:col-span-2">
                <FormField label="Dataset" htmlFor="tc-dataset">
                  <Select
                    id="tc-dataset"
                    value={datasetId}
                    onChange={(e) => void handleDatasetSwitch(e.target.value as 'metr_la' | 'pems_bay')}
                  >
                    <option value="metr_la">METR-LA (207 sensors)</option>
                    <option value="pems_bay">PEMS-BAY (325 sensors)</option>
                  </Select>
                </FormField>
              </div>

              <div className="sm:col-span-2">
                <FormField label="Model" htmlFor="tc-model">
                  <Select
                    id="tc-model"
                    value={modelName}
                    onChange={(e) => setModelName(e.target.value)}
                  >
                    <option value="xgboost">XGBoost (Primary Sensor Model)</option>
                    <option value="graph_wavenet">Graph WaveNet (GPS Pending)</option>
                  </Select>
                </FormField>
              </div>

              <FormField label="Forecast Horizon" htmlFor="tc-horizon">
                <Select
                  id="tc-horizon"
                  value={horizon}
                  onChange={(e) => setHorizon(Number(e.target.value) as 15 | 30 | 60)}
                >
                  <option value={15}>15 minutes</option>
                  <option value={30}>30 minutes</option>
                  <option value={60}>60 minutes</option>
                </Select>
              </FormField>

              <FormField
                label={sensors.length > 0 ? `Sensor ID (${sensors.length})` : 'Sensor ID'}
                htmlFor="tc-sensor"
              >
                {sensors.length > 0 ? (
                  <Select
                    id="tc-sensor"
                    value={sensorId}
                    onChange={(e) => setSensorId(e.target.value)}
                    aria-label="Verified Sensor ID"
                  >
                    {sensors.map((s) => (
                      <option key={s.sensor_id} value={s.sensor_id}>
                        {s.sensor_id} (avg {s.mean_speed_nonzero_mph ?? 'N/A'} mph)
                      </option>
                    ))}
                  </Select>
                ) : (
                  <Input
                    id="tc-sensor"
                    value={sensorId}
                    onChange={(e) => setSensorId(e.target.value)}
                    placeholder="e.g. 773869"
                  />
                )}
              </FormField>
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <FormField label="Rows to Fetch" htmlFor="tc-limit">
                <Select
                  id="tc-limit"
                  value={historyLimit}
                  onChange={(e) => setHistoryLimit(Number(e.target.value) as 24 | 48 | 100)}
                >
                  <option value={24}>24 steps (2 hours)</option>
                  <option value={48}>48 steps (4 hours)</option>
                  <option value={100}>100 steps max</option>
                </Select>
              </FormField>

              <FormField label="Test Split Origin Index" htmlFor="tc-test-idx">
                <Input
                  id="tc-test-idx"
                  type="number"
                  min={0}
                  value={testIndex}
                  onChange={(e) => setTestIndex(Math.max(0, Number(e.target.value)))}
                />
              </FormField>
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <FormField
                label="Start UTC (optional)"
                htmlFor="tc-start"
                hint={datasetId === 'metr_la' ? 'Sample: 2012-06-04T04:45:00Z' : 'Sample: 2017-05-25T19:20:00Z'}
              >
                <Input
                  id="tc-start"
                  value={startUtc}
                  onChange={(e) => setStartUtc(e.target.value)}
                  placeholder="ISO UTC timestamp"
                />
              </FormField>
              <FormField
                label="End UTC (optional)"
                htmlFor="tc-end"
                hint={datasetId === 'metr_la' ? 'Sample: 2012-06-04T08:40:00Z' : 'Sample: 2017-05-25T23:15:00Z'}
              >
                <Input
                  id="tc-end"
                  value={endUtc}
                  onChange={(e) => setEndUtc(e.target.value)}
                  placeholder="ISO UTC timestamp"
                />
              </FormField>
            </div>

            <Checkbox
              id="tc-persist"
              label="Persist forecast result to database"
              checked={persistForecast}
              onChange={(e) => setPersistForecast(e.target.checked)}
            />

            <div className="flex flex-wrap gap-2 pt-1">
              <Button type="submit" variant="primary" disabled={fcLoading}>
                <Play size={14} aria-hidden="true" />
                <span>{fcLoading ? 'Running Forecast...' : 'Run Forecast & History'}</span>
              </Button>
              <Button
                type="button"
                variant="outline"
                onClick={() => void handleFetchHistoryOnly()}
                disabled={histLoading}
              >
                {histLoading ? 'Querying...' : 'History Only'}
              </Button>
            </div>

            {sensorsErr ? <ErrorState title="Sensor inventory unavailable" message={sensorsErr} /> : null}
          </form>
        </DataCard>

        <div className="min-w-0 space-y-5 lg:col-span-8">
          <TrafficChart
            title={`Historical Telemetry — ${datasetId} Sensor ${sensorId}`}
            records={history}
            forecast={forecast}
            loading={histLoading}
            error={histError}
            isStale={servedFromCache}
            onRetry={() => void loadTrafficIntelligence(datasetId, sensorId, { forceRefresh: true })}
          />

          <TrafficForecastChart
            windowData={windowData}
            forecast={forecast}
            loading={fcLoading}
            error={fcError}
            code={fcCode}
          />
        </div>
      </div>

      {/* Spatial Corridor View (WGS84 Crash Centroids & Verified Segments) */}
      <div className="mt-6 grid gap-5 lg:grid-cols-12">
        <DataCard tone="white" className="lg:col-span-4">
          <form onSubmit={handleQueryMap} className="space-y-3.5 text-xs">
            <div className="panel-title flex items-center gap-2">
              <Compass size={16} className="text-[var(--rg-coral)]" aria-hidden="true" />
              WGS84 Spatial Query (Crash Aggregates)
            </div>

            <Tabs
              ariaLabel="Spatial query mode"
              value={queryMode}
              onChange={setQueryMode}
              options={[
                { id: 'bbox', label: 'Bounding Box' },
                { id: 'radius', label: 'Center Radius (m)' },
              ]}
            />

            {queryMode === 'bbox' ? (
              <div className="grid grid-cols-2 gap-2.5">
                <FormField label="Min Lat" htmlFor="map-min-lat">
                  <Input id="map-min-lat" value={minLat} onChange={(e) => setMinLat(e.target.value)} />
                </FormField>
                <FormField label="Max Lat" htmlFor="map-max-lat">
                  <Input id="map-max-lat" value={maxLat} onChange={(e) => setMaxLat(e.target.value)} />
                </FormField>
                <FormField label="Min Lon" htmlFor="map-min-lon">
                  <Input id="map-min-lon" value={minLon} onChange={(e) => setMinLon(e.target.value)} />
                </FormField>
                <FormField label="Max Lon" htmlFor="map-max-lon">
                  <Input id="map-max-lon" value={maxLon} onChange={(e) => setMaxLon(e.target.value)} />
                </FormField>
              </div>
            ) : (
              <div className="space-y-2.5">
                <div className="grid grid-cols-2 gap-2.5">
                  <FormField label="Latitude (WGS84)" htmlFor="map-center-lat">
                    <Input id="map-center-lat" value={centerLat} onChange={(e) => setCenterLat(e.target.value)} />
                  </FormField>
                  <FormField label="Longitude (WGS84)" htmlFor="map-center-lon">
                    <Input id="map-center-lon" value={centerLon} onChange={(e) => setCenterLon(e.target.value)} />
                  </FormField>
                </div>
                <FormField label="Radius (meters, max 50,000)" htmlFor="map-radius">
                  <Input id="map-radius" value={radiusM} onChange={(e) => setRadiusM(e.target.value)} />
                </FormField>
              </div>
            )}

            <Button type="submit" variant="secondary" disabled={mapLoading} className="w-full">
              {mapLoading ? 'Querying Map...' : 'Load Map Hotspots'}
            </Button>

            <p className="text-[11px] leading-relaxed text-[var(--rg-ink-muted)]">
              SRID 4326 decimal coordinates only. MoRTH crash aggregates represent city/state centroids (road_id=null); LA/Bay Area loop detectors remain unmapped (0/532 geocoded).
            </p>
          </form>
        </DataCard>

        <div className="min-w-0 lg:col-span-8">
          <Wgs84Map data={hotspots} loading={mapLoading} error={mapError} />
        </div>
      </div>
    </AppShell>
  );
}
