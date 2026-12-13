'use client';

import { Suspense, useEffect, useState } from 'react';
import { useSearchParams } from 'next/navigation';
import { AlertTriangle, MapPin, Play, ShieldAlert, Sparkles } from 'lucide-react';
import AppShell from '../components/AppShell';
import RiskPanel from '../components/RiskPanel';
import ShapExplanationPanel from '../components/ShapExplanationPanel';
import AlertList from '../components/AlertList';
import Wgs84Map from '../components/Wgs84Map';
import {
  AlertBanner,
  Button,
  Checkbox,
  DataCard,
  EmptyState,
  ErrorState,
  FormField,
  Input,
  LoadingState,
  SectionHeading,
  Select,
  Tabs,
} from '../../components/ui';
import {
  fetchAnomalyEvents,
  fetchRiskHotspots,
  fetchRiskSamples,
  fetchTrafficSensors,
  postAnomalyDetect,
  postRiskExplain,
  postRiskPredict,
} from '../../lib/api';
import { formatApiErrorMessage } from '../../lib/useAsyncAction';
import type {
  AccidentRiskFeatureInput,
  AnomalyEvent,
  ExplanationSummary,
  RiskDatasetSample,
  RiskHotspotsData,
  RiskModelId,
  RiskPredictionData,
  TrafficSensorSummary,
} from '../../types/roadguard';

type SectionView = 'all' | 'risk' | 'anomalies' | 'geo' | 'explain';

function resolveSectionView(param: string | null): SectionView {
  if (param === 'risk' || param === 'anomalies' || param === 'geo' || param === 'explain') {
    return param;
  }
  return 'all';
}

function RiskViewParamSync({ onSync }: { onSync: (next: SectionView) => void }) {
  const searchParams = useSearchParams();
  const view = searchParams.get('view');

  useEffect(() => {
    if (view) {
      onSync(resolveSectionView(view));
    }
  }, [view, onSync]);

  return null;
}

const EMPTY_RISK_FORM: AccidentRiskFeatureInput = {
  model_id: 'logistic_regression',
  Weather: 'Clear',
  Road_Type: 'Highway',
  Time_of_Day: 'Morning',
  Traffic_Density: 1.0,
  Speed_Limit: 60.0,
  Number_of_Vehicles: 4.0,
  Driver_Alcohol: 0.0,
  Road_Condition: 'Dry',
  Vehicle_Type: 'Car',
  Driver_Age: 35.0,
  Driver_Experience: 10.0,
  Road_Light_Condition: 'Daylight',
  allow_missing_feature_values: false,
  persist: false,
};

export default function RiskAndAnomaliesPage() {
  const [sectionTab, setSectionTab] = useState<SectionView>('all');

  // Section 1: Scenario-Based Relative Accident Risk & SHAP
  const [samples, setSamples] = useState<RiskDatasetSample[]>([]);
  const [selectedSampleId, setSelectedSampleId] = useState<string>('');
  const [form, setForm] = useState<AccidentRiskFeatureInput>(EMPTY_RISK_FORM);
  const [prediction, setPrediction] = useState<RiskPredictionData | null>(null);
  const [riskExp, setRiskExp] = useState<ExplanationSummary | null>(null);
  const [riskLoading, setRiskLoading] = useState(true);
  const [expLoading, setExpLoading] = useState(false);
  const [riskError, setRiskError] = useState<string | null>(null);

  // Section 2: Unsupervised Anomaly Detection
  const [anomDataset, setAnomDataset] = useState<'metr_la' | 'pems_bay'>('metr_la');
  const [anomSensors, setAnomSensors] = useState<TrafficSensorSummary[]>([]);
  const [anomSensor, setAnomSensor] = useState('765171');
  const [anomStatusFilter, setAnomStatusFilter] = useState<string>('');
  const [anomIndex, setAnomIndex] = useState(0);
  const [anomPersist, setAnomPersist] = useState(false);
  const [anomLoading, setAnomLoading] = useState(true);
  const [anomError, setAnomError] = useState<string | null>(null);
  const [events, setEvents] = useState<AnomalyEvent[]>([]);
  const [anomExp, setAnomExp] = useState<ExplanationSummary | null>(null);

  // Section 3: Geographic Coverage
  const [geoData, setGeoData] = useState<RiskHotspotsData | null>(null);
  const [geoLoading, setGeoLoading] = useState(true);
  const [geoError, setGeoError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;

    fetchRiskSamples({ limit: 15 })
      .then((res) => {
        if (!active) return;
        const rows = res.data?.samples ?? [];
        setSamples(rows);
        if (rows.length > 0) {
          setSelectedSampleId(rows[0].record_id);
          setForm((prev) => ({ ...prev, ...rows[0].features }));
        }
        const lp = res.data?.latest_prediction;
        if (lp && typeof lp === 'object') {
          setPrediction({
            prediction_id: String(lp.prediction_id ?? 'db_prediction'),
            prediction_timestamp: typeof lp.prediction_timestamp_utc === 'string' ? lp.prediction_timestamp_utc : undefined,
            road_or_geographical_identifier: null,
            relative_risk_score: Number(lp.predicted_value ?? 0),
            predicted_class: Number(lp.predicted_class ?? 0),
            risk_category: String(lp.risk_category ?? 'unknown'),
            decision_threshold: Number(lp.decision_threshold ?? 0.4),
            model_name: String(lp.model_name ?? 'logistic_regression'),
            model_version: String(lp.model_version ?? ''),
            calibration_status: String(lp.calibration_status ?? 'NOT_CALIBRATED'),
            is_hypothetical: Boolean(lp.is_hypothetical ?? true),
            persisted: true,
            warnings: [],
          });
        }
      })
      .catch((err) => {
        if (active) setRiskError(formatApiErrorMessage(err).message);
      })
      .finally(() => {
        if (active) setRiskLoading(false);
      });

    fetchAnomalyEvents({ limit: 25 })
      .then((res) => {
        if (!active) return;
        setEvents(res.data?.events ?? []);
      })
      .catch((err) => {
        if (active) setAnomError(formatApiErrorMessage(err).message);
      })
      .finally(() => {
        if (active) setAnomLoading(false);
      });

    fetchRiskHotspots({
      min_lat: 8.0,
      min_lon: 68.0,
      max_lat: 35.0,
      max_lon: 97.0,
      include_city_aggregates: true,
      limit: 50,
    })
      .then((res) => {
        if (active) setGeoData(res.data ?? null);
      })
      .catch((err) => {
        if (active) setGeoError(formatApiErrorMessage(err).message);
      })
      .finally(() => {
        if (active) setGeoLoading(false);
      });

    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;
    fetchTrafficSensors({ dataset_id: anomDataset, limit: 532 })
      .then((res) => {
        if (active) setAnomSensors(res.data?.sensors ?? []);
      })
      .catch(() => {
        if (active) setAnomSensors([]);
      });
    return () => {
      active = false;
    };
  }, [anomDataset]);

  function applyDatasetSample(recId: string) {
    setSelectedSampleId(recId);
    const match = samples.find((s) => s.record_id === recId);
    if (match) {
      setForm((prev) => ({ ...prev, ...match.features }));
    }
  }

  async function runRiskPredict() {
    setRiskLoading(true);
    setRiskError(null);
    try {
      const res = await postRiskPredict(form);
      setPrediction(res.data ?? null);
    } catch (err) {
      setRiskError(formatApiErrorMessage(err).message);
    } finally {
      setRiskLoading(false);
    }
  }

  async function runRiskExplain() {
    setExpLoading(true);
    setRiskError(null);
    try {
      const res = await postRiskExplain(form);
      if (res.data) {
        setPrediction(res.data.prediction);
        setRiskExp(res.data.explanation);
      }
    } catch (err) {
      setRiskError(formatApiErrorMessage(err).message);
    } finally {
      setExpLoading(false);
    }
  }

  async function runAnomalyDetect() {
    setAnomLoading(true);
    setAnomError(null);
    try {
      const res = await postAnomalyDetect({
        dataset_id: anomDataset,
        sensor_id: anomSensor.trim() || null,
        test_index: anomIndex,
        observations: null,
        include_explanation: true,
        persist: anomPersist,
      });
      if (res.data) {
        setEvents((prev) => [res.data!.event, ...prev.filter((x) => x.event_id !== res.data!.event.event_id)]);
        setAnomExp(res.data.explanation);
      }
    } catch (err) {
      setAnomError(formatApiErrorMessage(err).message);
    } finally {
      setAnomLoading(false);
    }
  }

  async function loadStoredAnomalies(statusOverride?: string) {
    setAnomLoading(true);
    setAnomError(null);
    const filterVal = statusOverride !== undefined ? statusOverride : anomStatusFilter;
    try {
      const res = await fetchAnomalyEvents({
        dataset_id: anomDataset,
        detection_status: filterVal || undefined,
        limit: 25,
      });
      setEvents(res.data?.events ?? []);
    } catch (err) {
      setAnomError(formatApiErrorMessage(err).message);
    } finally {
      setAnomLoading(false);
    }
  }

  const showRisk = sectionTab === 'all' || sectionTab === 'risk' || sectionTab === 'explain';
  const showAnomalies = sectionTab === 'all' || sectionTab === 'anomalies';
  const showGeo = sectionTab === 'all' || sectionTab === 'geo';
  const explainFocused = sectionTab === 'explain';

  const hasValidGeoRecords = Boolean(
    geoData && (geoData.hotspots.length > 0 || geoData.nearby_recorded_accidents.length > 0),
  );

  return (
    <AppShell>
      <Suspense fallback={null}>
        <RiskViewParamSync onSync={setSectionTab} />
      </Suspense>

      <SectionHeading
        eyebrow="Risk Scoring, Anomalies & Geo Context"
        eyebrowColor="coral"
        title="Accident Risk, Anomalies & Explainability"
        subtitle="Strict separation between uncalibrated scenario risk predictions, unsupervised traffic anomalies, verified geographic crash records, and SHAP feature attributions."
        actions={
          <Tabs
            ariaLabel="Filter page sections"
            value={sectionTab}
            onChange={setSectionTab}
            options={[
              { id: 'all', label: 'All Sections' },
              { id: 'risk', label: 'Accident Risk' },
              { id: 'anomalies', label: 'Anomalies' },
              { id: 'geo', label: 'Hotspots' },
              { id: 'explain', label: 'Explainable AI' },
            ]}
          />
        }
      />

      {/* SECTION 1: ACCIDENT RISK & FEATURE CONTRIBUTIONS */}
      {showRisk ? (
        <section aria-labelledby="risk-section-title" className="space-y-4">
          <div className="flex flex-wrap items-baseline justify-between gap-2 border-b-2 border-[var(--rg-ink)] pb-2">
            <h2 id="risk-section-title" className="rg-font-display text-base font-extrabold text-[var(--rg-charcoal)]">
              {explainFocused
                ? 'Explainable AI (SHAP Feature Attribution) & Scenario Inputs'
                : '1. Scenario-Based Accident Risk & Feature Contributions'}
            </h2>
            <span className="text-xs text-[var(--rg-ink-muted)]">
              Relative propensity score (`NOT_CALIBRATED`) — never an accident probability
            </span>
          </div>

          <div className="grid gap-5 lg:grid-cols-12">
            <DataCard tone="white" className="lg:col-span-5 space-y-3.5 text-xs">
              <div className="panel-title flex items-center gap-2">
                <ShieldAlert size={16} className="text-[var(--rg-coral)]" aria-hidden="true" />
                12-Feature Scenario Inputs
              </div>

              {samples.length > 0 ? (
                <div className="rounded-xl border border-[var(--rg-border-default)] bg-[var(--rg-cream-elevated)] p-3">
                  <FormField label="Load Real Test Record (accident_risk_prepared.csv)" htmlFor="rk-sample">
                    <Select
                      id="rk-sample"
                      value={selectedSampleId}
                      onChange={(e) => applyDatasetSample(e.target.value)}
                    >
                      {samples.map((s) => (
                        <option key={s.record_id} value={s.record_id}>
                          {s.record_id} · {s.features.Weather} / {s.features.Road_Type} / {s.features.Speed_Limit} limit
                        </option>
                      ))}
                    </Select>
                  </FormField>
                </div>
              ) : null}

              <FormField label="Scoring Model" htmlFor="rk-model">
                <Select
                  id="rk-model"
                  value={form.model_id}
                  onChange={(e) => setForm({ ...form, model_id: e.target.value as RiskModelId })}
                >
                  <option value="logistic_regression">Logistic Regression (Default)</option>
                  <option value="random_forest">Random Forest</option>
                  <option value="xgboost">XGBoost</option>
                </Select>
              </FormField>

              {/* Group 1: Weather & Surface Conditions */}
              <fieldset className="rounded-[14px] border-2 border-[var(--rg-ink)] bg-[var(--rg-cream-elevated)] p-3">
                <legend className="px-1.5 text-[11px] font-extrabold uppercase tracking-wider text-[#0B3F75]">
                  Weather Conditions
                </legend>
                <div className="grid gap-3 sm:grid-cols-2">
                  <FormField label="Weather" htmlFor="rk-weather">
                    <Select
                      id="rk-weather"
                      value={form.Weather}
                      onChange={(e) => setForm({ ...form, Weather: e.target.value })}
                    >
                      {['Clear', 'Rainy', 'Foggy', 'Stormy', 'Snowy'].map((v) => (
                        <option key={v} value={v}>
                          {v}
                        </option>
                      ))}
                    </Select>
                  </FormField>

                  <FormField label="Road Condition" htmlFor="rk-road-cond">
                    <Select
                      id="rk-road-cond"
                      value={form.Road_Condition}
                      onChange={(e) => setForm({ ...form, Road_Condition: e.target.value })}
                    >
                      {['Dry', 'Wet', 'Icy', 'Under Construction'].map((v) => (
                        <option key={v} value={v}>
                          {v}
                        </option>
                      ))}
                    </Select>
                  </FormField>
                </div>
              </fieldset>

              {/* Group 2: Temporal Conditions */}
              <fieldset className="rounded-[14px] border-2 border-[var(--rg-ink)] bg-[var(--rg-cream-elevated)] p-3">
                <legend className="px-1.5 text-[11px] font-extrabold uppercase tracking-wider text-[#78008F]">
                  Temporal Conditions
                </legend>
                <div className="grid gap-3 sm:grid-cols-2">
                  <FormField label="Time of Day" htmlFor="rk-time">
                    <Select
                      id="rk-time"
                      value={form.Time_of_Day}
                      onChange={(e) => setForm({ ...form, Time_of_Day: e.target.value })}
                    >
                      {['Morning', 'Afternoon', 'Evening', 'Night'].map((v) => (
                        <option key={v} value={v}>
                          {v}
                        </option>
                      ))}
                    </Select>
                  </FormField>

                  <FormField label="Road Light" htmlFor="rk-light">
                    <Select
                      id="rk-light"
                      value={form.Road_Light_Condition}
                      onChange={(e) => setForm({ ...form, Road_Light_Condition: e.target.value })}
                    >
                      {['Daylight', 'Artificial Light', 'No Light'].map((v) => (
                        <option key={v} value={v}>
                          {v}
                        </option>
                      ))}
                    </Select>
                  </FormField>
                </div>
              </fieldset>

              {/* Group 3: Road Characteristics */}
              <fieldset className="rounded-[14px] border-2 border-[var(--rg-ink)] bg-[var(--rg-cream-elevated)] p-3">
                <legend className="px-1.5 text-[11px] font-extrabold uppercase tracking-wider text-[#0E6960]">
                  Road Characteristics
                </legend>
                <div className="grid gap-3 sm:grid-cols-2">
                  <FormField label="Road Type" htmlFor="rk-road-type">
                    <Select
                      id="rk-road-type"
                      value={form.Road_Type}
                      onChange={(e) => setForm({ ...form, Road_Type: e.target.value })}
                    >
                      {['City Road', 'Rural Road', 'Highway', 'Mountain Road'].map((v) => (
                        <option key={v} value={v}>
                          {v}
                        </option>
                      ))}
                    </Select>
                  </FormField>

                  <FormField label="Speed Limit (5–200)" htmlFor="rk-speed">
                    <Input
                      id="rk-speed"
                      type="number"
                      min={5}
                      max={200}
                      value={form.Speed_Limit}
                      onChange={(e) => setForm({ ...form, Speed_Limit: Number(e.target.value) })}
                    />
                  </FormField>
                </div>
              </fieldset>

              {/* Group 4: Traffic & Driver Characteristics */}
              <fieldset className="rounded-[14px] border-2 border-[var(--rg-ink)] bg-[var(--rg-cream-elevated)] p-3">
                <legend className="px-1.5 text-[11px] font-extrabold uppercase tracking-wider text-[#6E100E]">
                  Traffic Characteristics
                </legend>
                <div className="grid gap-3 sm:grid-cols-2">
                  <FormField label="Traffic Density (0–3)" htmlFor="rk-density">
                    <Input
                      id="rk-density"
                      type="number"
                      step="0.5"
                      min={0}
                      max={3}
                      value={form.Traffic_Density}
                      onChange={(e) => setForm({ ...form, Traffic_Density: Number(e.target.value) })}
                    />
                  </FormField>

                  <FormField label="Vehicles Count" htmlFor="rk-vehicles">
                    <Input
                      id="rk-vehicles"
                      type="number"
                      min={0}
                      value={form.Number_of_Vehicles}
                      onChange={(e) => setForm({ ...form, Number_of_Vehicles: Number(e.target.value) })}
                    />
                  </FormField>

                  <FormField label="Vehicle Type" htmlFor="rk-vehicle">
                    <Select
                      id="rk-vehicle"
                      value={form.Vehicle_Type}
                      onChange={(e) => setForm({ ...form, Vehicle_Type: e.target.value })}
                    >
                      {['Car', 'Truck', 'Bus', 'Motorcycle'].map((v) => (
                        <option key={v} value={v}>
                          {v}
                        </option>
                      ))}
                    </Select>
                  </FormField>

                  <FormField label="Driver Alcohol (0 or 1)" htmlFor="rk-alcohol">
                    <Select
                      id="rk-alcohol"
                      value={String(form.Driver_Alcohol)}
                      onChange={(e) => setForm({ ...form, Driver_Alcohol: Number(e.target.value) })}
                    >
                      <option value="0">0 (Absent)</option>
                      <option value="1">1 (Present)</option>
                    </Select>
                  </FormField>

                  <FormField label="Driver Age" htmlFor="rk-age">
                    <Input
                      id="rk-age"
                      type="number"
                      min={16}
                      max={100}
                      value={form.Driver_Age}
                      onChange={(e) => setForm({ ...form, Driver_Age: Number(e.target.value) })}
                    />
                  </FormField>

                  <FormField label="Driver Experience (yrs)" htmlFor="rk-exp">
                    <Input
                      id="rk-exp"
                      type="number"
                      min={0}
                      max={80}
                      value={form.Driver_Experience}
                      onChange={(e) => setForm({ ...form, Driver_Experience: Number(e.target.value) })}
                    />
                  </FormField>
                </div>
              </fieldset>

              <Checkbox
                id="rk-persist"
                label="Persist score & explanation to database"
                checked={Boolean(form.persist)}
                onChange={(e) => setForm({ ...form, persist: e.target.checked })}
              />

              <div className="flex flex-wrap gap-2 pt-1">
                <Button
                  variant="primary"
                  onClick={() => void runRiskPredict()}
                  disabled={riskLoading || expLoading}
                >
                  <Play size={14} aria-hidden="true" />
                  <span>{riskLoading ? 'Scoring...' : 'Predict Risk'}</span>
                </Button>
                <Button
                  variant="secondary"
                  onClick={() => void runRiskExplain()}
                  disabled={riskLoading || expLoading}
                >
                  <Sparkles size={14} aria-hidden="true" />
                  <span>{expLoading ? 'Computing SHAP...' : 'Explain Risk (SHAP)'}</span>
                </Button>
              </div>

              {riskError ? <ErrorState title="Risk request rejected" message={riskError} /> : null}
            </DataCard>

            <div className="min-w-0 space-y-5 lg:col-span-7">
              {explainFocused ? (
                <>
                  <ShapExplanationPanel explanation={riskExp} loading={expLoading} error={null} />
                  {anomExp ? <ShapExplanationPanel explanation={anomExp} /> : null}
                  <RiskPanel prediction={prediction} loading={riskLoading} error={riskError} tone="charcoal" />
                </>
              ) : (
                <>
                  <RiskPanel prediction={prediction} loading={riskLoading} error={riskError} tone="charcoal" />
                  <ShapExplanationPanel explanation={riskExp} loading={expLoading} error={null} />
                </>
              )}
            </div>
          </div>
        </section>
      ) : null}

      {/* SECTION 2: UNSUPERVISED TRAFFIC ANOMALY DETECTION */}
      {showAnomalies ? (
        <section aria-labelledby="anomaly-section-title" className={`${showRisk ? 'mt-8' : ''} space-y-4`}>
          <div className="flex flex-wrap items-baseline justify-between gap-2 border-b-2 border-[var(--rg-ink)] pb-2">
            <h2 id="anomaly-section-title" className="rg-font-display text-base font-extrabold text-[var(--rg-charcoal)]">
              2. Unsupervised Traffic Anomaly Detection
            </h2>
            <span className="text-xs text-[var(--rg-ink-muted)]">
              Statistical sensor-speed deviations only — separate from accident risk &amp; never confirmed incidents
            </span>
          </div>

          <div className="grid gap-5 lg:grid-cols-12">
            <DataCard tone="white" className="lg:col-span-5 space-y-3.5 text-xs">
              <div className="panel-title flex items-center gap-2">
                <AlertTriangle size={16} className="text-[var(--rg-coral)]" aria-hidden="true" />
                IsolationForest Sensor Scoring
              </div>

              <div className="grid gap-3 sm:grid-cols-2">
                <FormField label="Dataset" htmlFor="anom-dataset">
                  <Select
                    id="anom-dataset"
                    value={anomDataset}
                    onChange={(e) => {
                      const ds = e.target.value as 'metr_la' | 'pems_bay';
                      setAnomDataset(ds);
                      setAnomSensor(ds === 'metr_la' ? '765171' : '401891');
                    }}
                  >
                    <option value="metr_la">METR-LA</option>
                    <option value="pems_bay">PEMS-BAY</option>
                  </Select>
                </FormField>

                <FormField label="Sensor ID" htmlFor="anom-sensor">
                  {anomSensors.length > 0 ? (
                    <Select
                      id="anom-sensor"
                      value={anomSensor}
                      onChange={(e) => setAnomSensor(e.target.value)}
                    >
                      {anomSensors.map((s) => (
                        <option key={s.sensor_id} value={s.sensor_id}>
                          {s.sensor_id} (avg {s.mean_speed_nonzero_mph ?? 'N/A'} mph)
                        </option>
                      ))}
                    </Select>
                  ) : (
                    <Input
                      id="anom-sensor"
                      value={anomSensor}
                      onChange={(e) => setAnomSensor(e.target.value)}
                    />
                  )}
                </FormField>
              </div>

              <div className="grid gap-3 sm:grid-cols-2">
                <FormField label="Test Split Index" htmlFor="anom-idx">
                  <Input
                    id="anom-idx"
                    type="number"
                    min={0}
                    value={anomIndex}
                    onChange={(e) => setAnomIndex(Math.max(0, Number(e.target.value)))}
                  />
                </FormField>

                <FormField label="Filter Stored Status" htmlFor="anom-filter">
                  <Select
                    id="anom-filter"
                    value={anomStatusFilter}
                    onChange={(e) => {
                      setAnomStatusFilter(e.target.value);
                      void loadStoredAnomalies(e.target.value);
                    }}
                  >
                    <option value="">All statuses</option>
                    <option value="STATISTICAL_ANOMALY">STATISTICAL_ANOMALY</option>
                    <option value="SENSOR_OUTAGE_EXCLUDED">SENSOR_OUTAGE_EXCLUDED</option>
                    <option value="NORMAL">NORMAL</option>
                  </Select>
                </FormField>
              </div>

              <Checkbox
                id="anom-persist"
                label="Persist detection & explanation to database"
                checked={anomPersist}
                onChange={(e) => setAnomPersist(e.target.checked)}
              />

              <div className="flex flex-wrap gap-2">
                <Button variant="secondary" onClick={() => void runAnomalyDetect()} disabled={anomLoading}>
                  Score Split Window
                </Button>
                <Button variant="outline" onClick={() => void loadStoredAnomalies()} disabled={anomLoading}>
                  Refresh Events
                </Button>
              </div>

              {anomError ? <ErrorState title="Anomaly detection error" message={anomError} /> : null}
            </DataCard>

            <div className="space-y-5 lg:col-span-7">
              <AlertList events={events} loading={anomLoading} error={anomError} />
              {anomExp ? <ShapExplanationPanel explanation={anomExp} /> : null}
            </div>
          </div>
        </section>
      ) : null}

      {/* SECTION 3: AVAILABLE GEOGRAPHIC INFORMATION */}
      {showGeo ? (
        <section aria-labelledby="geo-section-title" className={`${showRisk || showAnomalies ? 'mt-8' : ''} space-y-4`}>
          <div className="flex flex-wrap items-baseline justify-between gap-2 border-b-2 border-[var(--rg-ink)] pb-2">
            <h2 id="geo-section-title" className="rg-font-display text-base font-extrabold text-[var(--rg-charcoal)]">
              3. Geographic Information &amp; Coordinate Coverage
            </h2>
            <span className="text-xs text-[var(--rg-ink-muted)]">
              Map shown only for datasets with verified WGS84 coordinates
            </span>
          </div>

          <AlertBanner
            tone="info"
            title="Sensor-Level & Tabular Dataset Boundary"
            message="The 532 METR-LA / PEMS-BAY traffic anomaly sensors (0/532 geocoded) and the 12-feature accident-risk scenario dataset contain zero geographic coordinates (road_id = Null). No synthetic road hotspots or sensor coordinates are plotted."
          />

          {geoLoading ? (
            <LoadingState message="Checking verified WGS84 crash aggregates and road segments..." />
          ) : geoError ? (
            <ErrorState title="Geographic records unavailable" message={geoError} />
          ) : !hasValidGeoRecords ? (
            <EmptyState
              title="No geocoded road hotspots available"
              message="Zero road segments or coordinate-bearing crash records were returned. Spatial visualization is intentionally hidden rather than inventing locations."
              notes={geoData?.coverage_notes}
            />
          ) : (
            <div className="space-y-2">
              <div className="flex items-center gap-2 text-xs text-[var(--rg-ink-muted)]">
                <MapPin size={14} className="text-[var(--rg-coral)]" aria-hidden="true" />
                <span>
                  Showing {geoData?.nearby_recorded_accidents.length ?? 0} verified MoRTH 2024 Indian city/state crash centroids and {geoData?.total_road_hotspots ?? 0} road segment(s) — independent from the non-geocoded METR-LA/tabular models above.
                </span>
              </div>
              <Wgs84Map data={geoData} loading={false} error={null} />
            </div>
          )}
        </section>
      ) : null}
    </AppShell>
  );
}
