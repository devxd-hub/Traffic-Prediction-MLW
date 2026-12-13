'use client';

import { Suspense, useEffect, useMemo, useState } from 'react';
import { useSearchParams } from 'next/navigation';
import { FileText, GitCompareArrows, Play } from 'lucide-react';
import AppShell from '../components/AppShell';
import ShapExplanationPanel from '../components/ShapExplanationPanel';
import ScenarioComparisonChart from '../components/ScenarioComparisonChart';
import ReportDocumentView from '../components/ReportDocumentView';
import {
  AlertBanner,
  Button,
  DataCard,
  DataTable,
  EmptyState,
  ErrorState,
  FormField,
  Input,
  LoadingState,
  SectionHeading,
  Select,
  StatusBadge,
  Tabs,
} from '../../components/ui';
import {
  fetchPersistedReports,
  fetchRiskSamples,
  fetchTrafficSensors,
  fetchTrafficWindow,
  postReportGenerate,
  postScenarioSimulate,
} from '../../lib/api';
import { partitionCitations } from '../../lib/aiPresentation';
import {
  extractComparisonValues,
  getDefaultScenarioForDomain,
  isScenarioSupportedForDomain,
  SCENARIO_CATALOG,
  validateScenarioParams,
  type ScenarioDomain,
} from '../../lib/scenarioHelpers';
import { formatShortUtcTime } from '../../lib/trafficSeries';
import { formatApiErrorMessage } from '../../lib/useAsyncAction';
import type {
  FeatureChangeRecord,
  ReportGenerateData,
  ReportType,
  RiskDatasetSample,
  RiskModelId,
  StoredReportSummary,
  ScenarioSimulateData,
  ScenarioType,
  TrafficSensorSummary,
} from '../../types/roadguard';

type WorkspaceTab = 'all' | 'scenarios' | 'reports';

function ScenarioTabSync({ onSync }: { onSync: (tab: WorkspaceTab) => void }) {
  const searchParams = useSearchParams();
  const tab = searchParams.get('tab');

  useEffect(() => {
    if (tab === 'scenarios' || tab === 'reports') {
      onSync(tab);
    }
  }, [tab, onSync]);

  return null;
}

export default function ScenariosAndReportsPage() {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('all');

  // Shared real baseline datasets
  const [riskSamples, setRiskSamples] = useState<RiskDatasetSample[]>([]);
  const [selectedRiskId, setSelectedRiskId] = useState<string>('');
  const [samplesLoading, setSamplesLoading] = useState(true);
  const [baselineLoadErr, setBaselineLoadErr] = useState<string | null>(null);

  const [trafficDataset, setTrafficDataset] = useState<'metr_la' | 'pems_bay'>('metr_la');
  const [trafficSensors, setTrafficSensors] = useState<TrafficSensorSummary[]>([]);
  const [trafficSensorId, setTrafficSensorId] = useState<string>('773869');

  // Scenario controls
  const [domain, setDomain] = useState<ScenarioDomain>('accident_risk');
  const [riskModelId, setRiskModelId] = useState<RiskModelId>('logistic_regression');
  const [scenarioType, setScenarioType] = useState<ScenarioType>('increased_rainfall');

  // Supported parameter overrides
  const [rainWeather, setRainWeather] = useState<'Rainy' | 'Stormy'>('Rainy');
  const [densityDelta, setDensityDelta] = useState<number>(1.0);
  const [vehiclesDelta, setVehiclesDelta] = useState<number>(2);
  const [speedDelta, setSpeedDelta] = useState<number>(-20);
  const [speedMultiplier, setSpeedMultiplier] = useState<number>(0.8);
  const [disruptionDropMph, setDisruptionDropMph] = useState<number>(20);
  const [disruptionSteps, setDisruptionSteps] = useState<number>(3);

  const [simResult, setSimResult] = useState<ScenarioSimulateData | null>(null);
  const [simLoading, setSimLoading] = useState(false);
  const [simError, setSimError] = useState<string | null>(null);
  const [simSuccessMsg, setSimSuccessMsg] = useState<string | null>(null);

  // Report controls & durable server archive
  const [reportType, setReportType] = useState<ReportType>('traffic_forecasting');
  const [knowledgeQuery, setKnowledgeQuery] = useState('NHAI road safety speed compliance audit guidelines');
  const [reportData, setReportData] = useState<ReportGenerateData | null>(null);
  const [reportHistory, setReportHistory] = useState<StoredReportSummary[]>([]);
  const [repLoading, setRepLoading] = useState(false);
  const [repError, setRepError] = useState<string | null>(null);
  const [repSuccessMsg, setRepSuccessMsg] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetchRiskSamples({ limit: 15 })
      .then((res) => {
        if (!active) return;
        const rows = res.data?.samples ?? [];
        setRiskSamples(rows);
        if (rows.length > 0) setSelectedRiskId(rows[0].record_id);
      })
      .catch((err) => {
        if (active) setBaselineLoadErr(formatApiErrorMessage(err).message);
      })
      .finally(() => {
        if (active) setSamplesLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;
    fetchTrafficSensors({ dataset_id: trafficDataset, limit: 532 })
      .then((res) => {
        if (active) setTrafficSensors(res.data?.sensors ?? []);
      })
      .catch(() => {
        if (active) setTrafficSensors([]);
      });
    return () => {
      active = false;
    };
  }, [trafficDataset]);

  useEffect(() => {
    let active = true;
    fetchPersistedReports({ limit: 20 })
      .then((res) => {
        if (active) setReportHistory(res.data?.reports ?? []);
      })
      .catch((err) => {
        if (active) setRepError(formatApiErrorMessage(err).message);
      });
    return () => {
      active = false;
    };
  }, []);

  const activeRiskBaseline =
    riskSamples.find((s) => s.record_id === selectedRiskId) ?? riskSamples[0] ?? null;

  const scenarioCatalogEntry = useMemo(
    () => SCENARIO_CATALOG.find((s) => s.type === scenarioType) ?? SCENARIO_CATALOG[0],
    [scenarioType],
  );

  const clientParamError = validateScenarioParams({
    domain,
    scenarioType,
    speedLimitDelta: speedDelta,
    trafficDensityDelta: densityDelta,
    vehiclesDelta,
    speedMultiplier,
    disruptionDropMph,
    disruptionSteps,
  });

  const canRunScenario =
    !simLoading &&
    clientParamError === null &&
    (domain === 'traffic_forecasting' ? trafficSensorId.trim().length > 0 : activeRiskBaseline !== null);

  const requiresRiskBaselineForReport =
    reportType === 'accident_risk' || reportType === 'scenario_comparison';
  const canGenerateReport =
    !repLoading &&
    !(requiresRiskBaselineForReport && !activeRiskBaseline) &&
    !(reportType === 'general_road_safety' && knowledgeQuery.trim().length < 2);

  function handleDomainChange(nextDomain: ScenarioDomain) {
    setDomain(nextDomain);
    setSimError(null);
    setSimSuccessMsg(null);
    if (!isScenarioSupportedForDomain(scenarioType, nextDomain)) {
      setScenarioType(getDefaultScenarioForDomain(nextDomain));
    }
  }

  async function handleRunScenario(e: React.FormEvent) {
    e.preventDefault();
    if (clientParamError) {
      setSimError(clientParamError);
      return;
    }

    setSimLoading(true);
    setSimError(null);
    setSimSuccessMsg(null);

    try {
      let baseInput: Record<string, unknown>;
      if (domain === 'accident_risk') {
        if (!activeRiskBaseline) {
          throw new Error('No real accident-risk baseline record available from /api/v1/risk/samples.');
        }
        baseInput = activeRiskBaseline.features as Record<string, unknown>;
      } else {
        const winRes = await fetchTrafficWindow({
          dataset_id: trafficDataset,
          sensor_id: trafficSensorId.trim() || undefined,
          test_index: 0,
        });
        const win = winRes.data;
        if (!win || !win.steps.length) {
          throw new Error('Unable to load genuine 12-step traffic window from /api/v1/traffic/window.');
        }
        baseInput = {
          dataset_id: win.dataset_id,
          sensor_id: win.sensor_id,
          forecast_horizon_minutes: 15,
          historical_observations: win.steps,
        };
      }

      const params: Record<string, unknown> = {};
      if (domain === 'accident_risk') {
        if (scenarioType === 'increased_rainfall') {
          params.weather = rainWeather;
          params.road_condition = 'Wet';
        } else if (scenarioType === 'increased_traffic_volume') {
          params.traffic_density_delta = densityDelta;
          params.number_of_vehicles_delta = vehiclesDelta;
        } else if (scenarioType === 'reduced_road_speed') {
          params.speed_limit_delta = speedDelta;
        } else if (scenarioType === 'temporary_road_disruption') {
          params.road_condition = 'Under Construction';
          params.traffic_density_delta = densityDelta;
        }
      } else {
        if (scenarioType === 'reduced_road_speed') {
          params.speed_multiplier = speedMultiplier;
        } else if (scenarioType === 'temporary_road_disruption') {
          params.disruption_drop_mph = disruptionDropMph;
          params.disruption_steps = disruptionSteps;
        }
      }

      const res = await postScenarioSimulate({
        scenario_type: scenarioType,
        domain,
        model_id: domain === 'accident_risk' ? riskModelId : 'xgboost',
        parameters: params,
        baseline_input: baseInput,
        include_explanation: true,
        include_knowledge: true,
        knowledge_top_k: 3,
      });

      if (res.data) {
        setSimResult(res.data);
        setSimSuccessMsg(
          `Completed hypothetical comparison (${scenarioCatalogEntry.label}) using ${res.data.model_name} (${res.data.model_version}).`,
        );
      }
    } catch (err) {
      setSimError(formatApiErrorMessage(err).message);
    } finally {
      setSimLoading(false);
    }
  }

  async function handleGenerateReport(e: React.FormEvent) {
    e.preventDefault();
    if (!canGenerateReport) return;
    setRepLoading(true);
    setRepError(null);
    setRepSuccessMsg(null);
    try {
      let payload;
      if (reportType === 'traffic_forecasting') {
        payload = {
          report_type: reportType,
          forecast_request: {
            dataset_id: trafficDataset,
            model: 'xgboost',
            horizon_minutes: 15 as const,
            sensor_id: trafficSensorId.trim() || '773869',
          },
          include_markdown: true,
          persist: true,
        };
      } else if (reportType === 'accident_risk' || reportType === 'scenario_comparison') {
        if (!activeRiskBaseline) {
          throw new Error('No real accident-risk sample loaded from /api/v1/risk/samples.');
        }
        payload =
          reportType === 'accident_risk'
            ? {
                report_type: reportType,
                risk_request: { model_id: riskModelId, ...activeRiskBaseline.features },
                include_markdown: true,
                persist: true,
              }
            : {
                report_type: reportType,
                scenario_request: {
                  scenario_type: isScenarioSupportedForDomain(scenarioType, 'accident_risk')
                    ? scenarioType
                    : ('increased_rainfall' as const),
                  domain: 'accident_risk' as const,
                  model_id: riskModelId,
                  baseline_input: activeRiskBaseline.features as Record<string, unknown>,
                  include_explanation: true,
                  include_knowledge: true,
                },
                include_markdown: true,
                persist: true,
              };
      } else if (reportType === 'anomaly_detection') {
        payload = {
          report_type: reportType,
          anomaly_request: {
            dataset_id: trafficDataset,
            sensor_id: trafficSensorId.trim() || '773869',
            test_index: 0,
          },
          include_markdown: true,
          persist: true,
        };
      } else {
        payload = {
          report_type: reportType,
          knowledge_query: knowledgeQuery.trim(),
          include_markdown: true,
          persist: true,
        };
      }

      const res = await postReportGenerate(payload);
      if (res.data) {
        const nextReport = res.data;
        setReportData(nextReport);
        if (nextReport.archive_id) {
          const saved: StoredReportSummary = {
            archive_id: nextReport.archive_id,
            report_type: nextReport.report.report_type,
            report: nextReport.report,
            validation: nextReport.validation,
            markdown: nextReport.markdown,
            created_at_utc: nextReport.report.generated_at_utc,
          };
          setReportHistory((prev) => [saved, ...prev.filter((item) => item.archive_id !== saved.archive_id)].slice(0, 20));
        }
        setRepSuccessMsg(
          `Generated ${nextReport.report.report_type.replaceAll('_', ' ')} report (${nextReport.validation.valid ? 'validation passed' : 'with warnings'}; ${nextReport.persisted ? 'saved to the server archive' : 'not archived'}).`,
        );
      }
    } catch (err) {
      setRepError(formatApiErrorMessage(err).message);
    } finally {
      setRepLoading(false);
    }
  }

  const showScenarios = activeTab === 'all' || activeTab === 'scenarios';
  const showReports = activeTab === 'all' || activeTab === 'reports';
  const comparison = simResult ? extractComparisonValues(simResult) : null;
  const simValidCitations = simResult ? partitionCitations(simResult.citations).validCitations : [];

  return (
    <AppShell>
      <Suspense fallback={null}>
        <ScenarioTabSync onSync={setActiveTab} />
      </Suspense>

      <SectionHeading
        eyebrow="Counterfactual Modeling & Audit Documentation"
        eyebrowColor="violet"
        title="Scenarios & Validated Reports"
        subtitle="Compare genuine baseline observations against constrained hypothetical modifications, then assemble traceable structured reports."
        actions={
          <Tabs
            ariaLabel="Workspace sections"
            value={activeTab}
            onChange={setActiveTab}
            options={[
              { id: 'all', label: 'All Workspaces' },
              { id: 'scenarios', label: 'Scenarios' },
              { id: 'reports', label: 'Reports' },
            ]}
          />
        }
      />

      {baselineLoadErr ? (
        <div className="mb-5">
          <ErrorState title="Unable to load dataset baseline rows" message={baselineLoadErr} />
        </div>
      ) : null}

      {/* SECTION 1 & 2: SCENARIO WORKSPACE */}
      {showScenarios ? (
        <section aria-labelledby="scenario-workspace-heading" className="space-y-4">
          <div className="flex flex-wrap items-baseline justify-between gap-2 border-b-2 border-[var(--rg-ink)] pb-2">
            <h2 id="scenario-workspace-heading" className="rg-font-display text-base font-extrabold text-[var(--rg-charcoal)]">
              1. Counterfactual Scenario Analysis
            </h2>
            <span className="text-xs text-[var(--rg-ink-muted)]">
              Strictly controlled feature edits — baseline records remain immutable
            </span>
          </div>

          <div className="grid gap-5 lg:grid-cols-12">
            <DataCard tone="white" className="lg:col-span-4">
              <form onSubmit={handleRunScenario} className="space-y-3.5 text-xs">
                <div className="panel-title flex items-center gap-2">
                  <GitCompareArrows size={16} className="text-[var(--rg-coral)]" aria-hidden="true" />
                  Scenario Parameters
                </div>

                <FormField label="Model Domain" htmlFor="sc-domain">
                  <Select
                    id="sc-domain"
                    value={domain}
                    onChange={(e) => handleDomainChange(e.target.value as ScenarioDomain)}
                  >
                    <option value="accident_risk">Accident Risk (12-feature real row)</option>
                    <option value="traffic_forecasting">Traffic Forecasting (12-step sensor window)</option>
                  </Select>
                </FormField>

                {domain === 'accident_risk' ? (
                  <>
                    <div className="grid gap-2.5 sm:grid-cols-2">
                      <FormField label="Baseline Record" htmlFor="sc-risk-rec">
                        <Select
                          id="sc-risk-rec"
                          value={selectedRiskId}
                          onChange={(e) => setSelectedRiskId(e.target.value)}
                          disabled={samplesLoading || riskSamples.length === 0}
                        >
                          {riskSamples.length === 0 ? (
                            <option value="">{samplesLoading ? 'Loading rows...' : 'No records'}</option>
                          ) : (
                            riskSamples.map((s) => (
                              <option key={s.record_id} value={s.record_id}>
                                {s.record_id} ({s.features.Weather})
                              </option>
                            ))
                          )}
                        </Select>
                      </FormField>

                      <FormField label="Risk Model" htmlFor="sc-risk-model">
                        <Select
                          id="sc-risk-model"
                          value={riskModelId}
                          onChange={(e) => setRiskModelId(e.target.value as RiskModelId)}
                        >
                          <option value="logistic_regression">Logistic Regression</option>
                          <option value="random_forest">Random Forest</option>
                          <option value="xgboost">XGBoost</option>
                        </Select>
                      </FormField>
                    </div>

                    {activeRiskBaseline ? (
                      <div className="rounded-xl border border-[var(--rg-border-subtle)] bg-[var(--rg-cream-elevated)] p-2.5 text-[11px] text-[var(--rg-ink-muted)]">
                        <strong className="text-[var(--rg-charcoal)]">Baseline Input:</strong>{' '}
                        {activeRiskBaseline.features.Weather}, {activeRiskBaseline.features.Road_Type},{' '}
                        {activeRiskBaseline.features.Road_Condition}, Speed {activeRiskBaseline.features.Speed_Limit}, Density{' '}
                        {activeRiskBaseline.features.Traffic_Density}, Vehicles {activeRiskBaseline.features.Number_of_Vehicles}
                      </div>
                    ) : null}
                  </>
                ) : (
                  <div className="grid grid-cols-2 gap-2.5">
                    <FormField label="Dataset" htmlFor="sc-tr-ds">
                      <Select
                        id="sc-tr-ds"
                        value={trafficDataset}
                        onChange={(e) => {
                          const ds = e.target.value as 'metr_la' | 'pems_bay';
                          setTrafficDataset(ds);
                          setTrafficSensorId(ds === 'metr_la' ? '773869' : '400001');
                        }}
                      >
                        <option value="metr_la">METR-LA</option>
                        <option value="pems_bay">PEMS-BAY</option>
                      </Select>
                    </FormField>
                    <FormField label="Sensor ID" htmlFor="sc-tr-sid">
                      {trafficSensors.length > 0 ? (
                        <Select
                          id="sc-tr-sid"
                          value={trafficSensorId}
                          onChange={(e) => setTrafficSensorId(e.target.value)}
                        >
                          {trafficSensors.map((s) => (
                            <option key={s.sensor_id} value={s.sensor_id}>
                              {s.sensor_id}
                            </option>
                          ))}
                        </Select>
                      ) : (
                        <Input
                          id="sc-tr-sid"
                          value={trafficSensorId}
                          onChange={(e) => setTrafficSensorId(e.target.value)}
                        />
                      )}
                    </FormField>
                  </div>
                )}

                <FormField label="Supported Scenario" htmlFor="sc-type">
                  <Select
                    id="sc-type"
                    value={scenarioType}
                    onChange={(e) => setScenarioType(e.target.value as ScenarioType)}
                  >
                    {SCENARIO_CATALOG.map((item) => {
                      const supported = item.supportedDomains.includes(domain);
                      return (
                        <option key={item.type} value={item.type} disabled={!supported}>
                          {item.label} {!supported ? `(Requires ${item.supportedDomains.join(', ')})` : ''}
                        </option>
                      );
                    })}
                  </Select>
                </FormField>

                {/* Scenario-Specific Supported Parameters */}
                {domain === 'accident_risk' && scenarioType === 'increased_rainfall' ? (
                  <FormField label="Target Weather (sets Wet surface)" htmlFor="sc-rain-weather">
                    <Select
                      id="sc-rain-weather"
                      value={rainWeather}
                      onChange={(e) => setRainWeather(e.target.value as 'Rainy' | 'Stormy')}
                    >
                      <option value="Rainy">Rainy + Wet Road</option>
                      <option value="Stormy">Stormy + Wet Road</option>
                    </Select>
                  </FormField>
                ) : null}

                {domain === 'accident_risk' && scenarioType === 'increased_traffic_volume' ? (
                  <div className="grid grid-cols-2 gap-2.5">
                    <FormField label="Density Delta (+[0..3])" htmlFor="sc-dens-delta">
                      <Input
                        id="sc-dens-delta"
                        type="number"
                        step="0.5"
                        min={0}
                        max={3}
                        value={densityDelta}
                        onChange={(e) => setDensityDelta(Number(e.target.value))}
                      />
                    </FormField>
                    <FormField label="Vehicles Delta (+)" htmlFor="sc-veh-delta">
                      <Input
                        id="sc-veh-delta"
                        type="number"
                        min={0}
                        max={40}
                        value={vehiclesDelta}
                        onChange={(e) => setVehiclesDelta(Number(e.target.value))}
                      />
                    </FormField>
                  </div>
                ) : null}

                {domain === 'accident_risk' && scenarioType === 'reduced_road_speed' ? (
                  <FormField label="Speed Limit Delta (negative)" htmlFor="sc-delta">
                    <Input
                      id="sc-delta"
                      type="number"
                      max={-1}
                      value={speedDelta}
                      onChange={(e) => setSpeedDelta(Number(e.target.value))}
                    />
                  </FormField>
                ) : null}

                {domain === 'accident_risk' && scenarioType === 'temporary_road_disruption' ? (
                  <FormField label="Congestion Density Delta (≥ 0)" htmlFor="sc-disrupt-dens">
                    <Input
                      id="sc-disrupt-dens"
                      type="number"
                      step="0.5"
                      min={0}
                      max={3}
                      value={densityDelta}
                      onChange={(e) => setDensityDelta(Number(e.target.value))}
                    />
                  </FormField>
                ) : null}

                {domain === 'traffic_forecasting' && scenarioType === 'reduced_road_speed' ? (
                  <FormField label="Speed Multiplier (0.10 to 0.99)" htmlFor="sc-mult">
                    <Input
                      id="sc-mult"
                      type="number"
                      step="0.05"
                      min={0.1}
                      max={0.99}
                      value={speedMultiplier}
                      onChange={(e) => setSpeedMultiplier(Number(e.target.value))}
                    />
                  </FormField>
                ) : null}

                {domain === 'traffic_forecasting' && scenarioType === 'temporary_road_disruption' ? (
                  <div className="grid grid-cols-2 gap-2.5">
                    <FormField label="Speed Drop (mph)" htmlFor="sc-drop">
                      <Input
                        id="sc-drop"
                        type="number"
                        min={1}
                        max={80}
                        value={disruptionDropMph}
                        onChange={(e) => setDisruptionDropMph(Number(e.target.value))}
                      />
                    </FormField>
                    <FormField label="Trailing Steps (1–12)" htmlFor="sc-steps">
                      <Input
                        id="sc-steps"
                        type="number"
                        min={1}
                        max={12}
                        value={disruptionSteps}
                        onChange={(e) => setDisruptionSteps(Number(e.target.value))}
                      />
                    </FormField>
                  </div>
                ) : null}

                {clientParamError ? (
                  <AlertBanner tone="warning" title="Invalid scenario input" message={clientParamError} />
                ) : null}

                <Button type="submit" variant="primary" disabled={!canRunScenario} className="w-full">
                  <Play size={14} aria-hidden="true" />
                  <span>{simLoading ? 'Running Simulation...' : 'Run Hypothetical Scenario'}</span>
                </Button>

                {simError ? <ErrorState title="Scenario simulation failed" message={simError} /> : null}
                {simSuccessMsg && !simError ? (
                  <AlertBanner tone="success" title="Comparison Ready" message={simSuccessMsg} />
                ) : null}
              </form>
            </DataCard>

            <DataCard tone="white" className="lg:col-span-8 space-y-4 text-xs">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="panel-title">Baseline vs. Hypothetical Scenario Comparison</div>
                <StatusBadge tone="hypothetical">HYPOTHETICAL COUNTERFACTUAL</StatusBadge>
              </div>

              {simLoading ? (
                <LoadingState message="Executing baseline and modified Group A inference..." />
              ) : !simResult || !comparison ? (
                <EmptyState
                  title="No scenario simulation executed yet"
                  message="Select a real dataset baseline row or traffic sensor above, adjust supported scenario parameters, and run comparison inference."
                />
              ) : (
                <div className="space-y-4">
                  {/* Side-by-Side Comparison Cards */}
                  <div className="grid gap-3 sm:grid-cols-3">
                    <div className="rounded-xl border border-[var(--rg-border-default)] bg-[var(--rg-cream-elevated)] p-3.5">
                      <div className="text-[11px] font-semibold text-[var(--rg-ink-muted)]">
                        Baseline ({simResult.metric_name})
                      </div>
                      <div className="rg-tabular mt-1 text-xl font-bold text-[var(--rg-charcoal)]">
                        {comparison.baselineValue !== null ? comparison.baselineValue : 'Unavailable'}
                      </div>
                      <div className="text-[11px] text-[var(--rg-ink-muted)]">
                        Observed baseline input · {comparison.unitLabel}
                      </div>
                    </div>

                    <div className="rounded-xl border border-[var(--rg-charcoal)] bg-[var(--rg-charcoal)] p-3.5 text-white">
                      <div className="text-[11px] font-semibold text-[#DDD5C7]">Hypothetical Result</div>
                      <div className="rg-tabular mt-1 text-xl font-bold text-white">
                        {comparison.scenarioValue !== null ? comparison.scenarioValue : 'Unavailable'}
                      </div>
                      <div className="text-[11px] text-[#C7BEB0]">
                        {simResult.model_name} ({simResult.model_version})
                      </div>
                    </div>

                    <div className="rounded-xl border border-[var(--rg-coral-border)] bg-[var(--rg-coral-tint)] p-3.5">
                      <div className="text-[11px] font-semibold text-[var(--rg-status-error-fg)]">
                        Difference (Hypothetical − Baseline)
                      </div>
                      <div className="rg-tabular mt-1 text-xl font-bold text-[var(--rg-status-error-fg)]">
                        {simResult.absolute_difference >= 0 ? '+' : ''}
                        {simResult.absolute_difference}
                      </div>
                      <div className="text-[11px] text-[var(--rg-status-error-fg)]">
                        {simResult.percentage_difference !== null
                          ? `${simResult.percentage_difference >= 0 ? '+' : ''}${simResult.percentage_difference}%`
                          : 'Relative delta unavailable'}
                      </div>
                    </div>
                  </div>

                  {/* Visual Bar Comparison Chart */}
                  <ScenarioComparisonChart
                    baselineValue={comparison.baselineValue}
                    scenarioValue={comparison.scenarioValue}
                    unitLabel={comparison.unitLabel}
                  />

                  {/* Modified Features Diff Table */}
                  <div className="space-y-1.5">
                    <div className="font-bold text-[var(--rg-charcoal)]">Modified Input Features</div>
                    <DataTable<FeatureChangeRecord>
                      rowKey={(row, i) => `${row.feature_name}-${i}`}
                      emptyMessage="No input features differed from baseline."
                      columns={[
                        {
                          key: 'feature',
                          header: 'Feature',
                          render: (r) => <span className="font-mono font-semibold">{r.feature_name}</span>,
                        },
                        {
                          key: 'original',
                          header: 'Original Value',
                          render: (r) => <code className="font-mono">{JSON.stringify(r.original_value)}</code>,
                        },
                        {
                          key: 'modified',
                          header: 'Hypothetical Value',
                          render: (r) => (
                            <code className="font-mono font-semibold text-[var(--rg-coral)]">
                              {JSON.stringify(r.modified_value)}
                            </code>
                          ),
                        },
                        {
                          key: 'rationale',
                          header: 'Assumption Note',
                          render: (r) => (
                            <span className="text-[var(--rg-ink-muted)]">{r.rationale ?? 'Controlled edit'}</span>
                          ),
                        },
                      ]}
                      rows={simResult.feature_changes}
                    />
                  </div>

                  {/* Scenario Assumptions & Metadata */}
                  <div className="rounded-xl border border-[var(--rg-border-default)] bg-[var(--rg-cream-elevated)] p-3 text-[11px] text-[var(--rg-ink-muted)] space-y-1">
                    <div>
                      <strong className="text-[var(--rg-charcoal)]">Scenario Assumptions:</strong>{' '}
                      {scenarioCatalogEntry.assumptionSummary}
                    </div>
                    <div>
                      <strong className="text-[var(--rg-charcoal)]">Model Version:</strong>{' '}
                      <span className="font-mono">
                        {simResult.model_name} ({simResult.model_version})
                      </span>{' '}
                      · Hypothetical flag: <code>{String(simResult.is_hypothetical)}</code>
                    </div>
                  </div>

                  {simResult.scenario_explanation ? (
                    <ShapExplanationPanel explanation={simResult.scenario_explanation} />
                  ) : null}

                  {simValidCitations.length > 0 ? (
                    <div className="rounded-xl border border-[var(--rg-border-default)] bg-white p-3.5">
                      <div className="font-bold text-[var(--rg-charcoal)]">
                        Supporting Knowledge Citations ({simValidCitations.length})
                      </div>
                      <ul className="mt-1.5 space-y-1 text-xs text-[var(--rg-ink-muted)]">
                        {simValidCitations.map((c) => (
                          <li key={`${c.citation_number}-${c.formatted_reference}`}>
                            <span className="font-mono font-bold text-[var(--rg-coral)]">[{c.citation_number}]</span>{' '}
                            <strong className="text-[var(--rg-charcoal)]">{c.title}</strong> · {c.source}
                            {c.page ? ` · p.${c.page}` : ''}
                          </li>
                        ))}
                      </ul>
                    </div>
                  ) : null}

                  <AlertBanner
                    tone="warning"
                    title="Simulation Uncertainty & Limitations"
                    message={simResult.uncertainty_and_limitations.join(' ')}
                  />
                </div>
              )}
            </DataCard>
          </div>
        </section>
      ) : null}

      {/* SECTION 3: REPORTS WORKSPACE */}
      {showReports ? (
        <section
          aria-labelledby="reports-workspace-heading"
          className={`${showScenarios ? 'mt-8' : ''} space-y-4`}
        >
          <div className="flex flex-wrap items-baseline justify-between gap-2 border-b-2 border-[var(--rg-ink)] pb-2">
            <h2 id="reports-workspace-heading" className="rg-font-display text-base font-extrabold text-[var(--rg-charcoal)]">
              2. Validated Analytical Reports
            </h2>
            <span className="text-xs text-[var(--rg-ink-muted)]">
              Traceable JSON &amp; Markdown documents validated against model versions &amp; citations
            </span>
          </div>

          <div className="grid gap-5 lg:grid-cols-12">
            <div className="space-y-4 lg:col-span-4">
              <DataCard tone="white">
                <form onSubmit={handleGenerateReport} className="space-y-3.5 text-xs">
                  <div className="panel-title flex items-center gap-2">
                    <FileText size={16} className="text-[var(--rg-coral)]" aria-hidden="true" />
                    Generate Report
                  </div>

                  <FormField label="Report Domain" htmlFor="rep-type">
                    <Select
                      id="rep-type"
                      value={reportType}
                      onChange={(e) => {
                        setReportType(e.target.value as ReportType);
                        setRepError(null);
                        setRepSuccessMsg(null);
                      }}
                    >
                      <option value="traffic_forecasting">Traffic Forecasting Report</option>
                      <option value="accident_risk">Accident Risk Report</option>
                      <option value="anomaly_detection">Anomaly Detection Report</option>
                      <option value="scenario_comparison">Scenario Comparison Report</option>
                      <option value="general_road_safety">General Road-Safety Knowledge Report</option>
                    </Select>
                  </FormField>

                  {reportType === 'general_road_safety' ? (
                    <FormField label="Knowledge Query" htmlFor="rep-kb-query">
                      <Input
                        id="rep-kb-query"
                        value={knowledgeQuery}
                        onChange={(e) => setKnowledgeQuery(e.target.value)}
                        placeholder="Enter topic (min 2 chars)"
                      />
                    </FormField>
                  ) : null}

                  {requiresRiskBaselineForReport && !activeRiskBaseline && !samplesLoading ? (
                    <AlertBanner
                      tone="warning"
                      message="Report requires a loaded dataset sample from /api/v1/risk/samples."
                    />
                  ) : null}

                  <Button type="submit" variant="secondary" disabled={!canGenerateReport} className="w-full">
                    {repLoading ? 'Generating & Validating...' : 'Generate & Validate Report'}
                  </Button>

                  {repError ? <ErrorState title="Report generation error" message={repError} /> : null}
                  {repSuccessMsg && !repError ? (
                    <AlertBanner tone="success" title="Report Generated" message={repSuccessMsg} />
                  ) : null}
                </form>
              </DataCard>

              <DataCard tone="cream" className="text-xs space-y-2">
                <div className="font-bold text-[var(--rg-charcoal)]">
                  Persisted Report Archive ({reportHistory.length})
                </div>
                <p className="text-[11px] text-[var(--rg-ink-muted)]">
                  Generated reports are retained in the backend archive and reload when this workspace opens.
                </p>
                {reportHistory.length > 0 ? (
                  <ul className="space-y-1.5 pt-1">
                    {reportHistory.map((item) => {
                      const active = reportData?.archive_id === item.archive_id;
                      return (
                        <li key={item.archive_id}>
                          <button
                            type="button"
                            onClick={() => setReportData({ report: item.report, markdown: item.markdown, validation: item.validation, archive_id: item.archive_id, persisted: true })}
                            className={`w-full rounded-lg border px-3 py-2 text-left transition-colors ${
                              active
                                ? 'border-[var(--rg-charcoal)] bg-white font-semibold'
                                : 'border-[var(--rg-border-default)] bg-[var(--rg-cream-elevated)] hover:bg-white'
                            }`}
                          >
                            <div className="truncate text-[var(--rg-charcoal)]">{item.report.title}</div>
                            <div className="text-[10px] text-[var(--rg-ink-muted)]">
                              {formatShortUtcTime(item.report.generated_at_utc)}
                            </div>
                          </button>
                        </li>
                      );
                    })}
                  </ul>
                ) : null}
              </DataCard>
            </div>

            <div className="min-w-0 lg:col-span-8">
              {repLoading ? (
                <LoadingState message="Assembling report & validating citations and model metadata..." />
              ) : !reportData ? (
                <EmptyState
                  title="No report generated yet"
                  message="Choose a supported report domain on the left to execute backend inference or RAG retrieval and inspect the validated document."
                />
              ) : (
                <ReportDocumentView data={reportData} />
              )}
            </div>
          </div>
        </section>
      ) : null}
    </AppShell>
  );
}
