'use client';

import { useEffect, useMemo, useState } from 'react';
import Link from 'next/link';
import { Activity, AlertTriangle, ArrowRight, Database, MapPin, TrendingUp } from 'lucide-react';
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { EyebrowLabel, IconChip, StatusBadge } from '../../../components/ui';
import { fetchAnomalyEvents, fetchRiskSamples, fetchTrafficHistory } from '../../../lib/api';
import { formatApiErrorMessage } from '../../../lib/useAsyncAction';
import { formatShortUtcTime } from '../../../lib/trafficSeries';
import type { AnomalyEvent, RiskDatasetSample, TrafficHistoryRecord } from '../../../types/roadguard';

type PreviewState = 'loading' | 'ready' | 'empty' | 'unavailable';

function PreviewMetric({ label, value, detail, icon }: { label: string; value: string; detail: string; icon: React.ReactNode }) {
  return <div className="rounded-[16px] border-2 border-[#17140D] bg-white p-4 shadow-[3px_3px_0_0_#17140D]"><div className="flex items-center justify-between gap-2"><span className="text-xs font-bold text-[#524B40]">{label}</span>{icon}</div><div className="rg-font-display rg-tabular mt-2.5 text-xl font-extrabold text-[#17140D]">{value}</div><p className="mt-2 text-xs leading-relaxed text-[#524B40]">{detail}</p></div>;
}

export default function DashboardPreview() {
  const [state, setState] = useState<PreviewState>('loading');
  const [error, setError] = useState<string | null>(null);
  const [history, setHistory] = useState<TrafficHistoryRecord[]>([]);
  const [anomalies, setAnomalies] = useState<AnomalyEvent[]>([]);
  const [riskSamples, setRiskSamples] = useState<RiskDatasetSample[]>([]);

  useEffect(() => {
    let active = true;
    Promise.all([fetchTrafficHistory({ dataset_id: 'metr_la', sensor_id: '773869', limit: 24 }), fetchAnomalyEvents({ limit: 6 }), fetchRiskSamples({ limit: 6 })])
      .then(([historyRes, anomalyRes, riskRes]) => {
        if (!active) return;
        const nextHistory = historyRes.data?.records ?? [];
        const nextAnomalies = anomalyRes.data?.events ?? [];
        const nextRiskSamples = riskRes.data?.samples ?? [];
        setHistory(nextHistory); setAnomalies(nextAnomalies); setRiskSamples(nextRiskSamples);
        setState(nextHistory.length || nextAnomalies.length || nextRiskSamples.length ? 'ready' : 'empty');
      })
      .catch((err) => { if (active) { setError(formatApiErrorMessage(err).message); setState('unavailable'); } });
    return () => { active = false; };
  }, []);

  const chartData = useMemo(() => history.slice().reverse().map((record) => ({ timestamp: formatShortUtcTime(record.observed_at_utc), speed: record.traffic_speed_mph })), [history]);

  return (
    <section aria-label="Live ROADGUARD workspace preview" className="mx-auto w-full max-w-[1360px] px-5 py-16 sm:px-8">
      <div className="mb-8 flex flex-wrap items-end justify-between gap-4"><div className="space-y-2.5"><EyebrowLabel color="teal">LIVE DATA PREVIEW</EyebrowLabel><h2 className="rg-font-display text-3xl font-extrabold tracking-tight text-[#17140D]">Inside the ROADGUARD workspace</h2><p className="max-w-[62ch] text-sm leading-relaxed text-[#524B40]">This preview requests the same backend records used by the operational dashboard. It never substitutes illustrative values when data or services are unavailable.</p></div><Link href="/" className="rg-btn rg-btn-secondary rg-btn-sm"><span>Open Live Dashboard</span><ArrowRight size={15} aria-hidden="true" /></Link></div>
      <div className="overflow-hidden rounded-[22px] border-[3px] border-[#17140D] bg-white shadow-[7px_7px_0_0_#17140D]"><div className="flex flex-wrap items-center justify-between gap-3 border-b-[2.5px] border-[#17140D] bg-[#FBF7EE] px-4 py-3 sm:px-6"><div className="flex items-center gap-3"><span className="rg-font-display text-xs font-extrabold tracking-[0.06em] text-[#78008F]">ROADGUARD</span><span className="text-xs font-semibold text-[#524B40]">· Backend-sourced preview</span></div><StatusBadge tone={state === 'ready' ? 'teal' : state === 'loading' ? 'mustard' : 'coral'} dot>{state === 'ready' ? 'Live repository data' : state === 'loading' ? 'Loading backend data' : state === 'empty' ? 'No ingested preview records' : 'Backend unavailable'}</StatusBadge></div>
        <div className="space-y-5 bg-[#F5EFE2]/60 p-4 sm:p-6"><div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3"><PreviewMetric label="Traffic telemetry" value={state === 'loading' ? '…' : String(history.length)} detail="Stored observations for verified METR-LA sensor 773869." icon={<IconChip color="purple" size="sm"><TrendingUp size={15} /></IconChip>} /><PreviewMetric label="Anomaly records" value={state === 'loading' ? '…' : String(anomalies.length)} detail="Stored unsupervised detections, never confirmed incidents." icon={<IconChip color="mustard" size="sm"><AlertTriangle size={15} /></IconChip>} /><PreviewMetric label="Risk baselines" value={state === 'loading' ? '…' : String(riskSamples.length)} detail="Dataset-backed samples available for relative risk scenarios." icon={<IconChip color="coral" size="sm"><Activity size={15} /></IconChip>} /></div>
          {state === 'ready' && chartData.length > 0 ? <div className="rounded-[18px] border-2 border-[#17140D] bg-white p-4 shadow-[3px_3px_0_0_#17140D] sm:p-5"><div className="mb-3"><h3 className="rg-font-display text-base font-bold text-[#17140D]">Stored traffic telemetry</h3><p className="text-xs text-[#524B40]">Observed speed values returned by the backend (mph).</p></div><div className="h-[240px] w-full"><ResponsiveContainer width="100%" height="100%"><LineChart data={chartData} margin={{ top: 10, right: 18, left: 0, bottom: 8 }}><CartesianGrid strokeDasharray="4 4" stroke="rgba(23,20,13,0.14)" /><XAxis dataKey="timestamp" tick={{ fill: '#524B40', fontSize: 12 }} /><YAxis tick={{ fill: '#524B40', fontSize: 12 }} /><Tooltip /><Line type="monotone" dataKey="speed" name="Observed speed (mph)" stroke="#78008F" strokeWidth={3} dot={{ r: 3 }} isAnimationActive={false} /></LineChart></ResponsiveContainer></div></div> : <div className="rounded-[18px] border-2 border-dashed border-[#17140D] bg-white p-8 text-center"><Database className="mx-auto mb-3 text-[#78008F]" size={28} /><h3 className="rg-font-display text-base font-bold text-[#17140D]">No data is being invented for this preview</h3><p className="mx-auto mt-2 max-w-xl text-sm text-[#524B40]">{error ?? 'Run the verified-data ingestion workflow and start the backend to populate this live preview.'}</p></div>}
          {state === 'ready' && anomalies.length > 0 ? <div className="rounded-[16px] border-2 border-[#17140D] bg-white p-4 shadow-[3px_3px_0_0_#17140D]"><div className="mb-2 flex items-center gap-2"><MapPin size={16} className="text-[#3AA0FF]" /><h3 className="rg-font-display text-sm font-bold text-[#17140D]">Latest persisted anomaly records</h3></div><div className="space-y-2 text-xs">{anomalies.slice(0, 3).map((event) => <div key={event.event_id} className="flex flex-wrap justify-between gap-2 border-b border-[#17140D]/10 pb-2"><span>{event.dataset_id} · sensor {event.sensor_id}</span><StatusBadge tone="mustard">{event.detection_status.replaceAll('_', ' ')}</StatusBadge></div>)}</div></div> : null}
        </div></div>
    </section>
  );
}
