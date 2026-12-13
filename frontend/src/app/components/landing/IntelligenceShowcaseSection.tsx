'use client';

import Link from 'next/link';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BookOpen,
  CloudRain,
  FileText,
  Scale,
  Search,
  ShieldAlert,
} from 'lucide-react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceArea,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { EyebrowLabel, IconChip, StatusBadge } from '../../../components/ui';

const TRAFFIC_PATTERN = [
  { t: '06:00', observed: 63 },
  { t: '07:00', observed: 56 },
  { t: '08:00', observed: 41 },
  { t: '09:00', observed: 45 },
  { t: '12:00', observed: 59 },
  { t: '16:00', observed: 55 },
  { t: '17:00', observed: 39, forecast: 39 },
  { t: '18:00', forecast: 43 },
  { t: '19:00', forecast: 53 },
];

export default function IntelligenceShowcaseSection() {
  return (
    <section
      aria-label="Transportation intelligence and road safety analysis showcase"
      className="mx-auto w-full max-w-[1360px] px-5 py-16 sm:px-8"
    >
      <div className="mb-10 max-w-2xl space-y-3">
        <EyebrowLabel color="teal">INTELLIGENCE IN DEPTH</EyebrowLabel>
        <h2 className="rg-font-display text-3xl font-extrabold leading-[1.12] tracking-tight text-[#17140D] sm:text-4xl">
          The information layers ROADGUARD examines
        </h2>
        <p className="text-[0.98rem] leading-relaxed text-[#524B40]">
          Visual examples of traffic dynamics, road safety context, and grounded research. All
          preview visuals below are{' '}
          <strong className="font-semibold text-[#17140D]">illustrative layouts</strong> — open
          each workspace for real backend queries.
        </p>
      </div>

      <div className="space-y-8">
        {/* PANEL 01 — TRAFFIC INTELLIGENCE */}
        <article className="grid items-center gap-7 rounded-[22px] border-[3px] border-[#17140D] bg-white p-6 shadow-[6px_6px_0_0_#17140D] lg:grid-cols-[0.92fr_1.08fr] lg:p-8">
          <div className="min-w-0 space-y-4">
            <div className="flex items-center gap-3">
              <IconChip color="purple">
                <Activity size={20} />
              </IconChip>
              <StatusBadge tone="purple">PANEL 01 · TRAFFIC</StatusBadge>
            </div>
            <h3 className="rg-font-display text-2xl font-extrabold text-[#17140D]">
              Traffic Intelligence
            </h3>
            <p className="text-sm leading-relaxed text-[#524B40]">
              Examines temporal speed patterns across highway sensors, highlights morning and
              evening peak-hour windows, and compares historical observations against multi-horizon
              predictions.
            </p>
            <div className="flex flex-wrap gap-2">
              <StatusBadge tone="mustard" dot>Peak-Hour Bands</StatusBadge>
              <StatusBadge tone="teal" dot>Observed vs. Forecast</StatusBadge>
              <StatusBadge tone="violet" dot>Sensor Markers</StatusBadge>
            </div>
            <div className="pt-1">
              <Link href="/traffic" className="rg-btn rg-btn-primary rg-btn-sm">
                <span>Open Traffic Workspace</span>
                <ArrowRight size={15} aria-hidden="true" />
              </Link>
            </div>
          </div>

          <div className="min-w-0 space-y-4">
            {/* Time-series chart with peak-hour bands */}
            <div className="rounded-[16px] border-2 border-[#78008F] bg-[#FBF7EE] p-4 shadow-[3px_3px_0_0_#78008F]">
              <div className="mb-2 flex items-center justify-between gap-2">
                <span className="rg-font-display text-xs font-bold text-[#17140D]">
                  Daily Corridor Pattern (Illustrative)
                </span>
                <span className="text-[0.68rem] font-semibold text-[#524B40]">mph</span>
              </div>
              <div
                role="img"
                aria-label="Illustrative daily corridor traffic chart highlighting peak-hour speed drops and forecast trajectory"
                className="h-[190px] w-full min-w-0"
              >
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={TRAFFIC_PATTERN} margin={{ top: 8, right: 12, left: -10, bottom: 0 }}>
                    <CartesianGrid strokeDasharray="4 4" stroke="rgba(23,20,13,0.12)" />
                    <ReferenceArea x1="07:00" x2="09:00" fill="#FFC531" fillOpacity={0.28} />
                    <ReferenceArea x1="16:00" x2="18:00" fill="#FFC531" fillOpacity={0.28} />
                    <XAxis dataKey="t" tick={{ fill: '#524B40', fontSize: 11 }} axisLine={{ stroke: '#17140D' }} />
                    <YAxis domain={[30, 70]} tick={{ fill: '#524B40', fontSize: 11 }} axisLine={{ stroke: '#17140D' }} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#17140D',
                        border: '2px solid #17140D',
                        borderRadius: 10,
                        color: '#FFFFFF',
                        fontSize: 11,
                      }}
                    />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <Line
                      type="monotone"
                      dataKey="observed"
                      name="Observed (Demo)"
                      stroke="#17140D"
                      strokeWidth={2.5}
                      dot={{ r: 3.5, fill: '#12B3A4', stroke: '#17140D', strokeWidth: 1.5 }}
                      isAnimationActive={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="forecast"
                      name="Forecast (Demo)"
                      stroke="#78008F"
                      strokeWidth={2.5}
                      strokeDasharray="5 4"
                      dot={{ r: 4, fill: '#FFC531', stroke: '#17140D', strokeWidth: 1.5 }}
                      isAnimationActive={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Stylized Multi-Lane Road with Sensor Markers */}
            <svg
              viewBox="0 0 560 76"
              fill="none"
              role="img"
              aria-label="Stylized multi-lane road with illustrative sensor markers"
              className="block h-[70px] w-full rounded-[14px] border-2 border-[#17140D] bg-[#2E2920] shadow-[3px_3px_0_0_#17140D]"
            >
              <line x1="0" y1="38" x2="560" y2="38" stroke="#FFC531" strokeWidth="3" />
              <line x1="0" y1="19" x2="560" y2="19" stroke="#F5EFE2" strokeWidth="1.8" strokeDasharray="10 10" />
              <line x1="0" y1="57" x2="560" y2="57" stroke="#F5EFE2" strokeWidth="1.8" strokeDasharray="10 10" />
              {[84, 212, 344, 476].map((cx, i) => (
                <g key={cx}>
                  <circle cx={cx} cy={38} r="13" fill={i === 2 ? '#FF5B57' : '#12B3A4'} fillOpacity="0.28" stroke={i === 2 ? '#FF5B57' : '#12B3A4'} strokeWidth="1.8" strokeDasharray="3 3" />
                  <circle cx={cx} cy={38} r="6.5" fill={i === 2 ? '#FF5B57' : '#12B3A4'} stroke="#FFFFFF" strokeWidth="2" />
                  <text x={cx - 10} y="14" fill="#F5EFE2" fontSize="8.5" fontWeight="700">{`S-0${i + 1}`}</text>
                </g>
              ))}
            </svg>
          </div>
        </article>

        {/* PANEL 02 — ROAD SAFETY INTELLIGENCE */}
        <article className="grid items-center gap-7 rounded-[22px] border-[3px] border-[#17140D] bg-[#FBF7EE] p-6 shadow-[6px_6px_0_0_#17140D] lg:grid-cols-[1.08fr_0.92fr] lg:p-8">
          <div className="order-2 min-w-0 space-y-4 lg:order-1">
            {/* Illustrative Accident Concentration Map */}
            <div className="rounded-[16px] border-2 border-[#78008F] bg-white p-3.5 shadow-[3px_3px_0_0_#78008F]">
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                <span className="rg-font-display text-xs font-bold text-[#17140D]">
                  Spatial Concentration Layout (Illustrative)
                </span>
                <StatusBadge tone="sky" dot>
                  <CloudRain size={11} className="inline" /> Wet Road Context
                </StatusBadge>
              </div>
              <svg
                viewBox="0 0 520 170"
                fill="none"
                role="img"
                aria-label="Illustrative road safety concentration layout — not actual crash counts"
                className="block h-[160px] w-full rounded-[12px] border-2 border-[#17140D] bg-[#FBF7EE]"
              >
                {[80, 160, 240, 320, 400, 480].map((x) => (
                  <line key={x} x1={x} y1="0" x2={x} y2="170" stroke="#17140D" strokeOpacity="0.07" />
                ))}
                {[42, 84, 126].map((y) => (
                  <line key={y} x1="0" y1={y} x2="520" y2={y} stroke="#17140D" strokeOpacity="0.07" />
                ))}
                {/* Arterial lines */}
                <path d="M24 134 C120 40, 260 150, 496 36" stroke="#17140D" strokeWidth="3.5" strokeLinecap="round" />
                <path d="M64 26 L264 106 L468 136" stroke="#6B5BE6" strokeWidth="2.5" strokeDasharray="6 5" />
                {/* Heat clusters */}
                <circle cx="152" cy="84" r="38" fill="#FFC531" fillOpacity="0.28" />
                <circle cx="152" cy="84" r="22" fill="#FF5B57" fillOpacity="0.45" />
                <circle cx="152" cy="84" r="9" fill="#FF5B57" stroke="#17140D" strokeWidth="2" />
                <circle cx="344" cy="96" r="28" fill="#6B5BE6" fillOpacity="0.22" />
                <circle cx="344" cy="96" r="14" fill="#78008F" fillOpacity="0.52" />
                <circle cx="344" cy="96" r="7" fill="#78008F" stroke="#17140D" strokeWidth="2" />
                <circle cx="430" cy="64" r="16" fill="#12B3A4" fillOpacity="0.38" />
                <circle cx="430" cy="64" r="6" fill="#12B3A4" stroke="#17140D" strokeWidth="1.8" />
              </svg>
            </div>

            {/* Road-level summary strip + Safety Alert */}
            <div className="grid gap-3 sm:grid-cols-2">
              <div className="rounded-[14px] border-2 border-[#17140D] bg-white p-3.5 shadow-[2px_2px_0_0_#17140D]">
                <div className="mb-2 text-[0.72rem] font-bold text-[#524B40]">
                  Defined Risk Indicator
                </div>
                <div className="flex h-3 w-full overflow-hidden rounded-full border-[1.5px] border-[#17140D]">
                  <span className="w-[45%] bg-[#12B3A4]" />
                  <span className="w-[30%] bg-[#FFC531]" />
                  <span className="w-[25%] bg-[#FF5B57]" />
                </div>
                <div className="mt-1.5 text-[0.68rem] font-semibold text-[#524B40]">
                  Relative propensity (uncalibrated)
                </div>
              </div>
              <div className="flex items-center gap-2.5 rounded-[14px] border-2 border-[#17140D] bg-[#FFE4E3] p-3.5 shadow-[2px_2px_0_0_#17140D]">
                <IconChip color="coral" size="sm">
                  <AlertTriangle size={15} />
                </IconChip>
                <div className="leading-tight">
                  <div className="rg-font-display text-xs font-bold text-[#17140D]">
                    Safety Alert View
                  </div>
                  <div className="text-[0.68rem] font-medium text-[#6E100E]">
                    Flags elevated-risk conditions
                  </div>
                </div>
              </div>
            </div>
          </div>

          <div className="order-1 min-w-0 space-y-4 lg:order-2">
            <div className="flex items-center gap-3">
              <IconChip color="coral">
                <ShieldAlert size={20} />
              </IconChip>
              <StatusBadge tone="coral">PANEL 02 · ROAD SAFETY</StatusBadge>
            </div>
            <h3 className="rg-font-display text-2xl font-extrabold text-[#17140D]">
              Road Safety Intelligence
            </h3>
            <p className="text-sm leading-relaxed text-[#524B40]">
              Brings together historical accident distribution, road-level characteristics,
              weather context, and relative risk indicators so reviewers can inspect where caution
              is warranted without fabricating crash probabilities.
            </p>
            <div className="flex flex-wrap gap-2">
              <StatusBadge tone="coral" dot>Risk Signals</StatusBadge>
              <StatusBadge tone="sky" dot>Weather Context</StatusBadge>
              <StatusBadge tone="mustard" dot>Corridor Review</StatusBadge>
            </div>
            <div className="pt-1">
              <Link href="/risk" className="rg-btn rg-btn-coral rg-btn-sm">
                <span>Open Risk &amp; Anomalies</span>
                <ArrowRight size={15} aria-hidden="true" />
              </Link>
            </div>
          </div>
        </article>

        {/* PANEL 03 — KNOWLEDGE INTELLIGENCE */}
        <article className="grid items-center gap-7 rounded-[22px] border-[3px] border-[#17140D] bg-white p-6 shadow-[6px_6px_0_0_#17140D] lg:grid-cols-[0.92fr_1.08fr] lg:p-8">
          <div className="min-w-0 space-y-4">
            <div className="flex items-center gap-3">
              <IconChip color="violet">
                <BookOpen size={20} />
              </IconChip>
              <StatusBadge tone="violet">PANEL 03 · KNOWLEDGE</StatusBadge>
            </div>
            <h3 className="rg-font-display text-2xl font-extrabold text-[#17140D]">
              Knowledge Intelligence
            </h3>
            <p className="text-sm leading-relaxed text-[#524B40]">
              Connects natural-language questions to road safety regulations, government guides, and
              peer-reviewed research using hybrid semantic + keyword retrieval with traceable
              citations.
            </p>
            <div className="flex flex-wrap gap-2">
              <StatusBadge tone="purple" dot>Regulations</StatusBadge>
              <StatusBadge tone="sky" dot>Research Papers</StatusBadge>
              <StatusBadge tone="teal" dot>Cited Passages</StatusBadge>
            </div>
            <div className="pt-1">
              <Link href="/assistant" className="rg-btn rg-btn-primary rg-btn-sm">
                <span>Open AI &amp; Knowledge</span>
                <ArrowRight size={15} aria-hidden="true" />
              </Link>
            </div>
          </div>

          <div className="min-w-0 space-y-4">
            {/* Search preview + docs */}
            <div className="grid gap-3 sm:grid-cols-2">
              <div className="rounded-[14px] border-2 border-[#78008F] bg-[#DCEFFF] p-3.5 shadow-[3px_3px_0_0_#78008F]">
                <div className="mb-1.5 flex items-center gap-2">
                  <Scale size={15} className="text-[#17140D]" aria-hidden="true" />
                  <span className="rg-font-display text-xs font-bold text-[#17140D]">
                    Regulation Document
                  </span>
                </div>
                <p className="text-[0.75rem] leading-snug text-[#2E2920]">
                  Motor Vehicles Act speed limits, penalties &amp; safety mandates.
                </p>
                <div className="mt-2">
                  <StatusBadge tone="purple">[1] Cited Source</StatusBadge>
                </div>
              </div>

              <div className="rounded-[14px] border-2 border-[#17140D] bg-[#EBE8FC] p-3.5 shadow-[3px_3px_0_0_#17140D]">
                <div className="mb-1.5 flex items-center gap-2">
                  <FileText size={15} className="text-[#17140D]" aria-hidden="true" />
                  <span className="rg-font-display text-xs font-bold text-[#17140D]">
                    Research Document
                  </span>
                </div>
                <p className="text-[0.75rem] leading-snug text-[#2E2920]">
                  Traffic forecasting benchmarks &amp; road-safety audit frameworks.
                </p>
                <div className="mt-2">
                  <StatusBadge tone="teal">[2] Cited Source</StatusBadge>
                </div>
              </div>
            </div>

            {/* Search result preview + Connected AI Knowledge Graph */}
            <div className="rounded-[16px] border-2 border-[#17140D] bg-[#FBF7EE] p-4 shadow-[3px_3px_0_0_#17140D]">
              <div className="mb-3 flex items-center gap-2 rounded-full border-2 border-[#17140D] bg-white px-3 py-1.5 text-xs font-medium text-[#524B40]">
                <Search size={13} className="text-[#78008F]" aria-hidden="true" />
                <span>“Speed limit guidelines and wet-road safety interventions”</span>
              </div>
              <svg
                viewBox="0 0 500 92"
                fill="none"
                role="img"
                aria-label="Connected AI knowledge graph linking query to law, research, and recommendation nodes"
                className="block h-[84px] w-full"
              >
                <line x1="90" y1="46" x2="215" y2="24" stroke="#6B5BE6" strokeWidth="2.5" />
                <line x1="90" y1="46" x2="215" y2="68" stroke="#3AA0FF" strokeWidth="2.5" />
                <line x1="250" y1="24" x2="395" y2="46" stroke="#12B3A4" strokeWidth="2.5" />
                <line x1="250" y1="68" x2="395" y2="46" stroke="#FF5B57" strokeWidth="2.5" />
                <rect x="20" y="28" width="96" height="36" rx="18" fill="#78008F" stroke="#17140D" strokeWidth="2" />
                <text x="45" y="50" fill="#FFFFFF" fontSize="11" fontWeight="800">QUERY</text>
                <rect x="190" y="8" width="108" height="30" rx="15" fill="#DCEFFF" stroke="#17140D" strokeWidth="2" />
                <text x="210" y="27" fill="#17140D" fontSize="10" fontWeight="800">[1] LAW</text>
                <rect x="190" y="54" width="108" height="30" rx="15" fill="#DAF5F2" stroke="#17140D" strokeWidth="2" />
                <text x="204" y="73" fill="#17140D" fontSize="10" fontWeight="800">[2] STUDY</text>
                <rect x="352" y="26" width="128" height="40" rx="20" fill="#FFC531" stroke="#17140D" strokeWidth="2" />
                <text x="372" y="50" fill="#17140D" fontSize="10.5" fontWeight="800">CITED BRIEF</text>
              </svg>
            </div>
          </div>
        </article>
      </div>
    </section>
  );
}
