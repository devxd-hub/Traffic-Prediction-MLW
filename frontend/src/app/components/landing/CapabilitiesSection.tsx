import Link from 'next/link';
import {
  Activity,
  ArrowRight,
  BookOpen,
  Compass,
  ShieldAlert,
  Sparkles,
  TrendingUp,
} from 'lucide-react';
import { EyebrowLabel, StatusBadge } from '../../../components/ui';

function ForecastVisual() {
  return (
    <svg viewBox="0 0 280 120" fill="none" aria-hidden="true" className="h-[116px] w-full rounded-[14px] border-2 border-[#17140D] bg-[#FBF7EE]">
      {[30, 60, 90].map((y) => (
        <line key={y} x1="16" y1={y} x2="264" y2={y} stroke="#17140D" strokeOpacity="0.1" strokeDasharray="4 4" />
      ))}
      <rect x="166" y="12" width="98" height="96" rx="8" fill="#EBE8FC" fillOpacity="0.6" />
      <line x1="166" y1="12" x2="166" y2="108" stroke="#6B5BE6" strokeWidth="1.5" strokeDasharray="3 3" />
      <path d="M22 86 L54 70 L88 76 L122 50 L166 56" stroke="#17140D" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M166 56 L202 42 L232 48 L256 30" stroke="#78008F" strokeWidth="3" strokeDasharray="5 5" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx="166" cy="56" r="5" fill="#12B3A4" stroke="#17140D" strokeWidth="2" />
      <circle cx="256" cy="30" r="5" fill="#FFC531" stroke="#17140D" strokeWidth="2" />
      <text x="22" y="26" fill="#524B40" fontSize="9" fontWeight="700">OBSERVED</text>
      <text x="176" y="26" fill="#78008F" fontSize="9" fontWeight="700">FORECAST</text>
    </svg>
  );
}

function RiskVisual() {
  return (
    <svg viewBox="0 0 280 120" fill="none" aria-hidden="true" className="h-[116px] w-full rounded-[14px] border-2 border-[#17140D] bg-[#FBF7EE]">
      {/* Risk gauge bar */}
      <rect x="22" y="68" width="166" height="22" rx="11" fill="#EBE2CE" stroke="#17140D" strokeWidth="2" />
      <rect x="22" y="68" width="62" height="22" rx="11" fill="#78008F" />
      <rect x="74" y="68" width="54" height="22" fill="#6B5BE6" />
      <rect x="128" y="68" width="44" height="22" rx="4" fill="#FF5B57" />
      <circle cx="148" cy="79" r="10" fill="#FFFFFF" stroke="#17140D" strokeWidth="2.5" />
      <circle cx="148" cy="79" r="3.5" fill="#FF5B57" />
      <text x="22" y="54" fill="#17140D" fontSize="10" fontWeight="800">RELATIVE RISK INDEX</text>
      <text x="22" y="106" fill="#524B40" fontSize="8.5" fontWeight="700">LOW</text>
      <text x="150" y="106" fill="#6E100E" fontSize="8.5" fontWeight="700">ELEVATED</text>
      {/* Location marker */}
      <path d="M232 22 C214 22 201 35 201 52 C201 74 232 98 232 98 C232 98 263 74 263 52 C263 35 250 22 232 22 Z" fill="#FF5B57" stroke="#17140D" strokeWidth="2.5" strokeLinejoin="round" />
      <circle cx="232" cy="52" r="10" fill="#FFC531" stroke="#17140D" strokeWidth="2" />
    </svg>
  );
}

function AnomalyVisual() {
  return (
    <svg viewBox="0 0 280 120" fill="none" aria-hidden="true" className="h-[116px] w-full rounded-[14px] border-2 border-[#17140D] bg-[#FBF7EE]">
      <rect x="16" y="42" width="248" height="44" rx="6" fill="#DAF5F2" fillOpacity="0.65" />
      <line x1="16" y1="42" x2="264" y2="42" stroke="#12B3A4" strokeWidth="1.5" strokeDasharray="4 4" />
      <line x1="16" y1="86" x2="264" y2="86" stroke="#12B3A4" strokeWidth="1.5" strokeDasharray="4 4" />
      <path d="M20 66 L52 62 L82 68 L112 60 L138 64 L158 22 L178 68 L210 62 L238 65 L260 60" stroke="#17140D" strokeWidth="2.8" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx="158" cy="22" r="12" fill="#FF5B57" fillOpacity="0.22" stroke="#FF5B57" strokeWidth="2" strokeDasharray="3 3" />
      <circle cx="158" cy="22" r="6" fill="#FF5B57" stroke="#17140D" strokeWidth="2" />
      <rect x="180" y="14" width="76" height="18" rx="9" fill="#FFC531" stroke="#17140D" strokeWidth="1.6" />
      <text x="193" y="26" fill="#17140D" fontSize="8.5" fontWeight="800">ANOMALY</text>
      <text x="20" y="106" fill="#524B40" fontSize="8.5" fontWeight="700">EXPECTED BAND</text>
    </svg>
  );
}

function HotspotVisual() {
  return (
    <svg viewBox="0 0 280 120" fill="none" aria-hidden="true" className="h-[116px] w-full rounded-[14px] border-2 border-[#17140D] bg-[#FBF7EE]">
      {/* Grid */}
      {[56, 112, 168, 224].map((x) => (
        <line key={x} x1={x} y1="0" x2={x} y2="120" stroke="#17140D" strokeOpacity="0.08" />
      ))}
      {[30, 60, 90].map((y) => (
        <line key={y} x1="0" y1={y} x2="280" y2={y} stroke="#17140D" strokeOpacity="0.08" />
      ))}
      {/* Heatmap concentric blobs */}
      <circle cx="96" cy="64" r="40" fill="#FFC531" fillOpacity="0.32" />
      <circle cx="96" cy="64" r="24" fill="#FF5B57" fillOpacity="0.48" />
      <circle cx="96" cy="64" r="10" fill="#FF5B57" stroke="#17140D" strokeWidth="2" />
      <circle cx="196" cy="48" r="28" fill="#6B5BE6" fillOpacity="0.24" />
      <circle cx="196" cy="48" r="14" fill="#78008F" fillOpacity="0.55" />
      <circle cx="196" cy="48" r="7" fill="#78008F" stroke="#17140D" strokeWidth="2" />
      <circle cx="222" cy="88" r="16" fill="#12B3A4" fillOpacity="0.4" />
      <circle cx="222" cy="88" r="6" fill="#12B3A4" stroke="#17140D" strokeWidth="1.8" />
      {/* Road contour */}
      <path d="M18 96 C68 42, 134 94, 260 28" stroke="#17140D" strokeWidth="2.5" strokeLinecap="round" strokeDasharray="6 4" />
    </svg>
  );
}

function ShapVisual() {
  return (
    <svg viewBox="0 0 280 120" fill="none" aria-hidden="true" className="h-[116px] w-full rounded-[14px] border-2 border-[#17140D] bg-[#FBF7EE]">
      {/* Zero baseline */}
      <line x1="146" y1="14" x2="146" y2="106" stroke="#17140D" strokeWidth="2" strokeDasharray="4 3" />
      {/* Feature bars (diverging SHAP style) */}
      <text x="16" y="32" fill="#17140D" fontSize="8.5" fontWeight="700">Speed Limit</text>
      <rect x="146" y="21" width="92" height="14" rx="5" fill="#FF5B57" stroke="#17140D" strokeWidth="1.8" />
      <text x="16" y="56" fill="#17140D" fontSize="8.5" fontWeight="700">Weather: Rain</text>
      <rect x="146" y="45" width="66" height="14" rx="5" fill="#78008F" stroke="#17140D" strokeWidth="1.8" />
      <text x="16" y="80" fill="#17140D" fontSize="8.5" fontWeight="700">Road Lighting</text>
      <rect x="96" y="69" width="50" height="14" rx="5" fill="#12B3A4" stroke="#17140D" strokeWidth="1.8" />
      <text x="16" y="102" fill="#17140D" fontSize="8.5" fontWeight="700">Experience</text>
      <rect x="114" y="91" width="32" height="14" rx="5" fill="#3AA0FF" stroke="#17140D" strokeWidth="1.8" />
      <text x="150" y="114" fill="#6E100E" fontSize="7.5" fontWeight="700">+ RISK</text>
      <text x="108" y="114" fill="#0E6960" fontSize="7.5" fontWeight="700">- RISK</text>
    </svg>
  );
}

function KnowledgeVisual() {
  return (
    <svg viewBox="0 0 280 120" fill="none" aria-hidden="true" className="h-[116px] w-full rounded-[14px] border-2 border-[#17140D] bg-[#FBF7EE]">
      {/* Document */}
      <rect x="20" y="14" width="110" height="92" rx="10" fill="#FFFFFF" stroke="#17140D" strokeWidth="2.2" />
      <line x1="34" y1="32" x2="114" y2="32" stroke="#17140D" strokeWidth="2.5" strokeLinecap="round" />
      {/* Highlighted citation line */}
      <rect x="30" y="44" width="90" height="16" rx="4" fill="#FFC531" stroke="#17140D" strokeWidth="1.4" />
      <line x1="36" y1="52" x2="112" y2="52" stroke="#17140D" strokeWidth="2" strokeLinecap="round" />
      <line x1="34" y1="72" x2="104" y2="72" stroke="#17140D" strokeWidth="1.8" strokeOpacity="0.4" strokeLinecap="round" />
      <line x1="34" y1="86" x2="88" y2="86" stroke="#17140D" strokeWidth="1.8" strokeOpacity="0.4" strokeLinecap="round" />
      {/* Search connections */}
      <line x1="120" y1="52" x2="180" y2="34" stroke="#6B5BE6" strokeWidth="2.2" />
      <line x1="120" y1="52" x2="180" y2="70" stroke="#3AA0FF" strokeWidth="2.2" />
      <line x1="120" y1="52" x2="180" y2="96" stroke="#12B3A4" strokeWidth="2.2" />
      {/* Connected citation chips */}
      <rect x="180" y="20" width="80" height="24" rx="12" fill="#EBE8FC" stroke="#17140D" strokeWidth="1.8" />
      <text x="194" y="35" fill="#17140D" fontSize="8.5" fontWeight="800">[1] LAW</text>
      <rect x="180" y="56" width="80" height="24" rx="12" fill="#DCEFFF" stroke="#17140D" strokeWidth="1.8" />
      <text x="192" y="71" fill="#17140D" fontSize="8.5" fontWeight="800">[2] GUIDE</text>
      <rect x="180" y="86" width="80" height="22" rx="11" fill="#DAF5F2" stroke="#17140D" strokeWidth="1.8" />
      <text x="191" y="100" fill="#17140D" fontSize="8.5" fontWeight="800">[3] STUDY</text>
    </svg>
  );
}

const CAPABILITY_CARDS = [
  {
    id: 'forecasting',
    badge: 'FORECASTING',
    badgeTone: 'purple' as const,
    icon: TrendingUp,
    chipBg: 'bg-[#78008F] text-white',
    cornerBg: 'bg-[#78008F]',
    title: 'Traffic Forecasting',
    description:
      'Estimate future traffic conditions using historical observations and relevant temporal features.',
    href: '/traffic',
    visual: <ForecastVisual />,
  },
  {
    id: 'risk',
    badge: 'RISK',
    badgeTone: 'coral' as const,
    icon: ShieldAlert,
    chipBg: 'bg-[#FF5B57] text-white',
    cornerBg: 'bg-[#FF5B57]',
    title: 'Accident Risk Analysis',
    description:
      'Analyse defined accident-related outcomes using relevant historical, environmental and road information.',
    href: '/risk',
    visual: <RiskVisual />,
  },
  {
    id: 'anomaly',
    badge: 'DETECTION',
    badgeTone: 'mustard' as const,
    icon: Activity,
    chipBg: 'bg-[#FFC531] text-[#17140D]',
    cornerBg: 'bg-[#FFC531]',
    title: 'Traffic Anomaly Detection',
    description:
      'Identify unusual traffic behaviour by examining deviations from expected traffic patterns.',
    href: '/risk',
    visual: <AnomalyVisual />,
  },
  {
    id: 'hotspots',
    badge: 'SPATIAL',
    badgeTone: 'sky' as const,
    icon: Compass,
    chipBg: 'bg-[#3AA0FF] text-[#17140D]',
    cornerBg: 'bg-[#3AA0FF]',
    title: 'Accident Hotspot Analysis',
    description:
      'Visualize geographical concentrations of historical accident records and examine their spatial distribution.',
    href: '/risk',
    visual: <HotspotVisual />,
  },
  {
    id: 'xai',
    badge: 'EXPLAINABLE AI',
    badgeTone: 'teal' as const,
    icon: Sparkles,
    chipBg: 'bg-[#12B3A4] text-[#17140D]',
    cornerBg: 'bg-[#12B3A4]',
    title: 'Explainable AI',
    description:
      'Understand the contribution of input features to individual model predictions through explainability techniques.',
    href: '/risk',
    visual: <ShapVisual />,
  },
  {
    id: 'knowledge',
    badge: 'KNOWLEDGE',
    badgeTone: 'violet' as const,
    icon: BookOpen,
    chipBg: 'bg-[#6B5BE6] text-white',
    cornerBg: 'bg-[#6B5BE6]',
    title: 'Safety Knowledge Intelligence',
    description:
      'Retrieve relevant guidelines, technical publications and research to provide supporting evidence for safety analysis.',
    href: '/assistant',
    visual: <KnowledgeVisual />,
  },
] as const;

export default function CapabilitiesSection() {
  return (
    <section
      aria-label="ROADGUARD platform capabilities"
      className="mx-auto w-full max-w-[1360px] px-5 py-16 sm:px-8"
    >
      {/* Centered Heading matching Memphis section hierarchy */}
      <div className="mx-auto mb-12 max-w-2xl space-y-3 text-center">
        <div className="flex justify-center">
          <EyebrowLabel color="violet">WHAT ROADGUARD CAN ANALYSE</EyebrowLabel>
        </div>
        <h2 className="rg-font-display text-3xl font-extrabold leading-[1.06] tracking-[-0.025em] text-[#17140D] sm:text-[2.75rem]">
          From traffic patterns to safer road decisions.
        </h2>
        <p className="mx-auto max-w-[56ch] text-[0.98rem] leading-relaxed text-[#524B40]">
          Explore the analytical capabilities that bring different dimensions of transportation
          intelligence into one platform.
        </p>
      </div>

      {/* Responsive 3-column grid (1 col mobile, 2 tablet, 3 desktop) */}
      <div className="grid grid-cols-1 gap-6 md:grid-cols-2 lg:grid-cols-3">
        {CAPABILITY_CARDS.map((card) => {
          const Icon = card.icon;
          return (
            <Link
              key={card.id}
              href={card.href}
              className="group relative flex h-full flex-col overflow-hidden rounded-[22px] border-[3px] border-[#17140D] bg-white p-6 shadow-[8px_8px_0_0_#17140D] transition-[transform,box-shadow] duration-150 ease-out hover:translate-x-[3px] hover:translate-y-[3px] hover:shadow-[3px_3px_0_0_#17140D] focus-visible:outline-[3px] focus-visible:outline-[#6B5BE6] focus-visible:outline-offset-2"
            >
              {/* Soft translucent corner-circle accent bleeding off bottom-right */}
              <span
                aria-hidden="true"
                className={`pointer-events-none absolute -bottom-10 -right-10 h-32 w-32 rounded-full opacity-20 ${card.cornerBg}`}
              />

              {/* Top Row: Large Outlined Icon-Chip + Status Badge */}
              <div className="relative z-10 mb-4 flex items-start justify-between gap-3">
                <span
                  aria-hidden="true"
                  className={`inline-flex h-[56px] w-[56px] shrink-0 items-center justify-center rounded-[16px] border-[3px] border-[#17140D] shadow-[4px_4px_0_0_#17140D] ${card.chipBg}`}
                >
                  <Icon size={24} strokeWidth={2.25} />
                </span>
                <StatusBadge tone={card.badgeTone}>{card.badge}</StatusBadge>
              </div>

              <div className="relative z-10 mb-4">{card.visual}</div>

              <h3 className="rg-font-display relative z-10 text-lg font-extrabold leading-snug text-[#17140D]">
                {card.title}
              </h3>
              <p className="relative z-10 mt-2 text-sm leading-relaxed text-[#524B40]">
                {card.description}
              </p>

              <div className="relative z-10 mt-auto flex items-center justify-between pt-4 text-xs font-bold text-[#78008F]">
                <span className="rg-font-display">Explore module</span>
                <ArrowRight
                  size={15}
                  aria-hidden="true"
                  className="transition-transform duration-150 group-hover:translate-x-1"
                />
              </div>
            </Link>
          );
        })}
      </div>
    </section>
  );
}
