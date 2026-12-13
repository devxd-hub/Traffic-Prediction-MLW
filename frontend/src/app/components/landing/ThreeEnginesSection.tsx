import Link from 'next/link';
import { ArrowRight, BookOpen, BotMessageSquare, Cpu } from 'lucide-react';
import { EyebrowLabel, IconChip, StatusBadge } from '../../../components/ui';

function MlEngineVisual() {
  return (
    <svg
      viewBox="0 0 320 148"
      fill="none"
      role="img"
      aria-label="Illustration of traffic forecasting chart, accident risk indicator, anomaly graph, and hotspot map preview"
      className="h-auto w-full rounded-[14px] border-2 border-[#17140D] bg-white"
    >
      {/* Top-left: Traffic forecasting chart */}
      <rect x="10" y="10" width="148" height="62" rx="8" fill="#DAF5F2" stroke="#17140D" strokeWidth="2" />
      <path d="M22 56 L48 44 L74 48 L100 30" stroke="#17140D" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M100 30 L124 36 L146 22" stroke="#6B5BE6" strokeWidth="2.5" strokeDasharray="4 4" strokeLinecap="round" />
      <circle cx="100" cy="30" r="3.5" fill="#12B3A4" stroke="#17140D" strokeWidth="1.5" />
      <circle cx="146" cy="22" r="3.5" fill="#FFC531" stroke="#17140D" strokeWidth="1.5" />

      {/* Top-right: Accident-risk indicator */}
      <rect x="168" y="10" width="142" height="62" rx="8" fill="#FBF7EE" stroke="#17140D" strokeWidth="2" />
      <text x="180" y="30" fill="#17140D" fontSize="9.5" fontWeight="700">RISK LEVEL</text>
      <rect x="180" y="38" width="118" height="12" rx="6" fill="#EBE2CE" stroke="#17140D" strokeWidth="1.5" />
      <rect x="180" y="38" width="46" height="12" rx="6" fill="#12B3A4" />
      <rect x="220" y="38" width="38" height="12" fill="#FFC531" />
      <rect x="258" y="38" width="22" height="12" rx="4" fill="#FF5B57" />
      <circle cx="256" cy="44" r="7" fill="#FFFFFF" stroke="#17140D" strokeWidth="2" />
      <text x="180" y="63" fill="#524B40" fontSize="8" fontWeight="600">Relative Score</text>

      {/* Bottom-left: Anomaly detection spike graph */}
      <rect x="10" y="80" width="148" height="58" rx="8" fill="#EBE8FC" stroke="#17140D" strokeWidth="2" />
      <path d="M22 116 L46 114 L66 118 L86 92 L106 117 L130 113 L146 115" stroke="#17140D" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
      <circle cx="86" cy="92" r="5" fill="#FF5B57" stroke="#17140D" strokeWidth="1.8" />
      <line x1="20" y1="101" x2="148" y2="101" stroke="#6B5BE6" strokeWidth="1.5" strokeDasharray="3 3" />

      {/* Bottom-right: Hotspot map preview */}
      <rect x="168" y="80" width="142" height="58" rx="8" fill="#DAF5F2" stroke="#17140D" strokeWidth="2" />
      <path d="M180 124 C208 92, 250 124, 298 92" stroke="#17140D" strokeWidth="2.5" strokeLinecap="round" />
      <circle cx="204" cy="108" r="5" fill="#6B5BE6" stroke="#17140D" strokeWidth="1.5" />
      <circle cx="248" cy="109" r="6.5" fill="#FF5B57" stroke="#17140D" strokeWidth="1.8" />
      <circle cx="288" cy="98" r="4.5" fill="#FFC531" stroke="#17140D" strokeWidth="1.5" />
    </svg>
  );
}

function RagEngineVisual() {
  return (
    <svg
      viewBox="0 0 320 148"
      fill="none"
      role="img"
      aria-label="Illustration of document stack, semantic search, vector embedding nodes, and citation card"
      className="h-auto w-full rounded-[14px] border-2 border-[#17140D] bg-white"
    >
      {/* Left: Document stack */}
      <rect x="18" y="34" width="66" height="86" rx="8" fill="#EBE8FC" stroke="#17140D" strokeWidth="2" />
      <rect x="14" y="26" width="66" height="86" rx="8" fill="#DCEFFF" stroke="#17140D" strokeWidth="2" />
      <rect x="10" y="18" width="66" height="86" rx="8" fill="#FFFFFF" stroke="#17140D" strokeWidth="2" />
      <line x1="20" y1="36" x2="64" y2="36" stroke="#17140D" strokeWidth="2.2" strokeLinecap="round" />
      <line x1="20" y1="48" x2="58" y2="48" stroke="#3AA0FF" strokeWidth="2.2" strokeLinecap="round" />
      <line x1="20" y1="60" x2="64" y2="60" stroke="#17140D" strokeWidth="1.8" strokeOpacity="0.4" strokeLinecap="round" />
      <line x1="20" y1="72" x2="52" y2="72" stroke="#17140D" strokeWidth="1.8" strokeOpacity="0.4" strokeLinecap="round" />
      <rect x="20" y="84" width="32" height="10" rx="5" fill="#6B5BE6" stroke="#17140D" strokeWidth="1.2" />

      {/* Center: Semantic search bar + vector embedding nodes */}
      <rect x="98" y="18" width="112" height="26" rx="13" fill="#FBF7EE" stroke="#17140D" strokeWidth="2" />
      <circle cx="114" cy="31" r="5" fill="#3AA0FF" stroke="#17140D" strokeWidth="1.6" />
      <line x1="118" y1="35" x2="122" y2="39" stroke="#17140D" strokeWidth="2" strokeLinecap="round" />
      <line x1="130" y1="31" x2="196" y2="31" stroke="#17140D" strokeWidth="2" strokeOpacity="0.45" strokeLinecap="round" />

      {/* Embedding network */}
      <line x1="114" y1="76" x2="154" y2="64" stroke="#6B5BE6" strokeWidth="2" />
      <line x1="154" y1="64" x2="192" y2="86" stroke="#6B5BE6" strokeWidth="2" />
      <line x1="114" y1="76" x2="144" y2="112" stroke="#3AA0FF" strokeWidth="2" />
      <line x1="144" y1="112" x2="192" y2="86" stroke="#3AA0FF" strokeWidth="2" />
      <line x1="154" y1="64" x2="144" y2="112" stroke="#17140D" strokeWidth="1.4" strokeDasharray="3 3" />
      <circle cx="114" cy="76" r="8" fill="#3AA0FF" stroke="#17140D" strokeWidth="2" />
      <circle cx="154" cy="64" r="9" fill="#6B5BE6" stroke="#17140D" strokeWidth="2" />
      <circle cx="192" cy="86" r="8" fill="#12B3A4" stroke="#17140D" strokeWidth="2" />
      <circle cx="144" cy="112" r="7" fill="#FFC531" stroke="#17140D" strokeWidth="2" />

      {/* Right: Citation / reference card */}
      <rect x="222" y="24" width="88" height="98" rx="10" fill="#DCEFFF" stroke="#17140D" strokeWidth="2" />
      <rect x="232" y="36" width="34" height="14" rx="7" fill="#6B5BE6" stroke="#17140D" strokeWidth="1.5" />
      <text x="240" y="46" fill="#FFFFFF" fontSize="8" fontWeight="700">[1]</text>
      <line x1="232" y1="62" x2="298" y2="62" stroke="#17140D" strokeWidth="2" strokeLinecap="round" />
      <line x1="232" y1="74" x2="290" y2="74" stroke="#17140D" strokeWidth="1.8" strokeOpacity="0.45" strokeLinecap="round" />
      <line x1="232" y1="86" x2="282" y2="86" stroke="#17140D" strokeWidth="1.8" strokeOpacity="0.45" strokeLinecap="round" />
      <rect x="232" y="98" width="60" height="12" rx="6" fill="#FFFFFF" stroke="#17140D" strokeWidth="1.5" />
    </svg>
  );
}

function LlmEngineVisual() {
  return (
    <svg
      viewBox="0 0 320 148"
      fill="none"
      role="img"
      aria-label="Illustration of AI conversation bubble, connected tool nodes, report preview, and citation markers"
      className="h-auto w-full rounded-[14px] border-2 border-[#17140D] bg-white"
    >
      {/* Top-left: AI conversation bubble */}
      <rect x="12" y="14" width="146" height="50" rx="12" fill="#EBE8FC" stroke="#17140D" strokeWidth="2" />
      <line x1="24" y1="30" x2="118" y2="30" stroke="#17140D" strokeWidth="2.2" strokeLinecap="round" />
      <line x1="24" y1="42" x2="96" y2="42" stroke="#17140D" strokeWidth="1.8" strokeOpacity="0.5" strokeLinecap="round" />
      {/* Citation marker pills inside bubble */}
      <rect x="108" y="36" width="20" height="12" rx="6" fill="#FF5B57" stroke="#17140D" strokeWidth="1.3" />
      <text x="114" y="45" fill="#FFFFFF" fontSize="7.5" fontWeight="700">1</text>
      <rect x="131" y="36" width="18" height="12" rx="6" fill="#6B5BE6" stroke="#17140D" strokeWidth="1.3" />
      <text x="137" y="45" fill="#FFFFFF" fontSize="7.5" fontWeight="700">2</text>

      {/* Bottom-left: Connected tool nodes */}
      <line x1="82" y1="64" x2="38" y2="108" stroke="#17140D" strokeWidth="2" />
      <line x1="82" y1="64" x2="84" y2="112" stroke="#17140D" strokeWidth="2" />
      <line x1="82" y1="64" x2="132" y2="108" stroke="#17140D" strokeWidth="2" />
      <rect x="16" y="98" width="44" height="32" rx="8" fill="#12B3A4" stroke="#17140D" strokeWidth="2" />
      <text x="27" y="117" fill="#17140D" fontSize="8.5" fontWeight="800">ML</text>
      <rect x="64" y="102" width="42" height="32" rx="8" fill="#FFC531" stroke="#17140D" strokeWidth="2" />
      <text x="75" y="121" fill="#17140D" fontSize="8.5" fontWeight="800">RAG</text>
      <rect x="112" y="98" width="44" height="32" rx="8" fill="#FF5B57" stroke="#17140D" strokeWidth="2" />
      <text x="122" y="117" fill="#FFFFFF" fontSize="8.5" fontWeight="800">SHAP</text>

      {/* Right: Structured report preview */}
      <rect x="176" y="14" width="132" height="120" rx="12" fill="#FFE4E3" stroke="#17140D" strokeWidth="2" />
      <rect x="188" y="26" width="108" height="22" rx="6" fill="#FFFFFF" stroke="#17140D" strokeWidth="1.5" />
      <text x="198" y="40" fill="#17140D" fontSize="8.5" fontWeight="800">SAFETY REPORT</text>
      <line x1="188" y1="62" x2="290" y2="62" stroke="#17140D" strokeWidth="2" strokeLinecap="round" />
      <line x1="188" y1="76" x2="274" y2="76" stroke="#17140D" strokeWidth="1.8" strokeOpacity="0.45" strokeLinecap="round" />
      <line x1="188" y1="90" x2="284" y2="90" stroke="#17140D" strokeWidth="1.8" strokeOpacity="0.45" strokeLinecap="round" />
      <rect x="188" y="104" width="48" height="18" rx="9" fill="#6B5BE6" stroke="#17140D" strokeWidth="1.5" />
      <text x="197" y="116" fill="#FFFFFF" fontSize="7.5" fontWeight="700">SOURCES</text>
      <rect x="242" y="104" width="48" height="18" rx="9" fill="#FFC531" stroke="#17140D" strokeWidth="1.5" />
      <text x="252" y="116" fill="#17140D" fontSize="7.5" fontWeight="700">EXPORT</text>
    </svg>
  );
}

const ENGINES = [
  {
    id: 'ml',
    badge: 'PREDICTION ENGINE',
    badgeTone: 'teal' as const,
    chipColor: 'teal' as const,
    surface: 'bg-[#DAF5F2]',
    accentBar: 'bg-[#6B5BE6]',
    icon: Cpu,
    title: 'Machine Learning',
    question: 'What is likely to happen?',
    description:
      'Machine Learning analyses historical transportation observations and available environmental information to estimate future traffic conditions, assess defined accident-related outcomes and identify unusual traffic patterns.',
    href: '/traffic',
    cta: 'Explore Traffic & Risk',
    visual: <MlEngineVisual />,
  },
  {
    id: 'rag',
    badge: 'KNOWLEDGE ENGINE',
    badgeTone: 'sky' as const,
    chipColor: 'sky' as const,
    surface: 'bg-[#DCEFFF]',
    accentBar: 'bg-[#6B5BE6]',
    icon: BookOpen,
    title: 'Retrieval-Augmented Generation',
    question: 'What do we know about it?',
    description:
      'RAG retrieves relevant information from road safety regulations, government publications, technical documents and documented research to provide supporting evidence.',
    href: '/assistant',
    cta: 'Search Safety Knowledge',
    visual: <RagEngineVisual />,
  },
  {
    id: 'llm',
    badge: 'DECISION-SUPPORT ENGINE',
    badgeTone: 'violet' as const,
    chipColor: 'coral' as const,
    surface: 'bg-[#EBE8FC]',
    accentBar: 'bg-[#FF5B57]',
    icon: BotMessageSquare,
    title: 'Large Language Model',
    question: 'What does it mean, and what can we do?',
    description:
      'The LLM connects user questions with approved analytical tools, interprets model outputs, incorporates retrieved evidence and generates understandable explanations and reports.',
    href: '/scenarios',
    cta: 'Open Scenarios & Reports',
    visual: <LlmEngineVisual />,
  },
] as const;

export default function ThreeEnginesSection() {
  return (
    <section
      id="intelligence"
      aria-label="Three engines of ROADGUARD"
      className="mx-auto w-full max-w-[1360px] px-5 py-16 sm:px-8"
    >
      {/* Heading */}
      <div className="mb-10 max-w-2xl space-y-3">
        <EyebrowLabel color="violet">PLATFORM ARCHITECTURE</EyebrowLabel>
        <h2 className="rg-font-display text-3xl font-extrabold leading-[1.12] tracking-tight text-[#17140D] sm:text-4xl">
          Three engines. One clearer picture of the road.
        </h2>
        <p className="text-[0.98rem] leading-relaxed text-[#524B40]">
          ROADGUARD combines predictive models, verified knowledge and intelligent interaction to
          transform transportation data into useful road safety intelligence.
        </p>
      </div>

      {/* Three Equal-Height Distinct Cards */}
      <div className="grid gap-6 lg:grid-cols-3">
        {ENGINES.map((engine) => {
          const Icon = engine.icon;
          return (
            <Link
              key={engine.id}
              href={engine.href}
              className={`group relative flex h-full flex-col overflow-hidden rounded-[22px] border-[3px] border-[#17140D] p-6 shadow-[8px_8px_0_0_#17140D] transition-[transform,box-shadow] duration-150 ease-out hover:translate-x-[3px] hover:translate-y-[3px] hover:shadow-[3px_3px_0_0_#17140D] focus-visible:outline-[3px] focus-visible:outline-[#6B5BE6] focus-visible:outline-offset-2 ${engine.surface}`}
            >
              <span
                aria-hidden="true"
                className={`pointer-events-none absolute -bottom-10 -right-10 h-32 w-32 rounded-full opacity-20 ${engine.accentBar}`}
              />
              {/* Top row: Badge + Icon Chip */}
              <div className="mb-4 flex items-center justify-between gap-3">
                <StatusBadge tone={engine.badgeTone}>{engine.badge}</StatusBadge>
                <IconChip color={engine.chipColor}>
                  <Icon size={20} />
                </IconChip>
              </div>

              {/* Heading & Guiding Question */}
              <h3 className="rg-font-display text-xl font-extrabold leading-snug text-[#17140D]">
                {engine.title}
              </h3>
              <p className="rg-font-display mt-1.5 text-sm font-bold text-[#78008F]">
                “{engine.question}”
              </p>

              {/* Accent Divider */}
              <div className={`my-4 h-1.5 w-14 rounded-full border border-[#17140D] ${engine.accentBar}`} />

              {/* Description */}
              <p className="mb-5 text-sm leading-relaxed text-[#2E2920]">{engine.description}</p>

              {/* Custom Vector Illustration */}
              <div className="mt-auto">{engine.visual}</div>

              {/* Card Action Footer */}
              <div className="mt-5 flex items-center justify-between border-t-2 border-[#17140D]/15 pt-3.5 text-xs font-bold text-[#17140D]">
                <span className="rg-font-display">{engine.cta}</span>
                <ArrowRight
                  size={16}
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
