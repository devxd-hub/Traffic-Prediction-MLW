import {
  ArrowDown,
  ArrowRight,
  BrainCircuit,
  Database,
  FileSearch,
  MessageSquareText,
  SlidersHorizontal,
} from 'lucide-react';
import { EyebrowLabel, IconChip } from '../../../components/ui';

const WORKFLOW_STEPS = [
  {
    num: '01',
    title: 'Data Collection',
    description:
      'Transportation observations, accident records, weather information and road infrastructure data are collected from documented sources.',
    icon: Database,
    chipColor: 'purple' as const,
    cardBg: 'bg-[#F4E0F8]',
    badgeBg: 'bg-[#78008F] text-white',
    motif: (
      <svg viewBox="0 0 120 28" fill="none" aria-hidden="true" className="h-6 w-24">
        <rect x="2" y="6" width="26" height="16" rx="4" fill="#FFFFFF" stroke="#17140D" strokeWidth="1.8" />
        <rect x="34" y="6" width="26" height="16" rx="4" fill="#78008F" stroke="#17140D" strokeWidth="1.8" />
        <rect x="66" y="6" width="26" height="16" rx="4" fill="#FFC531" stroke="#17140D" strokeWidth="1.8" />
        <circle cx="106" cy="14" r="6" fill="#12B3A4" stroke="#17140D" strokeWidth="1.8" />
      </svg>
    ),
  },
  {
    num: '02',
    title: 'Data Preparation',
    description:
      'Data is cleaned, standardized, temporally aligned, geographically processed, validated and converted into relevant features.',
    icon: SlidersHorizontal,
    chipColor: 'mustard' as const,
    cardBg: 'bg-[#FFF3CC]',
    badgeBg: 'bg-[#FFC531] text-[#17140D]',
    motif: (
      <svg viewBox="0 0 120 28" fill="none" aria-hidden="true" className="h-6 w-24">
        <line x1="6" y1="8" x2="114" y2="8" stroke="#17140D" strokeWidth="2.2" strokeLinecap="round" />
        <circle cx="42" cy="8" r="5" fill="#78008F" stroke="#17140D" strokeWidth="1.8" />
        <line x1="6" y1="20" x2="114" y2="20" stroke="#17140D" strokeWidth="2.2" strokeLinecap="round" />
        <circle cx="80" cy="20" r="5" fill="#12B3A4" stroke="#17140D" strokeWidth="1.8" />
      </svg>
    ),
  },
  {
    num: '03',
    title: 'Machine Learning',
    description:
      'Selected models analyse traffic patterns, generate forecasts, estimate accident-related outcomes and identify unusual observations.',
    icon: BrainCircuit,
    chipColor: 'teal' as const,
    cardBg: 'bg-[#DAF5F2]',
    badgeBg: 'bg-[#12B3A4] text-[#17140D]',
    motif: (
      <svg viewBox="0 0 120 28" fill="none" aria-hidden="true" className="h-6 w-24">
        <path d="M4 22 L28 14 L52 18 L76 6 L100 10 L116 4" stroke="#17140D" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round" />
        <circle cx="76" cy="6" r="4.5" fill="#FF5B57" stroke="#17140D" strokeWidth="1.6" />
        <circle cx="116" cy="4" r="4" fill="#6B5BE6" stroke="#17140D" strokeWidth="1.6" />
      </svg>
    ),
  },
  {
    num: '04',
    title: 'Knowledge Retrieval',
    description:
      'Relevant safety guidelines, technical information and research passages are retrieved with their supporting source information.',
    icon: FileSearch,
    chipColor: 'sky' as const,
    cardBg: 'bg-[#DCEFFF]',
    badgeBg: 'bg-[#3AA0FF] text-[#17140D]',
    motif: (
      <svg viewBox="0 0 120 28" fill="none" aria-hidden="true" className="h-6 w-24">
        <circle cx="20" cy="14" r="7" fill="#FFFFFF" stroke="#17140D" strokeWidth="1.8" />
        <line x1="27" y1="14" x2="54" y2="14" stroke="#6B5BE6" strokeWidth="2" strokeDasharray="3 3" />
        <rect x="54" y="5" width="28" height="18" rx="4" fill="#FFFFFF" stroke="#17140D" strokeWidth="1.8" />
        <rect x="88" y="8" width="28" height="12" rx="6" fill="#6B5BE6" stroke="#17140D" strokeWidth="1.6" />
      </svg>
    ),
  },
  {
    num: '05',
    title: 'Intelligent Interpretation',
    description:
      'The LLM coordinates the appropriate analytical tools and generates structured explanations based on returned predictions and retrieved evidence.',
    icon: MessageSquareText,
    chipColor: 'coral' as const,
    cardBg: 'bg-[#FFE4E3]',
    badgeBg: 'bg-[#FF5B57] text-white',
    motif: (
      <svg viewBox="0 0 120 28" fill="none" aria-hidden="true" className="h-6 w-24">
        <rect x="4" y="4" width="66" height="20" rx="10" fill="#FFFFFF" stroke="#17140D" strokeWidth="1.8" />
        <line x1="16" y1="14" x2="56" y2="14" stroke="#17140D" strokeWidth="2" strokeLinecap="round" />
        <rect x="78" y="7" width="38" height="14" rx="7" fill="#78008F" stroke="#17140D" strokeWidth="1.6" />
      </svg>
    ),
  },
] as const;

const SUMMARY_CHAIN = [
  { label: 'Transportation Data', bg: 'bg-[#F4E0F8]' },
  { label: 'ML', bg: 'bg-[#DAF5F2]' },
  { label: 'RAG', bg: 'bg-[#DCEFFF]' },
  { label: 'LLM', bg: 'bg-[#EBE8FC]' },
  { label: 'Decision Support', bg: 'bg-[#FFC531]' },
] as const;

export default function HowItWorksSection() {
  return (
    <section
      id="how-it-works"
      aria-label="How ROADGUARD works"
      className="border-y-[2.5px] border-[#17140D] bg-[#FBF7EE] py-16"
    >
      <div className="mx-auto w-full max-w-[1360px] px-5 sm:px-8">
        {/* Heading */}
        <div className="mb-10 max-w-2xl space-y-3">
          <EyebrowLabel color="purple">HOW ROADGUARD WORKS</EyebrowLabel>
          <h2 className="rg-font-display text-3xl font-extrabold leading-[1.12] tracking-tight text-[#17140D] sm:text-4xl">
            From raw road data to meaningful intelligence.
          </h2>
          <p className="text-[0.98rem] leading-relaxed text-[#524B40]">
            ROADGUARD connects transportation data processing, Machine Learning, knowledge retrieval
            and AI-based interpretation through a structured workflow.
          </p>
        </div>

        {/* 5-Step Route Workflow (Horizontal on desktop, Vertical timeline on mobile) */}
        <div className="relative">
          {/* Desktop horizontal dotted route connector behind cards */}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute left-8 right-8 top-[58px] hidden border-t-[3px] border-dashed border-[#78008F]/60 lg:block"
          />

          <div className="relative z-10 flex flex-col gap-4 lg:grid lg:grid-cols-5 lg:gap-4">
            {WORKFLOW_STEPS.map((step, idx) => {
              const Icon = step.icon;
              const isLast = idx === WORKFLOW_STEPS.length - 1;
              return (
                <div key={step.num} className="relative flex flex-col">
                  <article
                    className={`flex h-full flex-col rounded-[20px] border-[2.5px] border-[#17140D] p-5 shadow-[4px_4px_0_0_#17140D] transition-[transform,box-shadow] duration-150 hover:-translate-y-0.5 hover:shadow-[5px_5px_0_0_#17140D] ${step.cardBg}`}
                  >
                    {/* Step Number + Icon Chip */}
                    <div className="mb-4 flex items-center justify-between gap-2">
                      <span
                        className={`rg-font-display inline-flex h-10 min-w-10 items-center justify-center rounded-[12px] border-2 border-[#17140D] px-2 text-base font-extrabold shadow-[2px_2px_0_0_#17140D] ${step.badgeBg}`}
                      >
                        {step.num}
                      </span>
                      <IconChip color={step.chipColor} size="sm">
                        <Icon size={17} />
                      </IconChip>
                    </div>

                    <h3 className="rg-font-display text-base font-extrabold leading-snug text-[#17140D]">
                      {step.title}
                    </h3>
                    <p className="mt-2 text-[0.83rem] leading-relaxed text-[#2E2920]">
                      {step.description}
                    </p>

                    <div className="mt-auto pt-4">{step.motif}</div>
                  </article>

                  {/* Directional Connector (Desktop right arrow) */}
                  {!isLast ? (
                    <span
                      aria-hidden="true"
                      className="hidden h-7 w-7 items-center justify-center rounded-full border-2 border-[#17140D] bg-white text-[#78008F] shadow-[2px_2px_0_0_#17140D] lg:absolute lg:-right-[18px] lg:top-[44px] lg:z-20 lg:flex"
                    >
                      <ArrowRight size={14} strokeWidth={2.75} />
                    </span>
                  ) : null}

                  {/* Directional Connector (Mobile down arrow) */}
                  {!isLast ? (
                    <div aria-hidden="true" className="mt-3 flex items-center justify-center lg:hidden">
                      <span className="inline-flex h-7 w-7 items-center justify-center rounded-full border-2 border-[#17140D] bg-white text-[#78008F] shadow-[2px_2px_0_0_#17140D]">
                        <ArrowDown size={14} strokeWidth={2.75} />
                      </span>
                    </div>
                  ) : null}
                </div>
              );
            })}
          </div>
        </div>

        {/* Compact Secondary Pipeline Diagram */}
        <div className="mt-10 rounded-[18px] border-[2.5px] border-[#17140D] bg-white p-5 shadow-[4px_4px_0_0_#17140D]">
          <div className="flex flex-wrap items-center justify-center gap-2.5">
            {SUMMARY_CHAIN.map((node, idx) => (
              <div key={node.label} className="inline-flex items-center gap-2.5">
                <span
                  className={`rg-font-display rounded-full border-2 border-[#17140D] px-4 py-1.5 text-xs font-extrabold text-[#17140D] shadow-[2px_2px_0_0_#17140D] sm:text-sm ${node.bg}`}
                >
                  {node.label}
                </span>
                {idx < SUMMARY_CHAIN.length - 1 ? (
                  <ArrowRight size={16} className="text-[#78008F]" strokeWidth={2.5} aria-hidden="true" />
                ) : null}
              </div>
            ))}
          </div>
          <p className="mx-auto mt-3.5 max-w-[74ch] text-center text-xs leading-relaxed text-[#524B40]">
            ROADGUARD is <strong className="font-semibold text-[#17140D]">modular</strong>: not
            every tool executes sequentially for every query. Direct knowledge lookups use RAG
            alone, forecasting calls the ML engine directly, and multi-source questions coordinate
            only the tools required.
          </p>
        </div>
      </div>
    </section>
  );
}
