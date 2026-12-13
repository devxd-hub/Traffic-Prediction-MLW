import Link from 'next/link';
import { ArrowRight } from 'lucide-react';
import { MemphisSceneBackdrop } from '../../../components/ui';
import HeroRoadVisual from './HeroRoadVisual';

const PILLAR_BADGES = [
  { code: 'ML', label: 'Machine Learning', bg: 'bg-[#FF5B57]', text: 'text-white' },
  { code: 'AI', label: 'Anomaly & Risk', bg: 'bg-[#12B3A4]', text: 'text-[#17140D]' },
  { code: 'KG', label: 'Safety Knowledge', bg: 'bg-[#6B5BE6]', text: 'text-white' },
  { code: 'GS', label: 'Spatial & SHAP', bg: 'bg-[#FFC531]', text: 'text-[#17140D]' },
] as const;

export default function LandingHero() {
  return (
    <section
      id="overview"
      className="relative overflow-hidden border-b-[3px] border-[#17140D] bg-[#F5EFE2]"
      style={{
        backgroundImage: 'radial-gradient(rgba(23, 20, 13, 0.065) 1px, transparent 1px)',
        backgroundSize: '26px 26px',
      }}
    >
      {/* 9 Self-Contained Animated Memphis Confetti Shapes (low z-index, pointer-events-none, overflow-hidden) */}
      <MemphisSceneBackdrop variant="hero" />

      {/* Asymmetrical Two-Column Hero */}
      <div className="relative z-10 mx-auto grid w-full max-w-[1360px] items-center gap-10 px-5 py-14 sm:px-8 md:grid-cols-[1.06fr_0.94fr] md:gap-8 lg:gap-14 lg:py-20">
        {/* LEFT COLUMN: Copy & Candy CTAs */}
        <div className="min-w-0 space-y-6">
          {/* Violet Eyebrow Pill with Mustard Dot */}
          <div className="inline-flex items-center gap-2.5 rounded-full border-[3px] border-[#17140D] bg-[#6B5BE6] px-4 py-1.5 text-xs font-extrabold uppercase tracking-[0.07em] text-white shadow-[4px_4px_0_0_#17140D]">
            <span
              aria-hidden="true"
              className="h-2.5 w-2.5 shrink-0 rounded-full border border-[#17140D] bg-[#FFC531]"
            />
            <span>AI-Powered Traffic Intelligence</span>
          </div>

          <h1 className="rg-font-display text-[2.45rem] font-extrabold leading-[0.98] tracking-[-0.035em] text-[#17140D] sm:text-[3.4rem] lg:text-[4.3rem]">
            Understand what{' '}
            <span className="relative z-0 inline-block whitespace-nowrap px-1.5">
              <span
                aria-hidden="true"
                className="absolute -inset-x-1 bottom-1 top-3 -z-10 -rotate-[1.5deg] rounded-[6px] bg-[#FFC531]"
              />
              traffic
            </span>{' '}
            will do next, and{' '}
            <span className="relative z-0 inline-block whitespace-nowrap px-1.5">
              <span
                aria-hidden="true"
                className="absolute -inset-x-1 bottom-1 top-3 -z-10 rotate-[1deg] rounded-[6px] bg-[#12B3A4]"
              />
              why.
            </span>
          </h1>

          <p className="max-w-[54ch] text-[1.02rem] leading-[1.6] text-[#524B40] sm:text-[1.12rem]">
            ROADGUARD brings traffic observations, accident records, weather intelligence and road
            infrastructure data together to forecast corridor flow, flag unusual conditions and
            support safer road decisions.
          </p>

          {/* Dual Candy CTA Row */}
          <div className="flex flex-wrap items-center gap-4 pt-1">
            <Link href="/traffic" className="rg-btn rg-btn-coral rg-btn-hero">
              <span>Explore Intelligence</span>
              <ArrowRight size={18} aria-hidden="true" />
            </Link>
            <Link href="/" className="rg-btn rg-btn-outline rg-btn-hero">
              <span>View Dashboard</span>
            </Link>
          </div>

          {/* Grounded Architecture Trust Strip (Zero fake user counts or customer logos) */}
          <div className="flex flex-wrap items-center gap-4 pt-2">
            <div className="flex -space-x-2.5" aria-hidden="true">
              {PILLAR_BADGES.map((b) => (
                <span
                  key={b.code}
                  title={b.label}
                  className={`rg-font-display inline-flex h-9 w-9 items-center justify-center rounded-full border-[2.5px] border-[#17140D] text-[0.72rem] font-extrabold shadow-[2px_2px_0_0_#17140D] ${b.bg} ${b.text}`}
                >
                  {b.code}
                </span>
              ))}
            </div>
            <div className="text-[0.82rem] leading-snug text-[#524B40]">
              <div className="font-bold text-[#17140D]">
                Predictive Analytics · Safety Knowledge · Explainable AI
              </div>
              <div>Built on sensor telemetry, statutory safety manuals and SHAP attribution.</div>
            </div>
          </div>
        </div>

        {/* RIGHT COLUMN: Tilted Browser-Chrome Memphis Product Card */}
        <div className="min-w-0">
          <HeroRoadVisual />
        </div>
      </div>
    </section>
  );
}
