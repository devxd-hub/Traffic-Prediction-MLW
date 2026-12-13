import Link from 'next/link';
import { ArrowRight, LayoutDashboard } from 'lucide-react';
import { MemphisSceneBackdrop } from '../../../components/ui';
import { RoadguardLogoMark } from './RoadguardLogoMark';

export default function LandingCtaSection() {
  return (
    <section
      id="safety-knowledge"
      aria-label="Explore ROADGUARD"
      className="mx-auto w-full max-w-[1360px] px-5 py-16 sm:px-8"
    >
      <div className="relative overflow-hidden rounded-[22px] border-[3px] border-[#17140D] bg-[#78008F] p-8 text-white shadow-[7px_7px_0_0_#17140D] sm:p-12">
        {/* Animated Memphis Geometric Decorations */}
        <MemphisSceneBackdrop variant="cta" />

        <div className="relative z-10 flex flex-col items-start justify-between gap-8 lg:flex-row lg:items-center">
          <div className="max-w-2xl space-y-4">
            <div className="inline-flex items-center gap-3">
              <RoadguardLogoMark />
              <span className="rg-eyebrow">ROADGUARD PLATFORM</span>
            </div>

            <h2 className="rg-font-display text-3xl font-extrabold leading-[1.08] tracking-[-0.025em] text-white sm:text-4xl lg:text-[2.65rem]">
              Make road intelligence easier to understand.
            </h2>

            <p className="max-w-[56ch] text-[0.98rem] leading-relaxed text-[#F4E0F8]">
              Bring traffic patterns, accident information and road safety knowledge together with
              ROADGUARD.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3.5 shrink-0">
            <Link href="/traffic" className="rg-btn rg-btn-mustard">
              <span>Explore ROADGUARD</span>
              <ArrowRight size={17} aria-hidden="true" />
            </Link>
            <Link href="/" className="rg-btn rg-btn-outline">
              <LayoutDashboard size={17} aria-hidden="true" />
              <span>Open Dashboard</span>
            </Link>
          </div>
        </div>
      </div>
    </section>
  );
}
