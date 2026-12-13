import Link from 'next/link';
import { RoadguardLogoMark } from './RoadguardLogoMark';

const FOOTER_NAV = [
  { label: 'Overview', href: '#overview' },
  { label: 'ML Intelligence', href: '/traffic' },
  { label: 'Knowledge Engine', href: '/assistant' },
  { label: 'How It Works', href: '#how-it-works' },
  { label: 'Dashboard', href: '/' },
] as const;

const PROJECT_PILLARS = [
  { label: 'Machine Learning', dot: 'bg-[#12B3A4]', href: '/traffic' },
  { label: 'Retrieval-Augmented Generation', dot: 'bg-[#3AA0FF]', href: '/assistant' },
  { label: 'Large Language Models', dot: 'bg-[#FF5B57]', href: '/scenarios' },
] as const;

export default function LandingFooter() {
  return (
    <footer className="border-t-[3px] border-[#17140D] bg-[#17140D] text-[#F5EFE2]">
      <div className="mx-auto w-full max-w-[1360px] px-5 py-14 sm:px-8">
        <div className="grid gap-10 md:grid-cols-2 lg:grid-cols-4">
          {/* Column 1: Brand */}
          <div className="space-y-4">
            <Link href="#overview" className="inline-flex items-center gap-3">
              <RoadguardLogoMark />
              <span className="rg-font-display text-lg font-extrabold tracking-[0.05em] text-white">
                ROADGUARD
              </span>
            </Link>
            <p className="max-w-xs text-sm leading-relaxed text-[#CFC6B7]">
              Road Safety and Traffic Intelligence.
            </p>
          </div>

          {/* Column 2: Navigation */}
          <div>
            <h3 className="rg-font-display mb-4 text-xs font-bold uppercase tracking-[0.08em] text-[#FFC531]">
              Navigation
            </h3>
            <ul className="space-y-2.5 text-sm">
              {FOOTER_NAV.map((item) => (
                <li key={item.label}>
                  {item.href.startsWith('#') ? (
                    <a
                      href={item.href}
                      className="font-medium text-[#E3DBCD] transition-colors hover:text-[#FFC531]"
                    >
                      {item.label}
                    </a>
                  ) : (
                    <Link
                      href={item.href}
                      className="font-medium text-[#E3DBCD] transition-colors hover:text-[#FFC531]"
                    >
                      {item.label}
                    </Link>
                  )}
                </li>
              ))}
            </ul>
          </div>

          {/* Column 3: Project Information */}
          <div>
            <h3 className="rg-font-display mb-4 text-xs font-bold uppercase tracking-[0.08em] text-[#12B3A4]">
              Project Architecture
            </h3>
            <ul className="space-y-2.5 text-sm">
              {PROJECT_PILLARS.map((pillar) => (
                <li key={pillar.label}>
                  <Link
                    href={pillar.href}
                    className="inline-flex items-center gap-2.5 font-medium text-[#E3DBCD] transition-colors hover:text-white"
                  >
                    <span
                      aria-hidden="true"
                      className={`h-2.5 w-2.5 shrink-0 rounded-full border border-white/40 ${pillar.dot}`}
                    />
                    <span>{pillar.label}</span>
                  </Link>
                </li>
              ))}
            </ul>
          </div>

          {/* Column 4: Institutional Attribution */}
          <div>
            <h3 className="rg-font-display mb-4 text-xs font-bold uppercase tracking-[0.08em] text-[#C896FF]">
              Academic Institution
            </h3>
            <div className="space-y-2 text-sm leading-relaxed text-[#E3DBCD]">
              <p className="font-semibold text-white">
                Siksha &apos;O&apos; Anusandhan (Deemed to be University), Bhubaneswar
              </p>
              <p className="text-[#CFC6B7]">
                Institute of Technical Education &amp; Research
              </p>
            </div>
          </div>
        </div>

        {/* Bottom Bar */}
        <div className="mt-12 flex flex-wrap items-center justify-between gap-4 border-t border-[#2E2920] pt-6 text-xs text-[#A99F90]">
          <span>ROADGUARD · AI-Driven Traffic &amp; Road Safety Decision Support</span>
          <span>Machine Learning · RAG · LLM</span>
        </div>
      </div>
    </footer>
  );
}
