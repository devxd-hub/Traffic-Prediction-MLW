'use client';

import { useEffect, useState } from 'react';
import Link from 'next/link';
import { ArrowRight, Menu, X } from 'lucide-react';
import { RoadguardLogoMark } from './RoadguardLogoMark';

const NAV_LINKS = [
  { href: '#overview', label: 'Overview' },
  { href: '#intelligence', label: 'Intelligence' },
  { href: '#how-it-works', label: 'How It Works' },
  { href: '#safety-knowledge', label: 'Safety Knowledge' },
] as const;

export default function LandingNav() {
  const [mobileOpen, setMobileOpen] = useState(false);

  useEffect(() => {
    if (!mobileOpen) return;
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === 'Escape') setMobileOpen(false);
    }
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [mobileOpen]);

  return (
    <header className="sticky top-0 z-40 border-b-[2.5px] border-[#17140D] bg-[#FBF7EE]">
      <div className="mx-auto flex h-[74px] w-full max-w-[1360px] items-center justify-between gap-4 px-5 sm:px-8">
        {/* LEFT: Brand */}
        <Link href="#overview" className="flex items-center gap-3 focus-visible:outline-[#6B5BE6]">
          <RoadguardLogoMark />
          <div className="leading-tight">
            <span className="rg-font-display block text-[1.05rem] font-extrabold tracking-[0.04em] text-[#17140D]">
              ROADGUARD
            </span>
            <span className="block text-[0.72rem] font-semibold text-[#524B40]">
              Traffic Intelligence
            </span>
          </div>
        </Link>

        {/* CENTRE: Desktop nav links */}
        <nav
          aria-label="Landing navigation"
          className="hidden items-center gap-1 lg:flex"
        >
          {NAV_LINKS.map((item) => (
            <a
              key={item.href}
              href={item.href}
              className="rg-nav-link whitespace-nowrap px-3.5 py-2 text-[0.86rem]"
            >
              {item.label}
            </a>
          ))}
        </nav>

        {/* RIGHT: Primary CTA + Mobile toggle */}
        <div className="flex items-center gap-2.5">
          <Link href="/" className="rg-btn rg-btn-teal rg-btn-sm hidden !rounded-full sm:inline-flex">
            <span>Open Dashboard</span>
            <ArrowRight size={15} aria-hidden="true" />
          </Link>
          <button
            type="button"
            onClick={() => setMobileOpen((prev) => !prev)}
            aria-label={mobileOpen ? 'Close navigation menu' : 'Open navigation menu'}
            aria-expanded={mobileOpen}
            aria-controls="landing-mobile-nav"
            className="rg-btn rg-btn-outline rg-btn-sm inline-flex lg:hidden !px-2.5"
          >
            {mobileOpen ? <X size={18} aria-hidden="true" /> : <Menu size={18} aria-hidden="true" />}
          </button>
        </div>
      </div>

      {/* Mobile Dropdown Navigation */}
      {mobileOpen ? (
        <nav
          id="landing-mobile-nav"
          aria-label="Mobile landing navigation"
          className="border-t-2 border-[#17140D] bg-[#F5EFE2] px-5 py-4 lg:hidden"
        >
          <div className="flex flex-col gap-2">
            {NAV_LINKS.map((item) => (
              <a
                key={item.href}
                href={item.href}
                onClick={() => setMobileOpen(false)}
                className="rg-nav-link w-full border-[#17140D] bg-white shadow-[2px_2px_0_0_#17140D]"
              >
                {item.label}
              </a>
            ))}
            <Link
              href="/"
              onClick={() => setMobileOpen(false)}
              className="rg-btn rg-btn-primary mt-2 w-full"
            >
              <span>Open Dashboard</span>
              <ArrowRight size={16} aria-hidden="true" />
            </Link>
          </div>
        </nav>
      ) : null}
    </header>
  );
}
