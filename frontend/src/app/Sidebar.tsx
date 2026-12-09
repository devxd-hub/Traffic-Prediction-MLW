'use client';

import { useEffect } from 'react';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import {
  Activity,
  BotMessageSquare,
  FileBarChart2,
  LayoutDashboard,
  ShieldAlert,
  X,
} from 'lucide-react';
import { StatusBadge, toneFromStatus } from '../components/ui';

export const ROADGUARD_NAV_ITEMS = [
  { href: '/', label: 'Overview', icon: LayoutDashboard },
  { href: '/traffic', label: 'Traffic', icon: Activity },
  { href: '/risk', label: 'Risk & Anomalies', icon: ShieldAlert },
  { href: '/assistant', label: 'AI & Knowledge', icon: BotMessageSquare },
  { href: '/scenarios', label: 'Scenarios & Reports', icon: FileBarChart2 },
] as const;

function SidebarBody({
  backendStatus,
  onNavigate,
}: {
  backendStatus?: string;
  onNavigate?: () => void;
}) {
  const pathname = usePathname();
  const statusLabel = backendStatus ?? 'CHECKING';
  const tone = toneFromStatus(statusLabel);

  return (
    <>
      <div className="brand">
        <span className="brand-mark" aria-hidden="true">
          R
        </span>
        <div>
          <strong>ROADGUARD</strong>
          <small>Traffic &amp; Safety Intelligence</small>
        </div>
      </div>

      <div className="nav-section-label">WORKSPACE</div>
      <nav aria-label="Primary navigation">
        {ROADGUARD_NAV_ITEMS.map(({ href, label, icon: Icon }) => {
          const active = href === '/' ? pathname === '/' : pathname.startsWith(href);
          return (
            <Link
              key={href}
              href={href}
              onClick={onNavigate}
              aria-current={active ? 'page' : undefined}
              className={`nav-item ${active ? 'active' : ''}`}
            >
              <Icon size={17} aria-hidden="true" />
              <span>{label}</span>
              {active ? <span className="nav-active-bar" aria-hidden="true" /> : null}
            </Link>
          );
        })}
      </nav>

      <div className="sidebar-bottom">
        <div className="flex items-center justify-between gap-2">
          <span className="font-semibold text-[#F5EFE4]">API v1</span>
          <StatusBadge tone={tone} dot>
            {statusLabel}
          </StatusBadge>
        </div>
        <small>
          {statusLabel === 'HEALTHY'
            ? 'Live backend telemetry connected'
            : statusLabel === 'OFFLINE'
              ? 'Backend unreachable on port 8000'
              : 'Verifying backend services'}
        </small>
      </div>
    </>
  );
}

export default function Sidebar({
  backendStatus,
  mobileOpen = false,
  onCloseMobile,
}: {
  backendStatus?: string;
  mobileOpen?: boolean;
  onCloseMobile?: () => void;
}) {
  useEffect(() => {
    if (!mobileOpen || !onCloseMobile) return;
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === 'Escape') onCloseMobile?.();
    }
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [mobileOpen, onCloseMobile]);

  return (
    <>
      {/* Desktop & Laptop Sticky Rail */}
      <aside className="sidebar desktop-only" aria-label="Workspace navigation">
        <SidebarBody backendStatus={backendStatus} />
      </aside>

      {/* Mobile & Tablet Slide-over Drawer */}
      {mobileOpen ? (
        <div
          className="fixed inset-0 z-50 flex md:hidden bg-black/50"
          role="dialog"
          aria-modal="true"
          aria-label="Mobile navigation"
          onClick={(e) => {
            if (e.target === e.currentTarget) onCloseMobile?.();
          }}
        >
          <aside className="sidebar relative w-64 max-w-[82vw] flex flex-col">
            <button
              type="button"
              onClick={onCloseMobile}
              aria-label="Close navigation menu"
              className="absolute right-3 top-4 rounded-lg border border-[#3E3E3E] bg-[#2B2B2B] p-1.5 text-white hover:bg-[#3A3A3A]"
            >
              <X size={16} />
            </button>
            <SidebarBody backendStatus={backendStatus} onNavigate={onCloseMobile} />
          </aside>
        </div>
      ) : null}
    </>
  );
}
