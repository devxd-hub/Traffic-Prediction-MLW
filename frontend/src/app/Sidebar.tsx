'use client';

import { Suspense, useEffect, useState } from 'react';
import Link from 'next/link';
import { usePathname, useSearchParams } from 'next/navigation';
import {
  Activity,
  AlertTriangle,
  BookOpen,
  BotMessageSquare,
  ExternalLink,
  FileBarChart2,
  LayoutDashboard,
  MapPin,
  PanelLeftClose,
  PanelLeftOpen,
  ShieldAlert,
  Sparkles,
  X,
} from 'lucide-react';
import { RoadguardLogoMark } from './components/landing/RoadguardLogoMark';

export interface RoadguardNavItem {
  id: string;
  href: string;
  label: string;
  icon: typeof LayoutDashboard;
  match: (pathname: string, view: string | null, panel: string | null, tab: string | null) => boolean;
}

export const ROADGUARD_NAV_ITEMS: readonly RoadguardNavItem[] = [
  {
    id: 'overview',
    href: '/',
    label: 'Overview',
    icon: LayoutDashboard,
    match: (p) => p === '/',
  },
  {
    id: 'traffic',
    href: '/traffic',
    label: 'Traffic Intelligence',
    icon: Activity,
    match: (p) => p.startsWith('/traffic'),
  },
  {
    id: 'risk',
    href: '/risk?view=risk',
    label: 'Accident Risk',
    icon: ShieldAlert,
    match: (p, view) => p.startsWith('/risk') && (!view || view === 'risk' || view === 'all'),
  },
  {
    id: 'anomalies',
    href: '/risk?view=anomalies',
    label: 'Anomaly Detection',
    icon: AlertTriangle,
    match: (p, view) => p.startsWith('/risk') && view === 'anomalies',
  },
  {
    id: 'hotspots',
    href: '/risk?view=geo',
    label: 'Hotspot Analysis',
    icon: MapPin,
    match: (p, view) => p.startsWith('/risk') && view === 'geo',
  },
  {
    id: 'explain',
    href: '/risk?view=explain',
    label: 'Explainable AI',
    icon: Sparkles,
    match: (p, view) => p.startsWith('/risk') && view === 'explain',
  },
  {
    id: 'knowledge',
    href: '/assistant?panel=knowledge',
    label: 'Safety Knowledge',
    icon: BookOpen,
    match: (p, _v, panel) => p.startsWith('/assistant') && panel === 'knowledge',
  },
  {
    id: 'assistant',
    href: '/assistant?panel=chat',
    label: 'AI Assistant',
    icon: BotMessageSquare,
    match: (p, _v, panel) => p.startsWith('/assistant') && panel !== 'knowledge',
  },
  {
    id: 'reports',
    href: '/scenarios?tab=reports',
    label: 'Reports',
    icon: FileBarChart2,
    match: (p) => p.startsWith('/scenarios'),
  },
] as const;

function SidebarNavLinks({
  collapsed = false,
  onNavigate,
}: {
  collapsed?: boolean;
  onNavigate?: () => void;
}) {
  const pathname = usePathname();
  const searchParams = useSearchParams();
  const view = searchParams.get('view');
  const panel = searchParams.get('panel');
  const tab = searchParams.get('tab');

  return (
    <nav aria-label="Primary navigation">
      {ROADGUARD_NAV_ITEMS.map(({ id, href, label, icon: Icon, match }) => {
        const active = match(pathname, view, panel, tab);
        return (
          <Link
            key={id}
            href={href}
            onClick={onNavigate}
            title={collapsed ? label : undefined}
            aria-label={label}
            aria-current={active ? 'page' : undefined}
            className={`nav-item group relative ${active ? 'active' : ''}`}
          >
            <Icon size={17} aria-hidden="true" className="shrink-0" />
            {!collapsed ? <span className="truncate">{label}</span> : null}
            {!collapsed && active ? <span className="nav-active-bar" aria-hidden="true" /> : null}
            {collapsed && active ? (
              <span
                aria-hidden="true"
                className="absolute right-1.5 top-1.5 h-2 w-2 rounded-full border border-[#17140D] bg-[#78008F]"
              />
            ) : null}
          </Link>
        );
      })}
    </nav>
  );
}

function SidebarNavFallback({ collapsed = false }: { collapsed?: boolean }) {
  return (
    <nav aria-label="Primary navigation">
      {ROADGUARD_NAV_ITEMS.map(({ id, href, label, icon: Icon }) => (
        <Link
          key={id}
          href={href}
          title={collapsed ? label : undefined}
          aria-label={label}
          className="nav-item"
        >
          <Icon size={17} aria-hidden="true" className="shrink-0" />
          {!collapsed ? <span className="truncate">{label}</span> : null}
        </Link>
      ))}
    </nav>
  );
}

function SidebarBody({
  collapsed = false,
  onToggleCollapse,
  onNavigate,
}: {
  collapsed?: boolean;
  onToggleCollapse?: () => void;
  onNavigate?: () => void;
}) {
  return (
    <>
      <div className="flex items-center justify-between gap-2">
        <Link href="/" onClick={onNavigate} className="brand flex-1 min-w-0" title="ROADGUARD Overview">
          <RoadguardLogoMark />
          {!collapsed ? (
            <div className="min-w-0">
              <strong>ROADGUARD</strong>
              <small>Traffic &amp; Safety Intelligence</small>
            </div>
          ) : null}
        </Link>
      </div>

      {!collapsed ? (
        <div className="nav-section-label">WORKSPACE MODULES</div>
      ) : (
        <div className="sr-only">WORKSPACE MODULES</div>
      )}

      <Suspense fallback={<SidebarNavFallback collapsed={collapsed} />}>
        <SidebarNavLinks collapsed={collapsed} onNavigate={onNavigate} />
      </Suspense>

      <div className="sidebar-bottom space-y-2">
        {!collapsed ? (
          <>
            <div className="flex items-center justify-between gap-2">
              <span className="font-semibold text-[#F5EFE2]">ROADGUARD</span>
              <span className="rounded-full border border-[#494135] bg-[#2E2920] px-2 py-0.5 text-[10px] font-bold text-[#FFC531]">
                Workspace
              </span>
            </div>
            <Link
              href="/landing"
              onClick={onNavigate}
              className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-[#CFC6B7] transition-colors hover:text-[#FFC531]"
            >
              <span>Platform Guide</span>
              <ExternalLink size={11} aria-hidden="true" />
            </Link>
          </>
        ) : (
          <Link
            href="/landing"
            onClick={onNavigate}
            title="Platform Guide"
            aria-label="Platform Guide"
            className="mx-auto inline-flex h-8 w-8 items-center justify-center rounded-lg border border-[#494135] bg-[#2E2920] text-[#CFC6B7] transition-colors hover:text-[#FFC531]"
          >
            <ExternalLink size={14} aria-hidden="true" />
          </Link>
        )}

        {onToggleCollapse ? (
          <button
            type="button"
            onClick={onToggleCollapse}
            aria-expanded={!collapsed}
            aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            className={`mt-1 flex w-full items-center gap-2 rounded-[10px] border border-[#494135] bg-[#2E2920] px-2.5 py-2 text-xs font-semibold text-[#E3DBCD] transition-colors hover:border-[#FFC531] hover:text-white ${
              collapsed ? 'justify-center px-0' : 'justify-between'
            }`}
          >
            {!collapsed ? <span>Collapse Menu</span> : null}
            {collapsed ? (
              <PanelLeftOpen size={15} aria-hidden="true" />
            ) : (
              <PanelLeftClose size={15} aria-hidden="true" />
            )}
          </button>
        ) : null}
      </div>
    </>
  );
}

export default function Sidebar({
  mobileOpen = false,
  onCloseMobile,
}: {
  backendStatus?: string;
  mobileOpen?: boolean;
  onCloseMobile?: () => void;
}) {
  const [collapsed, setCollapsed] = useState(false);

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
      {/* Desktop Sticky Rail (Collapsible) */}
      <aside
        className={`sidebar desktop-only ${collapsed ? 'sidebar--collapsed' : ''}`}
        aria-label="Workspace navigation"
      >
        <SidebarBody
          collapsed={collapsed}
          onToggleCollapse={() => setCollapsed((prev) => !prev)}
        />
      </aside>

      {/* Mobile & Tablet Slide-over Drawer */}
      {mobileOpen ? (
        <div
          className="fixed inset-0 z-50 flex lg:hidden bg-black/50"
          role="dialog"
          aria-modal="true"
          aria-label="Mobile navigation"
          onClick={(e) => {
            if (e.target === e.currentTarget) onCloseMobile?.();
          }}
        >
          <aside className="sidebar relative w-64 max-w-[82vw] flex flex-col overflow-y-auto">
            <button
              type="button"
              onClick={onCloseMobile}
              aria-label="Close navigation menu"
              className="absolute right-3 top-4 rounded-lg border border-[#3E3E3E] bg-[#2B2B2B] p-1.5 text-white hover:bg-[#3A3A3A]"
            >
              <X size={16} />
            </button>
            <SidebarBody onNavigate={onCloseMobile} />
          </aside>
        </div>
      ) : null}
    </>
  );
}
