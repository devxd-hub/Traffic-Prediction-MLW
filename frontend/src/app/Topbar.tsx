'use client';

import { Suspense, useState } from 'react';
import Link from 'next/link';
import { usePathname, useSearchParams } from 'next/navigation';
import { ChevronRight, KeyRound, LogOut, Menu, ShieldCheck } from 'lucide-react';
import {
  clearAuthToken,
  loginUser,
  logoutUser,
  registerUser,
} from '../lib/api';
import type { UserPublic } from '../types/roadguard';
import {
  AlertBanner,
  Button,
  Dialog,
  FormField,
  Input,
  StatusBadge,
  toneFromStatus,
} from '../components/ui';

function resolveRouteTitle(
  pathname: string,
  view: string | null,
  panel: string | null,
  tab: string | null,
): string {
  if (pathname.startsWith('/traffic')) return 'Traffic Intelligence';
  if (pathname.startsWith('/risk')) {
    if (view === 'anomalies') return 'Anomaly Detection';
    if (view === 'geo') return 'Hotspot Analysis';
    if (view === 'explain') return 'Explainable AI';
    return 'Accident Risk';
  }
  if (pathname.startsWith('/assistant')) {
    return panel === 'knowledge' ? 'Safety Knowledge' : 'AI Assistant';
  }
  if (pathname.startsWith('/scenarios')) {
    return tab === 'scenarios' ? 'Scenario Simulation' : 'Reports & Scenarios';
  }
  return 'Overview';
}

function BreadcrumbTrail() {
  const pathname = usePathname();
  const searchParams = useSearchParams();
  const title = resolveRouteTitle(
    pathname,
    searchParams.get('view'),
    searchParams.get('panel'),
    searchParams.get('tab'),
  );

  return (
    <nav aria-label="Breadcrumb" className="crumb">
      <Link href="/" className="hidden sm:inline font-semibold hover:text-[var(--rg-purple)]">
        ROADGUARD
      </Link>
      <ChevronRight size={14} className="hidden sm:inline shrink-0 text-[var(--rg-ink-subtle)]" aria-hidden="true" />
      <strong>{title}</strong>
    </nav>
  );
}

function QuickTopLinks() {
  const pathname = usePathname();
  const items = [
    { href: '/traffic', label: 'Traffic', active: pathname.startsWith('/traffic') },
    { href: '/risk', label: 'Risk & SHAP', active: pathname.startsWith('/risk') },
    { href: '/assistant', label: 'AI & RAG', active: pathname.startsWith('/assistant') },
    { href: '/scenarios?tab=reports', label: 'Reports', active: pathname.startsWith('/scenarios') },
  ];

  return (
    <div className="hidden xl:flex items-center gap-1.5 mr-1">
      {items.map((item) => (
        <Link
          key={item.href}
          href={item.href}
          aria-current={item.active ? 'page' : undefined}
          className={`rg-nav-link !px-2.5 !py-1.5 text-xs ${
            item.active
              ? '!border-[#17140D] !bg-[#FFC531] text-[#17140D] shadow-[2px_2px_0_0_#17140D]'
              : ''
          }`}
        >
          {item.label}
        </Link>
      ))}
    </div>
  );
}

export default function Topbar({
  currentUser,
  onUserChange,
  backendStatus,
  onOpenMobileNav,
}: {
  currentUser: UserPublic | null;
  onUserChange: (u: UserPublic | null) => void;
  backendStatus?: string;
  onOpenMobileNav?: () => void;
}) {
  const statusLabel = backendStatus ?? 'CONNECTING';
  const statusTone = toneFromStatus(statusLabel);

  const [modalOpen, setModalOpen] = useState(false);
  const [mode, setMode] = useState<'login' | 'register'>('login');
  const [email, setEmail] = useState('');
  const [fullName, setFullName] = useState('');
  const [password, setPassword] = useState('');
  const [busy, setBusy] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setAuthError(null);
    try {
      if (mode === 'register') {
        await registerUser({ email, full_name: fullName, password });
      }
      const tokRes = await loginUser({ email, password });
      onUserChange(tokRes.data?.user ?? null);
      setModalOpen(false);
      setPassword('');
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : 'Authentication failed.');
    } finally {
      setBusy(false);
    }
  }

  async function handleLogout() {
    setBusy(true);
    try {
      await logoutUser();
    } catch {
      clearAuthToken();
    } finally {
      onUserChange(null);
      setBusy(false);
    }
  }

  return (
    <>
      <header className="topbar">
        <div className="flex items-center gap-3 min-w-0">
          {onOpenMobileNav ? (
            <button
              type="button"
              onClick={onOpenMobileNav}
              aria-label="Open navigation menu"
              className="rg-btn rg-btn-outline rg-btn-sm inline-flex lg:hidden !px-2.5"
            >
              <Menu size={17} aria-hidden="true" />
            </button>
          ) : null}

          <Suspense
            fallback={
              <nav aria-label="Breadcrumb" className="crumb">
                <strong>ROADGUARD</strong>
              </nav>
            }
          >
            <BreadcrumbTrail />
          </Suspense>
        </div>

        <div className="top-actions">
          <Suspense fallback={null}>
            <QuickTopLinks />
          </Suspense>
          <StatusBadge tone={statusTone} dot className="hidden sm:inline-flex">
            {statusLabel}
          </StatusBadge>

          {currentUser ? (
            <div className="flex items-center gap-2">
              <StatusBadge tone="charcoal">
                <ShieldCheck size={13} className="text-[var(--rg-coral)]" aria-hidden="true" />
                <span>
                  {currentUser.full_name} ({currentUser.role})
                </span>
              </StatusBadge>
              <Button
                variant="outline"
                size="sm"
                onClick={handleLogout}
                disabled={busy}
                aria-label="Sign out"
                title="Sign out"
              >
                <LogOut size={14} aria-hidden="true" />
                <span className="hidden sm:inline">Sign Out</span>
              </Button>
            </div>
          ) : (
            <Button
              variant="secondary"
              size="sm"
              onClick={() => {
                setAuthError(null);
                setModalOpen(true);
              }}
            >
              <KeyRound size={14} aria-hidden="true" />
              <span>Sign In</span>
            </Button>
          )}
        </div>
      </header>

      <Dialog
        open={modalOpen}
        onClose={() => setModalOpen(false)}
        title={mode === 'login' ? 'Sign In to ROADGUARD' : 'Create Operator Account'}
        subtitle="JWT Bearer authentication for protected workspace actions."
      >
        <form onSubmit={handleSubmit} className="space-y-3.5 text-xs">
          {mode === 'register' ? (
            <FormField label="Full Name" htmlFor="auth-full-name">
              <Input
                id="auth-full-name"
                required
                minLength={2}
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
                placeholder="Traffic Operations Analyst"
              />
            </FormField>
          ) : null}

          <FormField label="Email" htmlFor="auth-email">
            <Input
              id="auth-email"
              required
              type="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="analyst@roadguard.local"
            />
          </FormField>

          <FormField
            label="Password"
            htmlFor="auth-password"
            hint={mode === 'register' ? 'Minimum 10 characters with letter and digit/symbol.' : undefined}
          >
            <Input
              id="auth-password"
              required
              type="password"
              minLength={mode === 'register' ? 10 : 1}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="••••••••••••"
            />
          </FormField>

          {authError ? <AlertBanner tone="error" title="Authentication error" message={authError} /> : null}

          <div className="flex flex-wrap items-center justify-between gap-3 pt-2">
            <button
              type="button"
              onClick={() => {
                setAuthError(null);
                setMode(mode === 'login' ? 'register' : 'login');
              }}
              className="text-xs font-semibold text-[var(--rg-charcoal)] underline decoration-[var(--rg-coral)] underline-offset-4 hover:text-[var(--rg-coral)]"
            >
              {mode === 'login' ? 'Create a new account' : 'Already registered? Sign in'}
            </button>
            <Button type="submit" variant="primary" disabled={busy}>
              {busy ? 'Authenticating...' : mode === 'login' ? 'Sign In' : 'Register & Sign In'}
            </Button>
          </div>
        </form>
      </Dialog>
    </>
  );
}
