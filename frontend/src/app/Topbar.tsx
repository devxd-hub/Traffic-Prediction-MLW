'use client';

import { useState } from 'react';
import { usePathname } from 'next/navigation';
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

const ROUTE_TITLES: Record<string, string> = {
  '/': 'Overview',
  '/traffic': 'Traffic & Spatial Map',
  '/risk': 'Risk & Anomalies',
  '/assistant': 'AI & Knowledge',
  '/scenarios': 'Scenarios & Reports',
};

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
  const pathname = usePathname();
  const title = ROUTE_TITLES[pathname] ?? 'Overview';
  const statusLabel = backendStatus ?? 'CHECKING';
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
              className="inline-flex md:hidden items-center justify-center rounded-lg border border-[var(--rg-border-default)] bg-white p-2 text-[var(--rg-charcoal)] hover:bg-[var(--rg-cream-elevated)]"
            >
              <Menu size={17} aria-hidden="true" />
            </button>
          ) : null}

          <nav aria-label="Breadcrumb" className="crumb">
            <span className="hidden sm:inline">ROADGUARD</span>
            <ChevronRight size={14} className="hidden sm:inline shrink-0 text-[var(--rg-ink-subtle)]" aria-hidden="true" />
            <strong>{title}</strong>
          </nav>
        </div>

        <div className="top-actions">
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
