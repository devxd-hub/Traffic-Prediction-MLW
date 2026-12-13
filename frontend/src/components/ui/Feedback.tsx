'use client';

import type { ReactNode } from 'react';
import { AlertCircle, AlertTriangle, CheckCircle2, Info, Inbox } from 'lucide-react';

export type AlertBannerTone = 'info' | 'warning' | 'error' | 'success';

const BANNER_STYLES: Record<
  AlertBannerTone,
  { container: string; title: string; iconColor: string }
> = {
  info: {
    container: 'border-[var(--rg-border-default)] bg-[var(--rg-cream-elevated)] text-[var(--rg-charcoal)]',
    title: 'text-[var(--rg-charcoal)]',
    iconColor: 'text-[var(--rg-charcoal)]',
  },
  warning: {
    container: 'border-[var(--rg-status-degraded-border)] bg-[var(--rg-status-degraded-bg)] text-[var(--rg-status-degraded-fg)]',
    title: 'text-[var(--rg-status-degraded-fg)]',
    iconColor: 'text-[#B45309]',
  },
  error: {
    container: 'border-[var(--rg-coral-border)] bg-[var(--rg-coral-tint)] text-[var(--rg-status-error-fg)]',
    title: 'text-[var(--rg-status-error-fg)]',
    iconColor: 'text-[var(--rg-coral)]',
  },
  success: {
    container: 'border-[var(--rg-status-ready-border)] bg-[var(--rg-status-ready-bg)] text-[var(--rg-status-ready-fg)]',
    title: 'text-[var(--rg-status-ready-fg)]',
    iconColor: 'text-[#15803D]',
  },
};

export function AlertBanner({
  tone = 'info',
  title,
  message,
  code,
  action,
}: {
  tone?: AlertBannerTone;
  title?: string;
  message: string;
  code?: string | null;
  action?: ReactNode;
}) {
  const s = BANNER_STYLES[tone];
  const Icon =
    tone === 'error'
      ? AlertCircle
      : tone === 'warning'
        ? AlertTriangle
        : tone === 'success'
          ? CheckCircle2
          : Info;

  return (
    <div
      role={tone === 'error' ? 'alert' : 'status'}
      className={`rounded-[14px] border-2 px-4 py-3 text-xs shadow-[2px_2px_0_0_#17140D] ${s.container}`}
    >
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-start gap-2.5 min-w-0">
          <Icon size={16} className={`mt-0.5 shrink-0 ${s.iconColor}`} aria-hidden="true" />
          <div className="min-w-0">
            {title ? (
              <div className={`font-semibold ${s.title}`}>
                {title}
                {code ? (
                  <span className="ml-1.5 font-mono text-[11px] opacity-80">[{code}]</span>
                ) : null}
              </div>
            ) : null}
            <p className={`${title ? 'mt-0.5' : ''} leading-relaxed`}>{message}</p>
          </div>
        </div>
        {action ? <div className="shrink-0">{action}</div> : null}
      </div>
    </div>
  );
}

export function LoadingSkeleton({
  rows = 3,
  compact = false,
  className = '',
}: {
  rows?: number;
  compact?: boolean;
  className?: string;
}) {
  return (
    <div
      role="status"
      aria-live="polite"
      aria-label="Loading content"
      className={`space-y-2.5 ${className}`.trim()}
    >
      {Array.from({ length: rows }).map((_, idx) => (
        <div
          key={idx}
          className={`rg-skeleton ${compact ? 'h-4' : idx === 0 ? 'h-6 w-2/3' : 'h-4 w-full'}`}
          style={{ width: idx === rows - 1 && rows > 1 ? '75%' : undefined }}
        />
      ))}
    </div>
  );
}

export function LoadingState({
  message = 'Fetching data from ROADGUARD API...',
}: {
  message?: string;
}) {
  return (
    <div
      role="status"
      aria-live="polite"
      className="rounded-[14px] border-2 border-[var(--rg-border-default)] bg-[var(--rg-cream-elevated)] px-4 py-3.5 text-xs text-[var(--rg-ink-muted)] shadow-[2px_2px_0_0_#17140D]"
    >
      <div className="flex items-center justify-between gap-3">
        <span className="font-medium text-[var(--rg-charcoal)]">{message}</span>
        <span className="inline-block h-2.5 w-2.5 rounded-full border border-[var(--rg-ink)] bg-[var(--rg-purple)]" aria-hidden="true" />
      </div>
      <div className="mt-2.5 space-y-2">
        <div className="rg-skeleton h-2.5 w-full" />
        <div className="rg-skeleton h-2.5 w-3/4" />
      </div>
    </div>
  );
}

export function ErrorState({
  title = 'Request failed',
  message,
  code,
  action,
}: {
  title?: string;
  message: string;
  code?: string | null;
  action?: ReactNode;
}) {
  const isUnavailable = code === 'SERVICE_UNAVAILABLE' || code === 'BACKEND_UNREACHABLE';
  return (
    <AlertBanner
      tone={isUnavailable ? 'warning' : 'error'}
      title={title}
      message={message}
      code={code}
      action={action}
    />
  );
}

export function EmptyState({
  title = 'No records available',
  message,
  notes,
  action,
}: {
  title?: string;
  message: string;
  notes?: string[];
  action?: ReactNode;
}) {
  return (
    <div className="rounded-[14px] border-2 border-[var(--rg-border-default)] bg-[var(--rg-cream-elevated)] px-4 py-4 text-xs text-[var(--rg-charcoal)] shadow-[2px_2px_0_0_#17140D]">
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-start gap-2.5">
          <Inbox size={16} className="mt-0.5 shrink-0 text-[var(--rg-ink-muted)]" aria-hidden="true" />
          <div>
            <div className="font-semibold text-[var(--rg-charcoal)]">{title}</div>
            <p className="mt-1 text-[var(--rg-ink-muted)] leading-relaxed">{message}</p>
            {notes && notes.length > 0 ? (
              <ul className="mt-2 list-disc space-y-1 pl-4 text-[11px] text-[var(--rg-ink-muted)]">
                {notes.map((n, idx) => (
                  <li key={idx}>{n}</li>
                ))}
              </ul>
            ) : null}
          </div>
        </div>
        {action ? <div className="shrink-0">{action}</div> : null}
      </div>
    </div>
  );
}
