import type { ReactNode } from 'react';

export type StatusTone =
  | 'ready'
  | 'degraded'
  | 'coral'
  | 'hypothetical'
  | 'charcoal'
  | 'neutral'
  | 'purple'
  | 'violet'
  | 'teal'
  | 'mustard'
  | 'sky';

export function toneFromStatus(raw?: string | null): StatusTone {
  const s = (raw ?? '').toUpperCase();
  if (s === 'READY' || s === 'HEALTHY' || s === 'OK' || s === 'PASSED' || s === 'NORMAL' || s === 'ONLINE') {
    return 'ready';
  }
  if (
    s === 'UNAVAILABLE' ||
    s === 'OFFLINE' ||
    s === 'ERROR' ||
    s === 'FAILED' ||
    s === 'STATISTICAL_ANOMALY' ||
    s === 'POSSIBLE_TRAFFIC_DISRUPTION'
  ) {
    return 'coral';
  }
  if (s === 'HYPOTHETICAL' || s === 'HIGH') {
    return 'hypothetical';
  }
  if (
    s === 'DEGRADED' ||
    s === 'CONNECTING' ||
    s === 'CHECKING' ||
    s === 'CONFIGURED_NOT_CONNECTED' ||
    s === 'WARNINGS' ||
    s === 'MODERATE'
  ) {
    return 'degraded';
  }
  return 'neutral';
}

const TONE_CLASS: Record<StatusTone, string> = {
  ready: 'rg-badge-ready',
  degraded: 'rg-badge-degraded',
  coral: 'rg-badge-coral',
  hypothetical: 'rg-badge-hypothetical',
  charcoal: 'rg-badge-charcoal',
  neutral: '',
  purple: 'rg-badge-purple',
  violet: 'rg-badge-violet',
  teal: 'rg-badge-teal',
  mustard: 'rg-badge-mustard',
  sky: 'rg-badge-sky',
};

const DOT_COLOR: Record<StatusTone, string> = {
  ready: 'var(--rg-teal)',
  degraded: 'var(--rg-mustard)',
  coral: 'var(--rg-alert-coral)',
  hypothetical: 'var(--rg-violet)',
  charcoal: '#FFFFFF',
  neutral: 'var(--rg-ink-muted)',
  purple: 'var(--rg-purple)',
  violet: 'var(--rg-violet)',
  teal: 'var(--rg-teal)',
  mustard: 'var(--rg-mustard)',
  sky: 'var(--rg-sky)',
};

export function StatusBadge({
  tone = 'neutral',
  dot = false,
  children,
  className = '',
  title,
}: {
  tone?: StatusTone;
  dot?: boolean;
  children: ReactNode;
  className?: string;
  title?: string;
}) {
  return (
    <span className={`rg-badge ${TONE_CLASS[tone]} ${className}`.trim()} title={title}>
      {dot ? (
        <span
          aria-hidden="true"
          className="inline-block h-2 w-2 shrink-0 rounded-full border border-[#17140D]"
          style={{ backgroundColor: DOT_COLOR[tone] }}
        />
      ) : null}
      <span>{children}</span>
    </span>
  );
}
