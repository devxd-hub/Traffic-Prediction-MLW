import type { ReactNode } from 'react';
import { StatusBadge, type StatusTone } from './StatusBadge';

export type CardTone = 'white' | 'charcoal' | 'cream';

const CARD_TONE_CLASS: Record<CardTone, string> = {
  white: 'panel',
  charcoal: 'panel panel-charcoal',
  cream: 'rg-card-cream',
};

export function DataCard({
  tone = 'white',
  interactive = false,
  className = '',
  children,
}: {
  tone?: CardTone;
  interactive?: boolean;
  className?: string;
  children: ReactNode;
}) {
  return (
    <section
      className={`${CARD_TONE_CLASS[tone]} ${interactive && tone === 'white' ? 'rg-card-interactive' : ''} ${className}`.trim()}
    >
      {children}
    </section>
  );
}

export function SectionHeading({
  title,
  subtitle,
  eyebrow,
  actions,
  className = '',
}: {
  title: string;
  subtitle?: string;
  eyebrow?: string;
  actions?: ReactNode;
  className?: string;
}) {
  return (
    <div className={`page-heading ${className}`.trim()}>
      <div className="min-w-0">
        {eyebrow ? (
          <div className="mb-1.5 text-[11px] font-bold uppercase tracking-[0.08em] text-[var(--rg-coral)]">
            {eyebrow}
          </div>
        ) : null}
        <h1>{title}</h1>
        {subtitle ? <p>{subtitle}</p> : null}
      </div>
      {actions ? <div className="flex flex-wrap items-center gap-2 shrink-0">{actions}</div> : null}
    </div>
  );
}

export function MetricCard({
  title,
  value,
  foot,
  icon,
  trend,
  trendTone = 'neutral',
  tone = 'white',
  accentCoral = false,
}: {
  title: string;
  value: string;
  foot: string;
  icon: ReactNode;
  trend?: string;
  trendTone?: StatusTone;
  tone?: CardTone;
  accentCoral?: boolean;
}) {
  return (
    <DataCard tone={tone}>
      <div className="metric-top">
        <div
          className={`text-xs font-semibold ${
            tone === 'charcoal' ? 'text-[#DDD5C7]' : 'text-[var(--rg-ink-muted)]'
          }`}
        >
          {title}
        </div>
        <div className={`metric-icon ${accentCoral ? 'coral' : ''}`} aria-hidden="true">
          {icon}
        </div>
      </div>
      <div className="metric-value">{value}</div>
      <div className="metric-foot">
        {trend ? <StatusBadge tone={trendTone}>{trend}</StatusBadge> : null}
        <span>{foot}</span>
      </div>
    </DataCard>
  );
}

export function ChartContainer({
  title,
  subtitle,
  headerRight,
  footer,
  tone = 'white',
  children,
}: {
  title: string;
  subtitle?: string;
  headerRight?: ReactNode;
  footer?: ReactNode;
  tone?: CardTone;
  children: ReactNode;
}) {
  return (
    <DataCard tone={tone}>
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="panel-title">{title}</div>
          {subtitle ? <div className="panel-subtitle">{subtitle}</div> : null}
        </div>
        {headerRight ? <div className="shrink-0">{headerRight}</div> : null}
      </div>
      <div className="mt-3">{children}</div>
      {footer ? <div className="footer-note">{footer}</div> : null}
    </DataCard>
  );
}
