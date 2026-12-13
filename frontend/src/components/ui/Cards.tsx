import type { ReactNode } from 'react';
import { StatusBadge, type StatusTone } from './StatusBadge';

export type CardTone = 'white' | 'charcoal' | 'cream' | 'purple' | 'violet' | 'teal' | 'mustard' | 'sky';
export type AccentColor = 'purple' | 'violet' | 'teal' | 'coral' | 'mustard' | 'sky';

const CARD_TONE_CLASS: Record<CardTone, string> = {
  white: 'panel',
  charcoal: 'panel panel-charcoal',
  cream: 'rg-card-cream',
  purple: 'rg-card-purple',
  violet: 'rg-card-violet',
  teal: 'rg-card-teal',
  mustard: 'rg-card-mustard',
  sky: 'rg-card-sky',
};

const EYEBROW_CLASS: Record<AccentColor, string> = {
  purple: 'rg-eyebrow rg-eyebrow-purple',
  violet: 'rg-eyebrow rg-eyebrow-violet',
  teal: 'rg-eyebrow rg-eyebrow-teal',
  coral: 'rg-eyebrow rg-eyebrow-coral',
  mustard: 'rg-eyebrow',
  sky: 'rg-eyebrow rg-eyebrow-sky',
};

const ICON_CHIP_CLASS: Record<AccentColor, string> = {
  purple: 'rg-icon-chip rg-icon-chip-purple',
  violet: 'rg-icon-chip rg-icon-chip-violet',
  teal: 'rg-icon-chip rg-icon-chip-teal',
  coral: 'rg-icon-chip rg-icon-chip-coral',
  mustard: 'rg-icon-chip rg-icon-chip-mustard',
  sky: 'rg-icon-chip rg-icon-chip-sky',
};

export function EyebrowLabel({
  color = 'mustard',
  children,
  className = '',
}: {
  color?: AccentColor;
  children: ReactNode;
  className?: string;
}) {
  return <div className={`${EYEBROW_CLASS[color]} ${className}`.trim()}>{children}</div>;
}

export function IconChip({
  color = 'mustard',
  size = 'md',
  children,
  className = '',
}: {
  color?: AccentColor;
  size?: 'sm' | 'md';
  children: ReactNode;
  className?: string;
}) {
  return (
    <span
      aria-hidden="true"
      className={`${ICON_CHIP_CLASS[color]} ${size === 'sm' ? 'rg-icon-chip-sm' : ''} ${className}`.trim()}
    >
      {children}
    </span>
  );
}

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
      className={`${CARD_TONE_CLASS[tone]} ${interactive ? 'rg-card-interactive' : ''} ${className}`.trim()}
    >
      {children}
    </section>
  );
}

export function SectionHeading({
  title,
  subtitle,
  eyebrow,
  eyebrowColor = 'mustard',
  actions,
  className = '',
}: {
  title: string;
  subtitle?: string;
  eyebrow?: string;
  eyebrowColor?: AccentColor;
  actions?: ReactNode;
  className?: string;
}) {
  return (
    <div className={`page-heading ${className}`.trim()}>
      <div className="min-w-0">
        {eyebrow ? (
          <div className="mb-2">
            <EyebrowLabel color={eyebrowColor}>{eyebrow}</EyebrowLabel>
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
  accentColor,
}: {
  title: string;
  value: string;
  foot: string;
  icon: ReactNode;
  trend?: string;
  trendTone?: StatusTone;
  tone?: CardTone;
  accentCoral?: boolean;
  accentColor?: AccentColor;
}) {
  const resolvedChip: AccentColor = accentColor ?? (accentCoral ? 'coral' : tone === 'charcoal' ? 'purple' : 'mustard');
  const isDark = tone === 'charcoal' || tone === 'purple' || tone === 'violet';

  return (
    <DataCard tone={tone} interactive className="flex h-full flex-col justify-between">
      <div>
        <div className="metric-top">
          <div
            className={`text-xs font-bold tracking-tight ${
              isDark ? 'text-[#F5EFE2]' : 'text-[var(--rg-ink-muted)]'
            }`}
          >
            {title}
          </div>
          <IconChip color={resolvedChip} size="sm">
            {icon}
          </IconChip>
        </div>
        <div className="metric-value rg-font-display rg-tabular">{value}</div>
      </div>
      <div className="metric-foot">
        {trend ? <StatusBadge tone={trendTone}>{trend}</StatusBadge> : null}
        <span>{foot}</span>
      </div>
    </DataCard>
  );
}

export function FeatureCard({
  icon,
  color = 'purple',
  title,
  description,
  badge,
  action,
  className = '',
}: {
  icon: ReactNode;
  color?: AccentColor;
  title: string;
  description: string;
  badge?: ReactNode;
  action?: ReactNode;
  className?: string;
}) {
  return (
    <article className={`rg-feature-card ${className}`.trim()}>
      <div className="flex items-start justify-between gap-3">
        <IconChip color={color}>{icon}</IconChip>
        {badge ? <div>{badge}</div> : null}
      </div>
      <h3 className="rg-font-display text-lg font-bold leading-snug text-[var(--rg-ink)]">{title}</h3>
      <p className="text-sm leading-relaxed text-[var(--rg-ink-muted)]">{description}</p>
      {action ? <div className="mt-auto pt-2">{action}</div> : null}
    </article>
  );
}

export function CtaSection({
  eyebrow,
  title,
  description,
  actions,
  decoration,
  className = '',
}: {
  eyebrow?: string;
  title: string;
  description?: string;
  actions?: ReactNode;
  decoration?: ReactNode;
  className?: string;
}) {
  return (
    <section className={`rg-cta-section ${className}`.trim()}>
      {decoration}
      <div className="relative z-10 min-w-0 max-w-xl space-y-2">
        {eyebrow ? <EyebrowLabel color="mustard">{eyebrow}</EyebrowLabel> : null}
        <h2 className="rg-font-display text-2xl font-extrabold leading-tight tracking-tight text-white">
          {title}
        </h2>
        {description ? <p className="text-sm leading-relaxed text-[#F4E0F8]">{description}</p> : null}
      </div>
      {actions ? <div className="relative z-10 flex flex-wrap items-center gap-3 shrink-0">{actions}</div> : null}
    </section>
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
