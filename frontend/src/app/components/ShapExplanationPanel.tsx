'use client';

import { Sparkles } from 'lucide-react';
import type { ExplanationSummary } from '../../types/roadguard';
import {
  AlertBanner,
  DataCard,
  EmptyState,
  ErrorState,
  IconChip,
  LoadingState,
  StatusBadge,
} from '../../components/ui';

export default function ShapExplanationPanel({
  explanation,
  loading,
  error,
}: {
  explanation: ExplanationSummary | null;
  loading?: boolean;
  error?: string | null;
}) {
  const drivers = explanation?.top_drivers ?? [];
  const maxAbs = Math.max(0.001, ...drivers.map((d) => Math.abs(d.contribution_value)));

  return (
    <DataCard tone="white">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex items-start gap-2.5">
          <IconChip color="purple" size="sm">
            <Sparkles size={15} />
          </IconChip>
          <div>
            <div className="panel-title">Model Explainability (SHAP Attribution)</div>
            <div className="panel-subtitle">
              Local feature sensitivity from RoadguardExplainer — does not establish real-world causality.
            </div>
          </div>
        </div>
        {explanation ? <StatusBadge tone="purple">Non-Causal Attribution</StatusBadge> : null}
      </div>

      <div className="mt-3">
        {loading ? (
          <LoadingState message="Computing local SHAP attributions..." />
        ) : error ? (
          <ErrorState title="Explanation unavailable" message={error} />
        ) : !explanation ? (
          <EmptyState
            title="No explanation computed yet"
            message="Run Explain Risk (SHAP) or Anomaly Detection to inspect ranked feature contributions."
          />
        ) : (
          <div className="space-y-3">
            <div className="flex flex-wrap gap-3 text-xs text-[var(--rg-ink-muted)]">
              <span>
                Domain: <strong className="text-[var(--rg-charcoal)]">{explanation.task_domain}</strong>
              </span>
              <span>
                Model: <strong className="text-[var(--rg-charcoal)]">{explanation.model_name}</strong> ({explanation.model_version})
              </span>
              <span>
                Target: <strong className="text-[var(--rg-charcoal)]">{explanation.target_variable}</strong>
              </span>
            </div>

            <div className="space-y-2">
              {drivers.map((item) => {
                const widthPct = Math.min(100, Math.round((Math.abs(item.contribution_value) / maxAbs) * 100));
                const positivePush = item.contribution_value >= 0;
                return (
                  <div
                    key={`${item.rank}-${item.feature_name}`}
                    className="rounded-[12px] border-2 border-[#17140D] bg-[var(--rg-cream-elevated)] px-3 py-2 text-xs shadow-[2px_2px_0_0_#17140D]"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="font-semibold text-[var(--rg-charcoal)]">
                        #{item.rank} {item.feature_name}{' '}
                        {item.feature_value !== undefined ? (
                          <span className="font-mono text-[11px] font-normal text-[var(--rg-ink-muted)]">
                            = {String(item.feature_value)}
                          </span>
                        ) : null}
                      </span>
                      <span
                        className={`font-mono text-[11px] font-bold ${
                          positivePush ? 'text-[#B91C1C]' : 'text-[#0E6960]'
                        }`}
                      >
                        {item.contribution_value >= 0 ? '+' : ''}
                        {item.contribution_value.toFixed(4)} ({item.contribution_direction})
                      </span>
                    </div>
                    <div className="mt-1.5 h-2 w-full overflow-hidden rounded-full border border-[#17140D] bg-[var(--rg-cream-muted)]">
                      <div
                        className="h-full rounded-full"
                        style={{
                          width: `${Math.max(4, widthPct)}%`,
                          backgroundColor: positivePush ? '#FF5B57' : '#12B3A4',
                        }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>

            {explanation.warnings_and_limitations.length > 0 ? (
              <AlertBanner
                tone="warning"
                title="Model Limitations & Non-Causal Disclaimer"
                message={explanation.warnings_and_limitations.join(' ')}
              />
            ) : null}
          </div>
        )}
      </div>
    </DataCard>
  );
}
