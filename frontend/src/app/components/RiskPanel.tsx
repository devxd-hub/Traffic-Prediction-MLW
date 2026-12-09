'use client';

import { ShieldAlert } from 'lucide-react';
import { formatShortUtcTime } from '../../lib/trafficSeries';
import type { RiskPredictionData } from '../../types/roadguard';
import { DataCard, EmptyState, ErrorState, LoadingState, StatusBadge, type CardTone } from '../../components/ui';

export default function RiskPanel({
  prediction,
  loading,
  error,
  tone = 'charcoal',
}: {
  prediction: RiskPredictionData | null;
  loading?: boolean;
  error?: string | null;
  tone?: CardTone;
}) {
  const validScore =
    prediction && typeof prediction.relative_risk_score === 'number' && Number.isFinite(prediction.relative_risk_score)
      ? prediction.relative_risk_score
      : null;
  const pct = validScore !== null ? Math.min(100, Math.max(0, Math.round(validScore * 100))) : 0;
  const isDark = tone === 'charcoal';
  const calibrated =
    prediction?.calibration_status
      ? !prediction.calibration_status.toUpperCase().includes('NOT_CALIBRATED')
      : false;

  return (
    <DataCard tone={tone}>
      <div className="metric-top">
        <div>
          <div className="panel-title">Relative Accident-Risk Assessment</div>
          <div className="panel-subtitle">
            Scenario-based propensity score — NOT an accident probability
          </div>
        </div>
        <div className="metric-icon coral" aria-hidden="true">
          <ShieldAlert size={17} />
        </div>
      </div>

      <div className="mt-3">
        {loading ? (
          <LoadingState message="Running Group A accident-risk inference..." />
        ) : error ? (
          <ErrorState title="Risk prediction unavailable" message={error} />
        ) : !prediction || validScore === null ? (
          <EmptyState
            title="No active risk score"
            message="Submit the 12 scenario features or select a supplied test record to compute an uncalibrated relative risk score."
          />
        ) : (
          <>
            <div className="risk-score">
              {(validScore * 100).toFixed(1)}
              <span className={`text-lg font-medium ${isDark ? 'text-[#C7BEB0]' : 'text-[var(--rg-ink-muted)]'}`}>
                {' '}
                / 100
              </span>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <StatusBadge tone="coral">{prediction.risk_category}</StatusBadge>
              <StatusBadge tone={calibrated ? 'ready' : 'hypothetical'}>
                {calibrated ? 'Calibrated' : `Uncalibrated (${prediction.calibration_status})`}
              </StatusBadge>
              <StatusBadge tone="neutral">
                {prediction.is_hypothetical ? 'Hypothetical Scenario' : 'Evaluated Input'}
              </StatusBadge>
            </div>

            <div
              className={`my-3.5 h-2 overflow-hidden rounded-full ${isDark ? 'bg-[#363636]' : 'bg-[var(--rg-cream-muted)]'}`}
              role="progressbar"
              aria-valuenow={pct}
              aria-valuemin={0}
              aria-valuemax={100}
              aria-label="Relative risk score bar"
            >
              <span className="block h-full rounded-full bg-[var(--rg-coral)]" style={{ width: `${pct}%` }} />
            </div>

            <dl
              className={`mt-3 grid grid-cols-1 gap-x-4 gap-y-1.5 text-xs sm:grid-cols-2 ${
                isDark ? 'text-[#DDD5C7]' : 'text-[var(--rg-ink-muted)]'
              }`}
            >
              <div>
                <dt className="font-semibold inline">Model:</dt>{' '}
                <dd className="inline font-mono">
                  {prediction.model_name} ({prediction.model_version || 'unknown'})
                </dd>
              </div>
              <div>
                <dt className="font-semibold inline">Threshold / Class:</dt>{' '}
                <dd className="inline font-mono">
                  {prediction.decision_threshold} / class {prediction.predicted_class}
                </dd>
              </div>
              <div>
                <dt className="font-semibold inline">Timestamp:</dt>{' '}
                <dd className="inline">
                  {prediction.prediction_timestamp
                    ? formatShortUtcTime(prediction.prediction_timestamp)
                    : 'Current session run'}
                </dd>
              </div>
              <div>
                <dt className="font-semibold inline">Geographic Info:</dt>{' '}
                <dd className="inline">
                  {prediction.road_or_geographical_identifier || 'None (non-geocoded tabular input)'}
                </dd>
              </div>
            </dl>

            <div
              className={`mt-3 rounded-xl border p-2.5 text-[11px] leading-relaxed ${
                isDark
                  ? 'border-[#3B3B3B] bg-[#292929] text-[#DDD5C7]'
                  : 'border-[var(--rg-border-default)] bg-[var(--rg-cream-elevated)] text-[var(--rg-ink-muted)]'
              }`}
            >
              <strong className={isDark ? 'text-white' : 'text-[var(--rg-charcoal)]'}>
                Model Limitations:
              </strong>{' '}
              Relative propensity derived from the 12-feature scenario dataset. It is not calibrated to real-world crash frequency and never confirms an active accident.
              {prediction.warnings && prediction.warnings.length > 0 ? (
                <span> {prediction.warnings.join(' ')}</span>
              ) : null}
            </div>
          </>
        )}
      </div>
    </DataCard>
  );
}
