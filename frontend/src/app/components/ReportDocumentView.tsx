'use client';

import { Download } from 'lucide-react';
import { partitionCitations } from '../../lib/aiPresentation';
import { formatShortUtcTime } from '../../lib/trafficSeries';
import type { ReportGenerateData } from '../../types/roadguard';
import { AlertBanner, Button, StatusBadge } from '../../components/ui';

function downloadTextFile(filename: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function renderKeyValueObject(value: unknown): string {
  if (value === null || value === undefined) return 'Unavailable';
  if (typeof value === 'string') return value;
  try {
    return JSON.stringify(value, null, 2);
  } catch {
    return String(value);
  }
}

export default function ReportDocumentView({ data }: { data: ReportGenerateData }) {
  const { report, markdown, validation } = data;
  const { validCitations, invalidCitations } = partitionCitations(report.citations);
  const sections = report.sections ?? {};

  return (
    <article className="rounded-2xl border border-[var(--rg-border-default)] bg-white p-6 text-xs text-[var(--rg-charcoal)] shadow-sm space-y-5">
      {/* Document Header */}
      <header className="border-b border-[var(--rg-border-default)] pb-4 space-y-2.5">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <div className="text-[11px] font-bold uppercase tracking-[0.08em] text-[var(--rg-coral)]">
              {String(report.report_type).replaceAll('_', ' ')} Report
            </div>
            <h3 className="mt-1 text-lg font-bold text-[var(--rg-charcoal)]">{report.title}</h3>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <StatusBadge tone={validation.valid ? 'ready' : 'degraded'} dot>
              Validation: {validation.valid ? 'PASSED' : 'WARNINGS'}
            </StatusBadge>
            <Button
              variant="outline"
              size="sm"
              onClick={() =>
                downloadTextFile(
                  `${report.report_type}_${report.report_id.slice(0, 8)}.json`,
                  JSON.stringify(report, null, 2),
                  'application/json',
                )
              }
            >
              <Download size={12} aria-hidden="true" />
              <span>JSON</span>
            </Button>
            {markdown ? (
              <Button
                variant="outline"
                size="sm"
                onClick={() =>
                  downloadTextFile(
                    `${report.report_type}_${report.report_id.slice(0, 8)}.md`,
                    markdown,
                    'text/markdown',
                  )
                }
              >
                <Download size={12} aria-hidden="true" />
                <span>Markdown</span>
              </Button>
            ) : null}
          </div>
        </div>

        <dl className="grid gap-x-6 gap-y-1 text-[11px] text-[var(--rg-ink-muted)] sm:grid-cols-2 lg:grid-cols-3">
          <div>
            <dt className="inline font-semibold text-[var(--rg-charcoal)]">Report ID:</dt>{' '}
            <dd className="inline font-mono">{report.report_id}</dd>
          </div>
          <div>
            <dt className="inline font-semibold text-[var(--rg-charcoal)]">Generated:</dt>{' '}
            <dd className="inline">{formatShortUtcTime(report.generated_at_utc)}</dd>
          </div>
          <div>
            <dt className="inline font-semibold text-[var(--rg-charcoal)]">Model Version:</dt>{' '}
            <dd className="inline font-mono">
              {report.model_name ?? 'N/A'} ({report.model_version ?? 'N/A'})
            </dd>
          </div>
          <div>
            <dt className="inline font-semibold text-[var(--rg-charcoal)]">Prediction ID:</dt>{' '}
            <dd className="inline font-mono">{report.prediction_identifier ?? 'None'}</dd>
          </div>
        </dl>
      </header>

      {/* Validation Warnings */}
      {validation.issues && validation.issues.length > 0 ? (
        <AlertBanner
          tone={validation.valid ? 'warning' : 'error'}
          title="Report Traceability Checks"
          message={validation.issues.map((iss) => `[${iss.code}] ${iss.message}`).join(' · ')}
        />
      ) : null}

      {/* Clean Editorial Document Body */}
      <div className="space-y-4">
        {sections.overview ? (
          <section className="space-y-1">
            <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--rg-ink-muted)]">
              Executive Overview
            </h4>
            <p className="text-[13px] leading-relaxed text-[var(--rg-charcoal)]">{sections.overview}</p>
          </section>
        ) : null}

        {sections.road_or_segment_details ? (
          <section className="border-t border-[var(--rg-border-subtle)] pt-3 space-y-1">
            <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--rg-ink-muted)]">
              Road &amp; Sensor Context
            </h4>
            <pre className="overflow-x-auto whitespace-pre-wrap rounded-lg bg-[var(--rg-cream-elevated)] p-3 font-mono text-[11px] text-[var(--rg-charcoal)]">
              {renderKeyValueObject(sections.road_or_segment_details)}
            </pre>
          </section>
        ) : null}

        {sections.prediction_results ? (
          <section className="border-t border-[var(--rg-border-subtle)] pt-3 space-y-1">
            <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--rg-ink-muted)]">
              Supporting Model Output
            </h4>
            <pre className="overflow-x-auto whitespace-pre-wrap rounded-lg bg-[var(--rg-cream-elevated)] p-3 font-mono text-[11px] text-[var(--rg-charcoal)]">
              {renderKeyValueObject(sections.prediction_results)}
            </pre>
          </section>
        ) : null}

        {sections.risk_indicators ? (
          <section className="border-t border-[var(--rg-border-subtle)] pt-3 space-y-1">
            <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--rg-ink-muted)]">
              Risk &amp; Status Indicators
            </h4>
            <pre className="overflow-x-auto whitespace-pre-wrap rounded-lg bg-[var(--rg-cream-elevated)] p-3 font-mono text-[11px] text-[var(--rg-charcoal)]">
              {renderKeyValueObject(sections.risk_indicators)}
            </pre>
          </section>
        ) : null}

        {sections.model_explanation ? (
          <section className="border-t border-[var(--rg-border-subtle)] pt-3 space-y-1">
            <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--rg-ink-muted)]">
              Feature Attributions
            </h4>
            <pre className="overflow-x-auto whitespace-pre-wrap rounded-lg bg-[var(--rg-cream-elevated)] p-3 font-mono text-[11px] text-[var(--rg-charcoal)]">
              {renderKeyValueObject(sections.model_explanation)}
            </pre>
          </section>
        ) : null}

        {sections.supporting_knowledge ? (
          <section className="border-t border-[var(--rg-border-subtle)] pt-3 space-y-1">
            <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--rg-ink-muted)]">
              Retrieved Knowledge Context
            </h4>
            <div className="max-h-48 overflow-y-auto whitespace-pre-wrap text-[12px] leading-relaxed text-[var(--rg-charcoal)]">
              {sections.supporting_knowledge}
            </div>
          </section>
        ) : null}

        <section className="border-t border-[var(--rg-border-subtle)] pt-3 space-y-1.5">
          <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--rg-ink-muted)]">
            Verified Citations ({validCitations.length})
          </h4>
          {validCitations.length === 0 ? (
            <p className="text-xs text-[var(--rg-ink-muted)]">
              No external document citations attached to this report domain.
            </p>
          ) : (
            <ul className="space-y-1 text-xs text-[var(--rg-ink-muted)]">
              {validCitations.map((c) => (
                <li key={`${c.citation_number}-${c.formatted_reference}`}>
                  <span className="font-mono font-bold text-[var(--rg-coral)]">[{c.citation_number}]</span>{' '}
                  <strong className="text-[var(--rg-charcoal)]">{c.title}</strong> · {c.source}
                  {c.page ? ` · p.${c.page}` : ''}
                </li>
              ))}
            </ul>
          )}
          {invalidCitations.length > 0 ? (
            <AlertBanner
              tone="warning"
              message={`${invalidCitations.length} invalid citation reference(s) excluded due to incomplete metadata.`}
            />
          ) : null}
        </section>

        {sections.limitations && sections.limitations.length > 0 ? (
          <section className="border-t border-[var(--rg-border-subtle)] pt-3 space-y-1">
            <h4 className="text-xs font-bold uppercase tracking-wider text-[var(--rg-ink-muted)]">
              Limitations &amp; Scope Boundaries
            </h4>
            <ul className="list-disc space-y-1 pl-4 text-xs text-[var(--rg-ink-muted)]">
              {sections.limitations.map((lim, i) => (
                <li key={i}>{lim}</li>
              ))}
            </ul>
          </section>
        ) : null}

        {markdown ? (
          <details className="border-t border-[var(--rg-border-subtle)] pt-3">
            <summary className="cursor-pointer font-bold text-[var(--rg-charcoal)] hover:text-[var(--rg-coral)]">
              View Raw Markdown Source
            </summary>
            <pre className="mt-2 max-h-72 overflow-y-auto whitespace-pre-wrap rounded-lg border border-[var(--rg-border-default)] bg-[var(--rg-cream-elevated)] p-3 font-mono text-[11px] text-[var(--rg-charcoal)]">
              {markdown}
            </pre>
          </details>
        ) : null}
      </div>
    </article>
  );
}
