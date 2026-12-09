/**
 * Epistemic evidence classification & citation integrity helpers for ROADGUARD AI Assistant.
 * Separates Observed Data, Model Predictions, Model Explanations, Retrieved Knowledge, and Hypothetical Suggestions
 * without fabricating source metadata or hiding invalid citations.
 */

import type { AIChatData, CitationItem } from '../types/roadguard';

export type EvidenceKind =
  | 'observed'
  | 'prediction'
  | 'explanation'
  | 'knowledge'
  | 'hypothetical';

export interface StructuredEvidenceBlock {
  id: string;
  kind: EvidenceKind;
  label: string;
  title: string;
  summary: string;
  meta?: string;
}

export interface CitationAuditResult {
  validCitations: CitationItem[];
  invalidCitations: CitationItem[];
}

export function partitionCitations(citations?: CitationItem[] | null): CitationAuditResult {
  if (!Array.isArray(citations) || citations.length === 0) {
    return { validCitations: [], invalidCitations: [] };
  }

  const validCitations: CitationItem[] = [];
  const invalidCitations: CitationItem[] = [];

  for (const item of citations) {
    const hasTitle = typeof item.title === 'string' && item.title.trim().length > 0;
    const hasSource = typeof item.source === 'string' && item.source.trim().length > 0;
    const validNum =
      typeof item.citation_number === 'number' &&
      Number.isInteger(item.citation_number) &&
      item.citation_number > 0;
    const validPage =
      item.page === undefined ||
      item.page === null ||
      (typeof item.page === 'number' && Number.isInteger(item.page) && item.page > 0);

    if (hasTitle && hasSource && validNum && validPage) {
      validCitations.push(item);
    } else {
      invalidCitations.push(item);
    }
  }

  return { validCitations, invalidCitations };
}

function asObj(val: unknown): Record<string, unknown> | null {
  return val && typeof val === 'object' && !Array.isArray(val)
    ? (val as Record<string, unknown>)
    : null;
}

export function extractStructuredEvidence(chat: AIChatData): StructuredEvidenceBlock[] {
  const blocks: StructuredEvidenceBlock[] = [];

  const toolOutputs = Array.isArray(chat.tool_outputs) ? chat.tool_outputs : [];
  toolOutputs.forEach((raw, idx) => {
    const item = asObj(raw);
    if (!item) return;

    const toolName = String(item.tool_name ?? item.tool ?? `tool_${idx}`);
    const status = String(item.status ?? '');
    const data = asObj(item.data) ?? item;

    if (status && status !== 'OK') {
      return;
    }

    if (toolName.includes('explain') || toolName.includes('explan') || asObj(data.explanation) !== null) {
      const exp = asObj(data.explanation) ?? data;
      const drivers = Array.isArray(exp.top_drivers) ? exp.top_drivers.length : 0;
      blocks.push({
        id: `exp-${idx}`,
        kind: 'explanation',
        label: 'Model Explanation',
        title: `Local Attribution (${String(exp.model_name ?? 'SHAP')})`,
        summary: `${drivers} ranked feature contribution(s) computed (non-causal).`,
        meta: exp.model_version ? `Version: ${String(exp.model_version)}` : undefined,
      });
    } else if (
      toolName.includes('forecast') ||
      toolName.includes('accident_risk') ||
      data.predicted_value !== undefined ||
      data.relative_risk_score !== undefined
    ) {
      const val =
        data.predicted_value !== undefined
          ? `${String(data.predicted_value)} ${String(data.target_unit ?? '')}`.trim()
          : data.relative_risk_score !== undefined
            ? `${(Number(data.relative_risk_score) * 100).toFixed(1)} / 100 (${String(data.risk_category ?? 'uncalibrated')})`
            : 'Inference output attached';
      blocks.push({
        id: `pred-${idx}`,
        kind: 'prediction',
        label: 'Model Prediction',
        title: String(data.model_name ?? toolName.replaceAll('_', ' ')),
        summary: val,
        meta: data.calibration_status
          ? `Calibration: ${String(data.calibration_status)}`
          : data.model_version
            ? `Version: ${String(data.model_version)}`
            : undefined,
      });
    } else if (toolName.includes('history') || toolName.includes('historical') || toolName.includes('road')) {
      const count = data.count ?? (Array.isArray(data.records) ? data.records.length : undefined);
      blocks.push({
        id: `obs-${idx}`,
        kind: 'observed',
        label: 'Observed Data',
        title: toolName.replaceAll('_', ' '),
        summary:
          count !== undefined
            ? `${String(count)} stored record(s) retrieved from backend database.`
            : 'Historical observation payload returned.',
        meta: data.dataset_id ? `Dataset: ${String(data.dataset_id)}` : undefined,
      });
    }
  });

  const anom = asObj(chat.anomaly_output);
  if (anom) {
    const ev = asObj(anom.event) ?? anom;
    blocks.push({
      id: 'anom-output',
      kind: 'prediction',
      label: 'Model Prediction (Anomaly)',
      title: `Unsupervised Detection · Sensor ${String(ev.sensor_id ?? 'N/A')}`,
      summary: `Status: ${String(ev.detection_status ?? 'UNKNOWN')} (is_confirmed_incident = false)`,
      meta:
        ev.anomaly_score !== null && ev.anomaly_score !== undefined
          ? `Score: ${Number(ev.anomaly_score).toFixed(4)}`
          : undefined,
    });
  }

  const { validCitations } = partitionCitations(chat.citations);
  if (validCitations.length > 0) {
    blocks.push({
      id: 'rag-knowledge',
      kind: 'knowledge',
      label: 'Retrieved Knowledge',
      title: `${validCitations.length} Cited Source Passage(s)`,
      summary: validCitations
        .slice(0, 3)
        .map((c) => `${c.title}${c.page ? ` (p.${c.page})` : ''}`)
        .join(' · '),
    });
  }

  const scenario = asObj(chat.scenario_result);
  if (scenario) {
    blocks.push({
      id: 'scenario-hypothetical',
      kind: 'hypothetical',
      label: 'Hypothetical Suggestion',
      title: 'Counterfactual Simulation',
      summary: `Hypothetical model comparison (${String(scenario.metric_name ?? 'metric')} delta: ${String(scenario.absolute_difference ?? 'N/A')}).`,
      meta: 'Hypothetical only — not a guaranteed real-world outcome',
    });
  }

  return blocks;
}
