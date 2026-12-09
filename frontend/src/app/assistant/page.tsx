'use client';

import { useState } from 'react';
import { BookOpen, FileSearch, RotateCcw, Search, Send } from 'lucide-react';
import AppShell from '../components/AppShell';
import {
  AlertBanner,
  Button,
  DataCard,
  EmptyState,
  ErrorState,
  FormField,
  Input,
  LoadingState,
  SectionHeading,
  Select,
} from '../../components/ui';
import { postAiChat, postKnowledgeSearch } from '../../lib/api';
import {
  extractStructuredEvidence,
  partitionCitations,
  type EvidenceKind,
} from '../../lib/aiPresentation';
import { formatApiErrorMessage } from '../../lib/useAsyncAction';
import type { AIChatData, KnowledgeCategory, KnowledgeSearchData } from '../../types/roadguard';

interface ChatTurn {
  id: string;
  role: 'user' | 'assistant';
  text: string;
  meta?: AIChatData;
}

const EVIDENCE_BORDER: Record<EvidenceKind, string> = {
  observed: 'border-l-[var(--rg-charcoal)] bg-[var(--rg-cream-elevated)]',
  prediction: 'border-l-[#5C5852] bg-[var(--rg-cream-elevated)]',
  explanation: 'border-l-[var(--rg-charcoal)] bg-white',
  knowledge: 'border-l-[#15803D] bg-white',
  hypothetical: 'border-l-[var(--rg-coral)] bg-[#FFF8F6]',
};

export default function AssistantAndKnowledgePage() {
  const [messageInput, setMessageInput] = useState('');
  const [sessionId, setSessionId] = useState<string | null>(null);
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [chatLoading, setChatLoading] = useState(false);
  const [chatError, setChatError] = useState<string | null>(null);
  const [chatErrCode, setChatErrCode] = useState<string | null>(null);

  const [kbQuery, setKbQuery] = useState('Motor Vehicles Act speed limits penalty');
  const [kbCategory, setKbCategory] = useState<string>('');
  const [kbTopK, setKbTopK] = useState<number>(4);
  const [kbResult, setKbResult] = useState<KnowledgeSearchData | null>(null);
  const [kbLoading, setKbLoading] = useState(false);
  const [kbError, setKbError] = useState<string | null>(null);
  const [kbErrCode, setKbErrCode] = useState<string | null>(null);

  async function handleSendChat(e: React.FormEvent) {
    e.preventDefault();
    const clean = messageInput.trim();
    if (!clean || chatLoading) return;

    setChatLoading(true);
    setChatError(null);
    setChatErrCode(null);
    const userTurn: ChatTurn = {
      id: `u_${Date.now()}`,
      role: 'user',
      text: clean,
    };
    setTurns((prev) => [...prev, userTurn]);
    setMessageInput('');

    try {
      const res = await postAiChat({
        message: clean,
        session_id: sessionId,
      });
      if (res.data) {
        setSessionId(res.data.session_id);
        setTurns((prev) => [
          ...prev,
          {
            id: `a_${Date.now()}`,
            role: 'assistant',
            text: res.data!.answer_text,
            meta: res.data!,
          },
        ]);
      }
    } catch (err) {
      const { message, code } = formatApiErrorMessage(err);
      setChatError(message);
      setChatErrCode(code);
    } finally {
      setChatLoading(false);
    }
  }

  async function handleKbSearch(e: React.FormEvent) {
    e.preventDefault();
    if (!kbQuery.trim()) return;
    setKbLoading(true);
    setKbError(null);
    setKbErrCode(null);
    try {
      const res = await postKnowledgeSearch({
        query: kbQuery.trim(),
        top_k: kbTopK,
        category: kbCategory ? (kbCategory as KnowledgeCategory) : null,
      });
      setKbResult(res.data ?? null);
    } catch (err) {
      const { message, code } = formatApiErrorMessage(err);
      setKbResult(null);
      setKbError(message);
      setKbErrCode(code);
    } finally {
      setKbLoading(false);
    }
  }

  return (
    <AppShell>
      <SectionHeading
        eyebrow="Grounded AI Orchestration & Corpus Search"
        title="AI & Knowledge Workspace"
        subtitle="Query ROADGUARD telemetry, ML inferences, and statutory safety literature with explicit separation between measured evidence, model outputs, and retrieved sources."
      />

      <div className="grid gap-5 lg:grid-cols-12">
        {/* Focused Orchestrated Assistant Workspace */}
        <DataCard tone="white" className="lg:col-span-7 flex flex-col justify-between gap-4">
          <div className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--rg-border-subtle)] pb-3">
              <div>
                <div className="panel-title flex items-center gap-2">
                  <FileSearch size={16} className="text-[var(--rg-coral)]" aria-hidden="true" />
                  Grounded Analysis Session
                </div>
                <div className="panel-subtitle">
                  Session: <span className="font-mono">{sessionId ?? 'Not started'}</span>
                  {turns.length > 0 ? ` · ${turns.filter((t) => t.role === 'assistant').length} response(s)` : ''}
                </div>
              </div>
              <Button
                variant="outline"
                size="sm"
                onClick={() => {
                  setSessionId(null);
                  setTurns([]);
                  setChatError(null);
                  setChatErrCode(null);
                }}
              >
                <RotateCcw size={12} aria-hidden="true" />
                <span>Reset Session</span>
              </Button>
            </div>

            <div className="max-h-[540px] space-y-3.5 overflow-y-auto pr-1">
              {turns.length === 0 ? (
                <EmptyState
                  title="Ask a grounded traffic, risk, or safety-policy question"
                  message="Supported queries include forecasting a sensor ('Predict traffic for metr_la sensor 773869 at 15m'), evaluating risk or anomalies, searching MV Act/NHAI/WHO documents, or following up on earlier predictions in the same session."
                />
              ) : (
                turns.map((turn) => {
                  if (turn.role === 'user') {
                    return (
                      <div
                        key={turn.id}
                        className="rounded-xl border border-[var(--rg-border-default)] bg-[var(--rg-cream-elevated)] px-4 py-3 text-xs"
                      >
                        <div className="mb-1 text-[10px] font-bold uppercase tracking-wider text-[var(--rg-ink-muted)]">
                          Operator Query
                        </div>
                        <div className="whitespace-pre-wrap break-words font-medium leading-relaxed text-[var(--rg-charcoal)]">
                          {turn.text}
                        </div>
                      </div>
                    );
                  }

                  const evidence = turn.meta ? extractStructuredEvidence(turn.meta) : [];
                  const { validCitations, invalidCitations } = partitionCitations(turn.meta?.citations);

                  return (
                    <article
                      key={turn.id}
                      className="rounded-xl border border-[var(--rg-border-default)] bg-white p-4 text-xs space-y-3"
                    >
                      <header className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--rg-border-subtle)] pb-2 text-[11px] text-[var(--rg-ink-muted)]">
                        <span className="font-bold text-[var(--rg-charcoal)]">
                          ROADGUARD Analysis ({turn.meta?.model_name ?? 'AI'})
                        </span>
                        {turn.meta ? (
                          <span className="font-mono">
                            intent={turn.meta.intent} ({turn.meta.intent_confidence.toFixed(2)})
                            {turn.meta.is_follow_up ? ' · follow-up' : ''}
                          </span>
                        ) : null}
                      </header>

                      {/* Epistemic Evidence Cards: Observed vs Prediction vs Explanation vs Knowledge vs Hypothetical */}
                      {evidence.length > 0 ? (
                        <div className="grid gap-2 sm:grid-cols-2">
                          {evidence.map((ev) => (
                            <div
                              key={ev.id}
                              className={`rounded-lg border border-[var(--rg-border-subtle)] border-l-[3px] px-3 py-2 ${EVIDENCE_BORDER[ev.kind]}`}
                            >
                              <div className="text-[10px] font-bold uppercase tracking-wider text-[var(--rg-ink-muted)]">
                                {ev.label}
                              </div>
                              <div className="mt-0.5 font-semibold text-[var(--rg-charcoal)]">{ev.title}</div>
                              <div className="mt-0.5 text-[11px] leading-snug text-[var(--rg-ink-muted)]">
                                {ev.summary}
                              </div>
                              {ev.meta ? (
                                <div className="mt-1 font-mono text-[10px] text-[var(--rg-ink-subtle)]">{ev.meta}</div>
                              ) : null}
                            </div>
                          ))}
                        </div>
                      ) : null}

                      {/* Main Prose Body (safe long-response scroll/wrap) */}
                      <div className="max-h-[400px] overflow-y-auto whitespace-pre-wrap break-words text-[13px] leading-relaxed text-[var(--rg-charcoal)]">
                        {turn.text}
                      </div>

                      {/* Grounded Citations Inspector */}
                      {validCitations.length > 0 ? (
                        <div className="rounded-xl border border-[var(--rg-border-default)] bg-[var(--rg-cream-elevated)] p-3 text-xs">
                          <div className="font-bold text-[var(--rg-charcoal)]">
                            Verified Citations ({validCitations.length})
                          </div>
                          <ul className="mt-1.5 space-y-1.5 text-[11px] text-[var(--rg-ink-muted)]">
                            {validCitations.map((cit) => (
                              <li key={`${cit.citation_number}-${cit.chunk_id ?? cit.source}`}>
                                <span className="font-mono font-bold text-[var(--rg-coral)]">
                                  [{cit.citation_number}]
                                </span>{' '}
                                <strong className="text-[var(--rg-charcoal)]">{cit.title}</strong> ·{' '}
                                <span>{cit.source}</span>
                                {cit.page ? <span> · p.{cit.page}</span> : null}
                                {cit.section ? <span> · {cit.section}</span> : null}
                              </li>
                            ))}
                          </ul>
                        </div>
                      ) : null}

                      {invalidCitations.length > 0 ? (
                        <AlertBanner
                          tone="warning"
                          title="Invalid Citations Filtered"
                          message={`${invalidCitations.length} citation entry(s) omitted because required source title, identifier, or citation number metadata was missing.`}
                        />
                      ) : null}

                      {/* Raw Structured Tool Inspection */}
                      {turn.meta && turn.meta.tool_outputs.length > 0 ? (
                        <details className="text-[11px] text-[var(--rg-ink-muted)]">
                          <summary className="cursor-pointer font-semibold text-[var(--rg-charcoal)] hover:text-[var(--rg-coral)]">
                            Inspect {turn.meta.tool_outputs.length} structured backend payload(s)
                            {turn.meta.tools_selected.length > 0
                              ? ` (${turn.meta.tools_selected.join(', ')})`
                              : ''}
                          </summary>
                          <pre className="mt-1.5 max-h-60 overflow-auto rounded-lg bg-[var(--rg-charcoal)] p-2.5 text-[10px] text-[#F5EFE4]">
                            {JSON.stringify(turn.meta.tool_outputs, null, 2)}
                          </pre>
                        </details>
                      ) : null}
                    </article>
                  );
                })
              )}

              {chatLoading ? <LoadingState message="Orchestrating tools, retrieval, and grounded synthesis..." /> : null}
              {chatError ? (
                <ErrorState title="AI assistant unavailable" message={chatError} code={chatErrCode} />
              ) : null}
            </div>
          </div>

          <form onSubmit={handleSendChat} className="flex gap-2 border-t border-[var(--rg-border-subtle)] pt-3 text-xs">
            <Input
              value={messageInput}
              onChange={(e) => setMessageInput(e.target.value)}
              placeholder="Ask about sensor forecasts, risk inputs, anomalies, or road safety laws..."
              aria-label="AI query input"
              className="flex-1"
            />
            <Button type="submit" variant="primary" disabled={chatLoading || !messageInput.trim()}>
              <Send size={14} aria-hidden="true" />
              <span>Send</span>
            </Button>
          </form>
        </DataCard>

        {/* Hybrid Knowledge Base Search Workspace */}
        <DataCard tone="white" className="lg:col-span-5 space-y-3.5 text-xs">
          <div className="border-b border-[var(--rg-border-subtle)] pb-3">
            <div className="panel-title flex items-center gap-2">
              <BookOpen size={16} className="text-[var(--rg-coral)]" aria-hidden="true" />
              Knowledge Base Search
            </div>
            <div className="panel-subtitle">
              Hybrid Qdrant ONNX + BM25 search across statutory acts, audits, guidelines &amp; ML model docs.
            </div>
          </div>

          <form onSubmit={handleKbSearch} className="space-y-3">
            <FormField label="Search Query" htmlFor="kb-query">
              <Input
                id="kb-query"
                value={kbQuery}
                onChange={(e) => setKbQuery(e.target.value)}
                placeholder="Search road-safety laws, NHAI manuals, or WHO guidance..."
              />
            </FormField>

            <div className="grid grid-cols-2 gap-2.5">
              <FormField label="Category Filter" htmlFor="kb-category">
                <Select
                  id="kb-category"
                  value={kbCategory}
                  onChange={(e) => setKbCategory(e.target.value)}
                >
                  <option value="">All Categories</option>
                  <option value="laws_and_regulations">MV Act 1988 / 2019</option>
                  <option value="government_reports">NHAI Audit Manual</option>
                  <option value="road_safety_guidelines">WHO Safety Guidelines</option>
                  <option value="research_papers">Research Papers</option>
                  <option value="technical_documentation">ROADGUARD ML Docs</option>
                </Select>
              </FormField>

              <FormField label="Top K" htmlFor="kb-topk">
                <Input
                  id="kb-topk"
                  type="number"
                  min={1}
                  max={10}
                  value={kbTopK}
                  onChange={(e) => setKbTopK(Math.min(10, Math.max(1, Number(e.target.value))))}
                />
              </FormField>
            </div>

            <Button type="submit" variant="secondary" disabled={kbLoading || !kbQuery.trim()} className="w-full">
              <Search size={14} aria-hidden="true" />
              <span>{kbLoading ? 'Searching Corpus...' : 'Search Knowledge Base'}</span>
            </Button>
          </form>

          {kbLoading ? <LoadingState message="Querying vector + lexical knowledge index..." /> : null}
          {kbError ? (
            <ErrorState title="Knowledge retrieval unavailable" message={kbError} code={kbErrCode} />
          ) : null}

          {kbResult && !kbLoading ? (
            kbResult.hits.length === 0 ? (
              <EmptyState
                title="No relevant documents matched"
                message={`Zero indexed passages matched "${kbResult.query}"${kbResult.category_filter ? ` in category '${kbResult.category_filter}'` : ''}. Try broader keywords or clear the category filter.`}
              />
            ) : (
              <div className="max-h-[420px] space-y-2.5 overflow-y-auto pr-1">
                <div className="text-xs font-semibold text-[var(--rg-charcoal)]">
                  Retrieved {kbResult.total_hits} passage(s) · {kbResult.citations.length} citation(s)
                </div>

                {kbResult.hits.map((hit, i) => (
                  <div
                    key={hit.chunk_id}
                    className="rounded-xl border border-[var(--rg-border-default)] bg-[var(--rg-cream-elevated)] p-3 space-y-1"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                      <strong className="text-[var(--rg-charcoal)]">
                        [{i + 1}] {hit.title}
                      </strong>
                      <span className="font-mono text-[10px] text-[var(--rg-ink-muted)]">
                        {hit.category}
                      </span>
                    </div>
                    <div className="text-[11px] text-[var(--rg-ink-muted)]">
                      {hit.source}
                      {hit.page ? ` · p.${hit.page}` : ''}
                      {hit.section ? ` · ${hit.section}` : ''}
                    </div>
                    <p className="text-xs leading-relaxed text-[var(--rg-charcoal)]">{hit.excerpt}</p>
                  </div>
                ))}
              </div>
            )
          ) : null}
        </DataCard>
      </div>
    </AppShell>
  );
}
