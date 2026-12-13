'use client';

import { Suspense, useEffect, useState } from 'react';
import { useSearchParams } from 'next/navigation';
import { BookOpen, BotMessageSquare, Cpu, FileSearch, RotateCcw, Search, Send } from 'lucide-react';
import AppShell from '../components/AppShell';
import {
  AlertBanner,
  Button,
  DataCard,
  EmptyState,
  ErrorState,
  FormField,
  IconChip,
  Input,
  LoadingState,
  SectionHeading,
  Select,
  StatusBadge,
  Tabs,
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

type AssistantPanelMode = 'all' | 'chat' | 'knowledge';

function AssistantPanelSync({ onSync }: { onSync: (mode: AssistantPanelMode) => void }) {
  const searchParams = useSearchParams();
  const panel = searchParams.get('panel');

  useEffect(() => {
    if (panel === 'chat' || panel === 'knowledge') {
      onSync(panel);
    }
  }, [panel, onSync]);

  return null;
}

const EVIDENCE_STYLE: Record<EvidenceKind, string> = {
  observed: 'border-l-[var(--rg-teal)] bg-[#DAF5F2]/55',
  prediction: 'border-l-[var(--rg-purple)] bg-[#EBE8FC]/65',
  explanation: 'border-l-[var(--rg-violet)] bg-white',
  knowledge: 'border-l-[var(--rg-sky)] bg-[#DCEFFF]/65',
  hypothetical: 'border-l-[var(--rg-alert-coral)] bg-[#FFE4E3]/65',
};

export default function AssistantAndKnowledgePage() {
  const [panelMode, setPanelMode] = useState<AssistantPanelMode>('all');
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

  const showChat = panelMode === 'all' || panelMode === 'chat';
  const showKnowledge = panelMode === 'all' || panelMode === 'knowledge';

  return (
    <AppShell>
      <Suspense fallback={null}>
        <AssistantPanelSync onSync={setPanelMode} />
      </Suspense>

      <SectionHeading
        eyebrow="Grounded AI Orchestration & Corpus Search"
        eyebrowColor="sky"
        title="AI Assistant & Safety Knowledge"
        subtitle="Query ROADGUARD telemetry, ML inferences, and statutory safety literature with explicit separation between model outputs, retrieved evidence, and LLM-generated explanations."
        actions={
          <Tabs
            ariaLabel="Workspace layout focus"
            value={panelMode}
            onChange={setPanelMode}
            options={[
              { id: 'all', label: 'Split Workspace' },
              { id: 'chat', label: 'AI Assistant' },
              { id: 'knowledge', label: 'Safety Knowledge' },
            ]}
          />
        }
      />

      <div className={`grid gap-5 ${showChat && showKnowledge ? 'lg:grid-cols-12' : 'grid-cols-1'}`}>
        {/* Focused Orchestrated Assistant Workspace */}
        {showChat ? (
          <DataCard
            tone="white"
            className={`${showKnowledge ? 'lg:col-span-7' : ''} min-w-0 flex flex-col justify-between gap-4`}
          >
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b-2 border-[var(--rg-ink)] pb-3">
                <div className="flex items-center gap-2.5">
                  <IconChip color="violet" size="sm">
                    <BotMessageSquare size={15} />
                  </IconChip>
                  <div>
                    <div className="panel-title">Grounded AI Assistant</div>
                    <div className="panel-subtitle">
                      Session: <span className="font-mono">{sessionId ?? 'Not started'}</span>
                      {turns.length > 0 ? ` · ${turns.filter((t) => t.role === 'assistant').length} response(s)` : ''}
                    </div>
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

              <div className="max-h-[560px] space-y-4 overflow-y-auto pr-1">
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
                          className="rounded-[14px] border-2 border-[var(--rg-ink)] bg-[var(--rg-mustard-tint)] px-4 py-3 text-xs shadow-[2px_2px_0_0_#17140D]"
                        >
                          <div className="mb-1 text-[10px] font-bold uppercase tracking-wider text-[var(--rg-ink)]">
                            Operator Query
                          </div>
                          <div className="whitespace-pre-wrap break-words font-semibold leading-relaxed text-[var(--rg-ink)]">
                            {turn.text}
                          </div>
                        </div>
                      );
                    }

                    const evidence = turn.meta ? extractStructuredEvidence(turn.meta) : [];
                    const modelOutputs = evidence.filter((ev) => ev.kind !== 'knowledge');
                    const knowledgeSummaries = evidence.filter((ev) => ev.kind === 'knowledge');
                    const { validCitations, invalidCitations } = partitionCitations(turn.meta?.citations);

                    return (
                      <article
                        key={turn.id}
                        className="rounded-[16px] border-2 border-[var(--rg-ink)] bg-white p-4 text-xs shadow-[3px_3px_0_0_#17140D] space-y-3.5"
                      >
                        <header className="flex flex-wrap items-center justify-between gap-2 border-b-2 border-[var(--rg-border-subtle)] pb-2.5 text-[11px] text-[var(--rg-ink-muted)]">
                          <span className="rg-font-display font-extrabold text-[var(--rg-ink)]">
                            ROADGUARD Analysis ({turn.meta?.model_name ?? 'AI'})
                          </span>
                          {turn.meta ? (
                            <StatusBadge tone="purple">
                              intent={turn.meta.intent} ({turn.meta.intent_confidence.toFixed(2)})
                              {turn.meta.is_follow_up ? ' · follow-up' : ''}
                            </StatusBadge>
                          ) : null}
                        </header>

                        {/* 1. MODEL OUTPUT BLOCK */}
                        {modelOutputs.length > 0 ? (
                          <section
                            aria-label="Model output"
                            className="rounded-[14px] border-2 border-[#17140D] bg-[#EBE8FC]/50 p-3 space-y-2"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="inline-flex items-center gap-1.5 text-[11px] font-extrabold uppercase tracking-wider text-[#2B1F7A]">
                                <Cpu size={13} aria-hidden="true" />
                                Model Output &amp; Telemetry
                              </span>
                              <StatusBadge tone="purple">{modelOutputs.length} output(s)</StatusBadge>
                            </div>
                            <div className="grid gap-2 sm:grid-cols-2">
                              {modelOutputs.map((ev) => (
                                <div
                                  key={ev.id}
                                  className={`rounded-[10px] border-2 border-[#17140D] border-l-[4px] px-3 py-2 ${EVIDENCE_STYLE[ev.kind]}`}
                                >
                                  <div className="text-[10px] font-bold uppercase tracking-wider text-[var(--rg-ink-muted)]">
                                    {ev.label}
                                  </div>
                                  <div className="mt-0.5 font-bold text-[var(--rg-ink)]">{ev.title}</div>
                                  <div className="mt-0.5 text-[11px] leading-snug text-[var(--rg-ink-muted)]">
                                    {ev.summary}
                                  </div>
                                  {ev.meta ? (
                                    <div className="mt-1 font-mono text-[10px] text-[var(--rg-ink-subtle)]">{ev.meta}</div>
                                  ) : null}
                                </div>
                              ))}
                            </div>
                          </section>
                        ) : null}

                        {/* 2. RETRIEVED EVIDENCE (RAG) BLOCK */}
                        {validCitations.length > 0 || knowledgeSummaries.length > 0 ? (
                          <section
                            aria-label="Retrieved evidence"
                            className="rounded-[14px] border-2 border-[#17140D] bg-[#DCEFFF]/55 p-3 space-y-2"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <span className="inline-flex items-center gap-1.5 text-[11px] font-extrabold uppercase tracking-wider text-[#0B3F75]">
                                <BookOpen size={13} aria-hidden="true" />
                                Retrieved Evidence (RAG)
                              </span>
                              <StatusBadge tone="sky">
                                {validCitations.length} citation(s)
                              </StatusBadge>
                            </div>

                            {knowledgeSummaries.map((ev) => (
                              <div
                                key={ev.id}
                                className="rounded-[10px] border border-[#17140D] bg-white px-3 py-2 text-[11px]"
                              >
                                <strong className="text-[var(--rg-ink)]">{ev.title}:</strong>{' '}
                                <span className="text-[var(--rg-ink-muted)]">{ev.summary}</span>
                              </div>
                            ))}

                            {validCitations.length > 0 ? (
                              <ul className="space-y-1.5 text-[11px] text-[var(--rg-ink-muted)]">
                                {validCitations.map((cit) => (
                                  <li
                                    key={`${cit.citation_number}-${cit.chunk_id ?? cit.source}`}
                                    className="rounded-[10px] border border-[#17140D]/25 bg-white px-2.5 py-1.5"
                                  >
                                    <span className="font-mono font-bold text-[#78008F]">
                                      [{cit.citation_number}]
                                    </span>{' '}
                                    <strong className="text-[var(--rg-ink)]">{cit.title}</strong> ·{' '}
                                    <span>{cit.source}</span>
                                    {cit.page ? <span> · p.{cit.page}</span> : null}
                                    {cit.section ? <span> · {cit.section}</span> : null}
                                  </li>
                                ))}
                              </ul>
                            ) : null}
                          </section>
                        ) : null}

                        {/* 3. LLM-GENERATED EXPLANATION BLOCK */}
                        <section
                          aria-label="LLM-generated explanation"
                          className="rounded-[14px] border-2 border-[#17140D] bg-[#FBF7EE] p-3.5 space-y-2"
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <span className="inline-flex items-center gap-1.5 text-[11px] font-extrabold uppercase tracking-wider text-[var(--rg-ink)]">
                              <FileSearch size={13} className="text-[#12B3A4]" aria-hidden="true" />
                              LLM-Generated Explanation
                            </span>
                            <StatusBadge tone="teal" dot>
                              Synthesized Narrative
                            </StatusBadge>
                          </div>
                          <div className="max-h-[400px] overflow-y-auto whitespace-pre-wrap break-words text-[13px] leading-relaxed text-[var(--rg-ink)]">
                            {turn.text}
                          </div>
                        </section>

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
                            <summary className="cursor-pointer font-semibold text-[var(--rg-ink)] hover:text-[var(--rg-purple)]">
                              Inspect {turn.meta.tool_outputs.length} structured backend payload(s)
                              {turn.meta.tools_selected.length > 0
                                ? ` (${turn.meta.tools_selected.join(', ')})`
                                : ''}
                            </summary>
                            <pre className="mt-1.5 max-h-60 overflow-auto rounded-[12px] border-2 border-[#17140D] bg-[var(--rg-ink)] p-3 text-[10px] text-[#F5EFE2]">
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

            <form onSubmit={handleSendChat} className="flex flex-wrap gap-2 border-t-2 border-[var(--rg-border-subtle)] pt-3 text-xs sm:flex-nowrap">
              <Input
                value={messageInput}
                onChange={(e) => setMessageInput(e.target.value)}
                placeholder="Ask about sensor forecasts, risk inputs, anomalies, or road safety laws..."
                aria-label="AI query input"
                className="min-w-0 flex-1"
              />
              <Button type="submit" variant="primary" disabled={chatLoading || !messageInput.trim()}>
                <Send size={14} aria-hidden="true" />
                <span>Send</span>
              </Button>
            </form>
          </DataCard>
        ) : null}

        {/* Hybrid Knowledge Base Search Workspace */}
        {showKnowledge ? (
          <DataCard
            tone="white"
            className={`${showChat ? 'lg:col-span-5' : ''} min-w-0 space-y-3.5 text-xs`}
          >
            <div className="flex items-start gap-2.5 border-b-2 border-[var(--rg-ink)] pb-3">
              <IconChip color="sky" size="sm">
                <BookOpen size={15} />
              </IconChip>
              <div>
                <div className="panel-title">Safety Knowledge Base (RAG)</div>
                <div className="panel-subtitle">
                  Hybrid Qdrant ONNX + BM25 search across statutory acts, audits, guidelines &amp; ML model docs.
                </div>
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

              <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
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

              <Button type="submit" variant="primary" disabled={kbLoading || !kbQuery.trim()} className="w-full">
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
                <div className="max-h-[460px] space-y-2.5 overflow-y-auto pr-1">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-bold text-[var(--rg-ink)]">
                      Retrieved {kbResult.total_hits} passage(s)
                    </span>
                    <StatusBadge tone="sky">{kbResult.citations.length} citation(s)</StatusBadge>
                  </div>

                  {kbResult.hits.map((hit, i) => (
                    <div
                      key={hit.chunk_id}
                      className="rounded-[14px] border-2 border-[#17140D] bg-[#DCEFFF]/45 p-3 shadow-[2px_2px_0_0_#17140D] space-y-1.5"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                        <strong className="text-[var(--rg-ink)]">
                          <span className="font-mono text-[#78008F]">[{i + 1}]</span> {hit.title}
                        </strong>
                        <StatusBadge tone="purple">{hit.category}</StatusBadge>
                      </div>
                      <div className="text-[11px] font-medium text-[#0B3F75]">
                        Source: {hit.source}
                        {hit.page ? ` · p.${hit.page}` : ''}
                        {hit.section ? ` · ${hit.section}` : ''}
                      </div>
                      <p className="rounded-[10px] border border-[#17140D]/20 bg-white p-2.5 text-xs leading-relaxed text-[var(--rg-ink)]">
                        {hit.excerpt}
                      </p>
                    </div>
                  ))}
                </div>
              )
            ) : null}
          </DataCard>
        ) : null}
      </div>
    </AppShell>
  );
}
