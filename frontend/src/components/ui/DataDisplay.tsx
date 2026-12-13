'use client';

import { useEffect, useState, type ReactNode } from 'react';
import { X } from 'lucide-react';

export interface DataColumn<T> {
  key: string;
  header: string;
  render: (row: T) => ReactNode;
  align?: 'left' | 'right';
}

export function DataTable<T>({
  columns,
  rows,
  rowKey,
  emptyMessage = 'No records available.',
}: {
  columns: DataColumn<T>[];
  rows: T[];
  rowKey: (row: T, index: number) => string;
  emptyMessage?: string;
}) {
  if (rows.length === 0) {
    return (
      <div className="rounded-xl border border-[var(--rg-border-default)] bg-[var(--rg-cream-elevated)] px-4 py-4 text-xs text-[var(--rg-ink-muted)]">
        {emptyMessage}
      </div>
    );
  }

  return (
    <div className="rg-table-wrap">
      <table className="rg-table">
        <thead>
          <tr>
            {columns.map((col) => (
              <th
                key={col.key}
                style={{ textAlign: col.align ?? 'left' }}
                scope="col"
              >
                {col.header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, idx) => (
            <tr key={rowKey(row, idx)}>
              {columns.map((col) => (
                <td key={col.key} style={{ textAlign: col.align ?? 'left' }}>
                  {col.render(row)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export interface TabOption<K extends string> {
  id: K;
  label: string;
}

export function Tabs<K extends string>({
  options,
  value,
  onChange,
  ariaLabel = 'View tabs',
}: {
  options: TabOption<K>[];
  value: K;
  onChange: (next: K) => void;
  ariaLabel?: string;
}) {
  return (
    <div
      role="tablist"
      aria-label={ariaLabel}
      className="inline-flex max-w-full flex-wrap gap-1 rounded-xl border border-[var(--rg-border-default)] bg-[var(--rg-cream-elevated)] p-1"
    >
      {options.map((opt) => {
        const selected = opt.id === value;
        return (
          <button
            key={opt.id}
            type="button"
            role="tab"
            aria-selected={selected}
            onClick={() => onChange(opt.id)}
            className={`rounded-lg px-3 py-1.5 text-xs font-semibold transition-colors ${
              selected
                ? 'bg-[var(--rg-charcoal)] text-white'
                : 'text-[var(--rg-ink-muted)] hover:text-[var(--rg-charcoal)]'
            }`}
          >
            {opt.label}
          </button>
        );
      })}
    </div>
  );
}

export function Tooltip({
  content,
  children,
}: {
  content: string;
  children: ReactNode;
}) {
  const [open, setOpen] = useState(false);

  return (
    <span
      className="relative inline-flex items-center"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
      onFocus={() => setOpen(true)}
      onBlur={() => setOpen(false)}
    >
      {children}
      {open ? (
        <span
          role="tooltip"
          className="pointer-events-none absolute bottom-full left-1/2 z-40 mb-2 w-max max-w-xs -translate-x-1/2 rounded-lg bg-[var(--rg-charcoal)] px-2.5 py-1.5 text-[11px] font-medium text-white shadow-md"
        >
          {content}
        </span>
      ) : null}
    </span>
  );
}

export function Dialog({
  open,
  onClose,
  title,
  subtitle,
  children,
}: {
  open: boolean;
  onClose: () => void;
  title: string;
  subtitle?: string;
  children: ReactNode;
}) {
  useEffect(() => {
    if (!open) return;
    function onKeyDown(e: KeyboardEvent) {
      if (e.key === 'Escape') onClose();
    }
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={title}
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/45 p-4"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="w-full max-w-md rounded-2xl border border-[var(--rg-border-default)] bg-white p-6 text-[var(--rg-charcoal)]"
        style={{ boxShadow: 'var(--rg-shadow-modal)' }}
      >
        <div className="flex items-start justify-between gap-3">
          <div>
            <h2 className="text-base font-bold text-[var(--rg-charcoal)]">{title}</h2>
            {subtitle ? (
              <p className="mt-0.5 text-xs text-[var(--rg-ink-muted)]">{subtitle}</p>
            ) : null}
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close dialog"
            className="rounded-lg border border-[var(--rg-border-default)] bg-[var(--rg-cream-elevated)] p-1.5 text-[var(--rg-charcoal)] hover:bg-[var(--rg-cream-muted)]"
          >
            <X size={16} />
          </button>
        </div>
        <div className="mt-4">{children}</div>
      </div>
    </div>
  );
}
