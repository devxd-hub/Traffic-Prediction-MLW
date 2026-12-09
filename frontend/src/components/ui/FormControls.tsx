import type {
  InputHTMLAttributes,
  ReactNode,
  SelectHTMLAttributes,
  TextareaHTMLAttributes,
} from 'react';

export function FormField({
  label,
  hint,
  htmlFor,
  className = '',
  children,
}: {
  label: string;
  hint?: string;
  htmlFor?: string;
  className?: string;
  children: ReactNode;
}) {
  return (
    <div className={`block ${className}`.trim()}>
      <label
        htmlFor={htmlFor}
        className="mb-1.5 block text-xs font-semibold text-[var(--rg-charcoal)]"
      >
        {label}
      </label>
      {children}
      {hint ? (
        <p className="mt-1 text-[11px] text-[var(--rg-ink-muted)]">{hint}</p>
      ) : null}
    </div>
  );
}

export function Input({ className = '', ...props }: InputHTMLAttributes<HTMLInputElement>) {
  return <input className={`rg-input ${className}`.trim()} {...props} />;
}

export function Select({ className = '', ...props }: SelectHTMLAttributes<HTMLSelectElement>) {
  return <select className={`rg-select ${className}`.trim()} {...props} />;
}

export function Textarea({ className = '', ...props }: TextareaHTMLAttributes<HTMLTextAreaElement>) {
  return <textarea className={`rg-textarea ${className}`.trim()} {...props} />;
}

export function Checkbox({
  label,
  id,
  className = '',
  ...props
}: InputHTMLAttributes<HTMLInputElement> & { label: string }) {
  return (
    <label
      htmlFor={id}
      className={`inline-flex cursor-pointer items-center gap-2 text-xs font-medium text-[var(--rg-charcoal)] ${className}`.trim()}
    >
      <input
        id={id}
        type="checkbox"
        className="h-4 w-4 rounded border-[var(--rg-border-default)] accent-[var(--rg-coral)]"
        {...props}
      />
      <span>{label}</span>
    </label>
  );
}

export function FilterBar({
  children,
  className = '',
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <div
      className={`flex flex-wrap items-end gap-3 rounded-xl border border-[var(--rg-border-default)] bg-[var(--rg-cream-elevated)] p-3.5 ${className}`.trim()}
    >
      {children}
    </div>
  );
}
