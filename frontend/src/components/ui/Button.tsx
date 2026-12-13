import type { ButtonHTMLAttributes, ReactNode } from 'react';

export type ButtonVariant =
  | 'primary'
  | 'secondary'
  | 'outline'
  | 'ghost'
  | 'teal'
  | 'coral'
  | 'mustard'
  | 'sky';
export type ButtonSize = 'sm' | 'md';

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: ButtonVariant;
  size?: ButtonSize;
  children: ReactNode;
}

const VARIANT_CLASS: Record<ButtonVariant, string> = {
  primary: 'rg-btn-primary',
  secondary: 'rg-btn-secondary',
  outline: 'rg-btn-outline',
  ghost: 'rg-btn-ghost',
  teal: 'rg-btn-teal',
  coral: 'rg-btn-coral',
  mustard: 'rg-btn-mustard',
  sky: 'rg-btn-sky',
};

export function Button({
  variant = 'primary',
  size = 'md',
  className = '',
  type = 'button',
  children,
  ...props
}: ButtonProps) {
  return (
    <button
      type={type}
      className={`rg-btn ${VARIANT_CLASS[variant]} ${size === 'sm' ? 'rg-btn-sm' : ''} ${className}`.trim()}
      {...props}
    >
      {children}
    </button>
  );
}
