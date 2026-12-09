/**
 * ROADGUARD Editorial Design System Tokens (Frontend Overhaul Foundation)
 *
 * Palette direction:
 * - Warm Cream canvas (#FFF4DE)
 * - Crisp White elevated cards (#FFFFFF)
 * - Charcoal Black primary ink & high-contrast anchors (#202020)
 * - Coral Red decisive action / alert accent (#FF4D4D)
 *
 * Strictly forbids glassmorphism, neon gradients, heavy glow shadows, and decorative motion.
 */

export const ROADGUARD_PALETTE = {
  brand: {
    coralRed: '#FF4D4D',
    coralHover: '#E63E3E',
    coralPressed: '#CC2F2F',
    coralTint: '#FFE8E8',
    coralBorder: '#FFBABA',

    warmCream: '#FFF4DE',
    creamElevated: '#FFF9EC',
    creamMuted: '#F5E7CC',

    charcoalBlack: '#202020',
    charcoalSoft: '#3A3A3A',
    charcoalMuted: '#5C5852',
    stoneMuted: '#78716A',

    white: '#FFFFFF',
  },
  surfaces: {
    canvas: '#FFF4DE',
    surfacePrimary: '#FFFFFF',
    surfaceSecondary: '#FFF9EC',
    surfaceSubtle: '#F7ECD5',
    surfaceInverse: '#202020',
    borderDefault: '#E8DAC0',
    borderStrong: '#202020',
    borderSubtle: '#EFE3CB',
  },
  semantic: {
    ready: {
      fg: '#14532D',
      bg: '#DCFCE7',
      border: '#86EFAC',
      dot: '#16A34A',
    },
    degraded: {
      fg: '#78350F',
      bg: '#FEF3C7',
      border: '#FCD34D',
      dot: '#D97706',
    },
    unavailable: {
      fg: '#991B1B',
      bg: '#FFE8E8',
      border: '#FFBABA',
      dot: '#FF4D4D',
    },
    info: {
      fg: '#202020',
      bg: '#F3EFE6',
      border: '#D6CCBA',
      dot: '#5C5852',
    },
    hypothetical: {
      fg: '#9A3412',
      bg: '#FFEDD5',
      border: '#FDBA74',
      dot: '#EA580C',
    },
  },
  chart: {
    observedLine: '#202020',
    observedFill: 'rgba(32, 32, 32, 0.08)',
    forecastLine: '#FF4D4D',
    forecastFill: 'rgba(255, 77, 77, 0.14)',
    baselineBar: '#78716A',
    scenarioBar: '#FF4D4D',
    gridLine: '#E8DAC0',
    axisLabel: '#5C5852',
    tooltipBg: '#202020',
    tooltipText: '#FFFFFF',
  },
} as const;

export const ROADGUARD_TYPOGRAPHY = {
  fontFamily: {
    primary: 'var(--font-plus-jakarta), "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
    mono: 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace',
  },
  scale: {
    display: { size: '2rem', lineHeight: '1.15', weight: 700, tracking: '-0.025em' },      // 32px
    h1: { size: '1.625rem', lineHeight: '1.2', weight: 700, tracking: '-0.02em' },         // 26px
    h2: { size: '1.25rem', lineHeight: '1.3', weight: 700, tracking: '-0.015em' },         // 20px
    h3: { size: '1rem', lineHeight: '1.35', weight: 600, tracking: '-0.01em' },            // 16px
    kpi: { size: '1.875rem', lineHeight: '1.1', weight: 700, tracking: '-0.025em' },       // 30px
    body: { size: '0.875rem', lineHeight: '1.55', weight: 400, tracking: '0' },            // 14px
    bodySmall: { size: '0.8125rem', lineHeight: '1.5', weight: 400, tracking: '0' },       // 13px
    caption: { size: '0.75rem', lineHeight: '1.4', weight: 500, tracking: '0.01em' },      // 12px
    overline: { size: '0.6875rem', lineHeight: '1.2', weight: 700, tracking: '0.08em' },   // 11px uppercase
  },
} as const;

export const ROADGUARD_SPACING = {
  unitPx: 4,
  scale: {
    xxs: '4px',
    xs: '8px',
    sm: '12px',
    md: '16px',
    lg: '24px',
    xl: '32px',
    xxl: '48px',
  },
  layout: {
    sidebarWidth: '248px',
    sidebarCollapsedWidth: '72px',
    topbarHeight: '64px',
    contentMaxWidth: '1440px',
    contentPaddingDesktop: '28px',
    contentPaddingMobile: '16px',
    gridGap: '20px',
    cardPadding: '20px',
    cardPaddingCompact: '14px',
  },
} as const;

export const ROADGUARD_RADII = {
  xs: '6px',
  sm: '8px',
  md: '12px',
  lg: '16px',
  xl: '20px',
  pill: '9999px',
} as const;

export const ROADGUARD_SHADOWS = {
  none: 'none',
  subtle: '0 1px 2px rgba(32, 32, 32, 0.05)',
  card: '0 2px 6px rgba(32, 32, 32, 0.04), 0 1px 0 rgba(32, 32, 32, 0.03)',
  cardHover: '0 6px 16px rgba(32, 32, 32, 0.08)',
  modal: '0 16px 40px rgba(32, 32, 32, 0.18)',
} as const;

export const ROADGUARD_BREAKPOINTS = {
  sm: '640px',
  md: '768px',
  lg: '1024px',
  xl: '1280px',
  xxl: '1440px',
} as const;

export const ROADGUARD_MOTION = {
  durationFast: '120ms',
  durationStandard: '180ms',
  easing: 'cubic-bezier(0.2, 0, 0, 1)',
  reducedMotionRespect: true,
} as const;

export const ROADGUARD_DESIGN_SYSTEM = {
  palette: ROADGUARD_PALETTE,
  typography: ROADGUARD_TYPOGRAPHY,
  spacing: ROADGUARD_SPACING,
  radii: ROADGUARD_RADII,
  shadows: ROADGUARD_SHADOWS,
  breakpoints: ROADGUARD_BREAKPOINTS,
  motion: ROADGUARD_MOTION,
} as const;

export type RoadguardStatusTone = keyof typeof ROADGUARD_PALETTE.semantic;
