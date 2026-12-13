/**
 * ROADGUARD Memphis / Postmodern Design System Tokens
 *
 * Brand Palette:
 * - Warm Cream Canvas:     #F5EFE2
 * - Primary Ink:           #17140D
 * - Primary Brand Purple:  #78008F
 * - Secondary Violet:      #6B5BE6
 * - Supporting Teal:       #12B3A4 (normal / safe / completed)
 * - Supporting Coral:      #FF5B57 (accident alerts / high-risk)
 * - Supporting Mustard:    #FFC531 (traffic warnings / caution)
 * - Supporting Sky Blue:   #3AA0FF (weather / environmental)
 */

export const ROADGUARD_PALETTE = {
  brand: {
    purple: '#78008F',
    purpleHover: '#600073',
    purpleTint: '#F4E0F8',
    violet: '#6B5BE6',
    violetHover: '#5846D6',
    violetTint: '#EBE8FC',

    teal: '#12B3A4',
    tealTint: '#DAF5F2',
    coralRed: '#FF5B57',
    coralHover: '#E84642',
    coralPressed: '#CC3330',
    coralTint: '#FFE4E3',
    coralBorder: '#17140D',
    mustard: '#FFC531',
    mustardTint: '#FFF3CC',
    skyBlue: '#3AA0FF',
    skyTint: '#DCEFFF',

    warmCream: '#F5EFE2',
    creamElevated: '#FBF7EE',
    creamMuted: '#EBE2CE',

    charcoalBlack: '#17140D',
    charcoalSoft: '#2E2920',
    charcoalMuted: '#524B40',
    stoneMuted: '#6A6154',

    white: '#FFFFFF',
  },
  surfaces: {
    canvas: '#F5EFE2',
    surfacePrimary: '#FFFFFF',
    surfaceSecondary: '#FBF7EE',
    surfaceSubtle: '#EBE2CE',
    surfaceInverse: '#17140D',
    borderDefault: '#17140D',
    borderStrong: '#17140D',
    borderSubtle: 'rgba(23, 20, 13, 0.2)',
  },
  semantic: {
    ready: {
      fg: '#17140D',
      bg: '#DAF5F2',
      border: '#17140D',
      dot: '#12B3A4',
    },
    degraded: {
      fg: '#17140D',
      bg: '#FFF3CC',
      border: '#17140D',
      dot: '#FFC531',
    },
    unavailable: {
      fg: '#6E100E',
      bg: '#FFE4E3',
      border: '#17140D',
      dot: '#FF5B57',
    },
    info: {
      fg: '#0B3F75',
      bg: '#DCEFFF',
      border: '#17140D',
      dot: '#3AA0FF',
    },
    hypothetical: {
      fg: '#2B1F7A',
      bg: '#EBE8FC',
      border: '#17140D',
      dot: '#6B5BE6',
    },
  },
  chart: {
    observedLine: '#17140D',
    observedFill: 'rgba(107, 91, 230, 0.14)',
    forecastLine: '#78008F',
    forecastFill: 'rgba(120, 0, 143, 0.14)',
    baselineBar: '#6A6154',
    scenarioBar: '#FF5B57',
    gridLine: 'rgba(23, 20, 13, 0.14)',
    axisLabel: '#524B40',
    tooltipBg: '#17140D',
    tooltipText: '#FFFFFF',
  },
} as const;

export const ROADGUARD_TYPOGRAPHY = {
  fontFamily: {
    display: 'var(--font-bricolage), "Bricolage Grotesque", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
    primary: 'var(--font-dm-sans), "DM Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
    mono: 'ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", monospace',
  },
  scale: {
    display: { size: '2.25rem', lineHeight: '1.1', weight: 800, tracking: '-0.03em' },
    h1: { size: '1.75rem', lineHeight: '1.15', weight: 800, tracking: '-0.025em' },
    h2: { size: '1.35rem', lineHeight: '1.25', weight: 700, tracking: '-0.02em' },
    h3: { size: '1.05rem', lineHeight: '1.35', weight: 700, tracking: '-0.015em' },
    kpi: { size: '1.95rem', lineHeight: '1.1', weight: 800, tracking: '-0.03em' },
    body: { size: '0.875rem', lineHeight: '1.55', weight: 400, tracking: '0' },
    bodySmall: { size: '0.8125rem', lineHeight: '1.5', weight: 400, tracking: '0' },
    caption: { size: '0.75rem', lineHeight: '1.4', weight: 500, tracking: '0.01em' },
    overline: { size: '0.6875rem', lineHeight: '1.2', weight: 700, tracking: '0.08em' },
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
    sidebarWidth: '252px',
    sidebarCollapsedWidth: '72px',
    topbarHeight: '68px',
    contentMaxWidth: '1440px',
    contentPaddingDesktop: '28px',
    contentPaddingMobile: '16px',
    gridGap: '20px',
    cardPadding: '20px',
    cardPaddingCompact: '14px',
  },
} as const;

export const ROADGUARD_RADII = {
  xs: '10px',
  sm: '14px',
  md: '16px',
  lg: '18px',
  xl: '22px',
  pill: '9999px',
} as const;

export const ROADGUARD_SHADOWS = {
  none: 'none',
  subtle: '2px 2px 0 0 #17140D',
  button: '3px 3px 0 0 #17140D',
  buttonHover: '1px 1px 0 0 #17140D',
  card: '4px 4px 0 0 #17140D',
  cardHover: '6px 6px 0 0 #17140D',
  modal: '8px 8px 0 0 #17140D',
} as const;

export const ROADGUARD_BREAKPOINTS = {
  sm: '640px',
  md: '768px',
  lg: '1024px',
  xl: '1280px',
  xxl: '1440px',
} as const;

export const ROADGUARD_MOTION = {
  durationFast: '140ms',
  durationStandard: '220ms',
  easing: 'cubic-bezier(0.2, 0.8, 0.2, 1)',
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
