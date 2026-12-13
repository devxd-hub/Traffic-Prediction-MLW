import { useId } from 'react';

export type MemphisMotion = 'drift' | 'spin' | 'bob' | 'sway' | 'none';

const MOTION_CLASS: Record<MemphisMotion, string> = {
  drift: 'rg-drift',
  spin: 'rg-spin',
  bob: 'rg-bob',
  sway: 'rg-sway',
  none: '',
};

export interface MemphisShapeProps {
  color?: string;
  outlineColor?: string;
  strokeWidth?: number;
  size?: number;
  motion?: MemphisMotion;
  delayMs?: number;
  className?: string;
}

function resolveMotionStyle(delayMs?: number) {
  return delayMs ? { animationDelay: `${delayMs}ms` } : undefined;
}

/** 1. Triangle — flat Memphis fill with thick black outline */
export function MemphisTriangle({
  color = '#FF5B57',
  outlineColor = '#17140D',
  strokeWidth = 4,
  size = 48,
  motion = 'drift',
  delayMs,
  className = '',
}: MemphisShapeProps) {
  return (
    <svg
      aria-hidden="true"
      width={size}
      height={Math.round(size * 0.9)}
      viewBox="0 0 64 58"
      fill="none"
      style={resolveMotionStyle(delayMs)}
      className={`pointer-events-none select-none ${MOTION_CLASS[motion]} ${className}`.trim()}
    >
      <polygon
        points="32,6 58,52 6,52"
        fill={color}
        stroke={outlineColor}
        strokeWidth={strokeWidth}
        strokeLinejoin="round"
      />
    </svg>
  );
}

/** 2. Quarter-Arc — closed annular quadrant filled with one flat Memphis color */
export function MemphisQuarterArc({
  color = '#6B5BE6',
  outlineColor = '#17140D',
  strokeWidth = 4,
  size = 54,
  motion = 'sway',
  delayMs,
  className = '',
}: MemphisShapeProps) {
  return (
    <svg
      aria-hidden="true"
      width={size}
      height={size}
      viewBox="0 0 64 64"
      fill="none"
      style={resolveMotionStyle(delayMs)}
      className={`pointer-events-none select-none ${MOTION_CLASS[motion]} ${className}`.trim()}
    >
      <path
        d="M10 54 A44 44 0 0 1 54 10 L54 27 A27 27 0 0 0 27 54 Z"
        fill={color}
        stroke={outlineColor}
        strokeWidth={strokeWidth}
        strokeLinejoin="round"
      />
    </svg>
  );
}

/** 3. Dotted Circle — flat Memphis circle with dotted black outline */
export function MemphisDottedCircle({
  color = '#FFC531',
  outlineColor = '#17140D',
  strokeWidth = 4,
  size = 56,
  motion = 'spin',
  delayMs,
  className = '',
}: MemphisShapeProps) {
  return (
    <svg
      aria-hidden="true"
      width={size}
      height={size}
      viewBox="0 0 68 68"
      fill="none"
      style={resolveMotionStyle(delayMs)}
      className={`pointer-events-none select-none ${MOTION_CLASS[motion]} ${className}`.trim()}
    >
      <circle
        cx="34"
        cy="34"
        r="26"
        fill={color}
        stroke={outlineColor}
        strokeWidth={strokeWidth}
        strokeDasharray="6 7"
        strokeLinecap="round"
      />
    </svg>
  );
}

/** 4. Plus-Sign — closed geometric cross filled with one flat Memphis color */
export function MemphisPlus({
  color = '#6B5BE6',
  outlineColor = '#17140D',
  strokeWidth = 3.5,
  size = 44,
  motion = 'spin',
  delayMs,
  className = '',
}: MemphisShapeProps) {
  return (
    <svg
      aria-hidden="true"
      width={size}
      height={size}
      viewBox="0 0 56 56"
      fill="none"
      style={resolveMotionStyle(delayMs)}
      className={`pointer-events-none select-none ${MOTION_CLASS[motion]} ${className}`.trim()}
    >
      <path
        d="M21 6 H35 V21 H50 V35 H35 V50 H21 V35 H6 V21 H21 Z"
        fill={color}
        stroke={outlineColor}
        strokeWidth={strokeWidth}
        strokeLinejoin="round"
      />
    </svg>
  );
}

/** 5. Squiggle Line — continuous wave filled with one flat Memphis color and black outline */
export function MemphisSquiggle({
  color = '#12B3A4',
  outlineColor = '#17140D',
  strokeWidth = 3.5,
  size = 96,
  motion = 'sway',
  delayMs,
  className = '',
}: MemphisShapeProps) {
  const wavePath = 'M10 20 C20 6, 32 34, 44 18 C56 4, 68 32, 80 18 C90 7, 98 24, 102 18';
  return (
    <svg
      aria-hidden="true"
      width={size}
      height={Math.round(size * 0.32)}
      viewBox="0 0 112 36"
      fill="none"
      style={resolveMotionStyle(delayMs)}
      className={`pointer-events-none select-none ${MOTION_CLASS[motion]} ${className}`.trim()}
    >
      <path
        d={wavePath}
        stroke={outlineColor}
        strokeWidth={strokeWidth * 2 + 6}
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d={wavePath}
        stroke={color}
        strokeWidth="6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/** 6. Half-Circle — closed semicircle filled with one flat Memphis color */
export function MemphisHalfCircle({
  color = '#3AA0FF',
  outlineColor = '#17140D',
  strokeWidth = 4,
  size = 60,
  motion = 'bob',
  delayMs,
  className = '',
}: MemphisShapeProps) {
  return (
    <svg
      aria-hidden="true"
      width={size}
      height={Math.round(size * 0.6)}
      viewBox="0 0 72 44"
      fill="none"
      style={resolveMotionStyle(delayMs)}
      className={`pointer-events-none select-none ${MOTION_CLASS[motion]} ${className}`.trim()}
    >
      <path
        d="M6 38 A30 30 0 0 1 66 38 Z"
        fill={color}
        stroke={outlineColor}
        strokeWidth={strokeWidth}
        strokeLinejoin="round"
      />
    </svg>
  );
}

/** 7. Zigzag — angular lightning line filled with one flat Memphis color and black outline */
export function MemphisZigzag({
  color = '#78008F',
  outlineColor = '#17140D',
  strokeWidth = 3.5,
  size = 72,
  motion = 'drift',
  delayMs,
  className = '',
}: MemphisShapeProps) {
  const zigPath = 'M10 24 L25 8 L40 24 L55 8 L70 24 L78 14';
  return (
    <svg
      aria-hidden="true"
      width={size}
      height={Math.round(size * 0.36)}
      viewBox="0 0 88 32"
      fill="none"
      style={resolveMotionStyle(delayMs)}
      className={`pointer-events-none select-none ${MOTION_CLASS[motion]} ${className}`.trim()}
    >
      <path
        d={zigPath}
        stroke={outlineColor}
        strokeWidth={strokeWidth * 2 + 5}
        strokeLinecap="round"
        strokeLinejoin="round"
      />
      <path
        d={zigPath}
        stroke={color}
        strokeWidth="5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

/** 8. Striped Circle — flat Memphis circle with clipped graphic stripes and black outline */
export function MemphisStripedCircle({
  color = '#12B3A4',
  outlineColor = '#17140D',
  strokeWidth = 4,
  size = 54,
  motion = 'bob',
  delayMs,
  className = '',
}: MemphisShapeProps) {
  const clipId = useId();
  return (
    <svg
      aria-hidden="true"
      width={size}
      height={size}
      viewBox="0 0 68 68"
      fill="none"
      style={resolveMotionStyle(delayMs)}
      className={`pointer-events-none select-none ${MOTION_CLASS[motion]} ${className}`.trim()}
    >
      <defs>
        <clipPath id={clipId}>
          <circle cx="34" cy="34" r="25" />
        </clipPath>
      </defs>
      <circle cx="34" cy="34" r="26" fill={color} />
      <g clipPath={`url(#${clipId})`} stroke={outlineColor} strokeWidth="3.5">
        <line x1="2" y1="22" x2="42" y2="-18" />
        <line x1="2" y1="36" x2="56" y2="-18" />
        <line x1="2" y1="50" x2="70" y2="-18" />
        <line x1="12" y1="68" x2="72" y2="8" />
        <line x1="26" y1="68" x2="72" y2="22" />
        <line x1="40" y1="68" x2="72" y2="36" />
      </g>
      <circle cx="34" cy="34" r="26" stroke={outlineColor} strokeWidth={strokeWidth} />
    </svg>
  );
}

/** 9. Solid Confetti Dot — compact flat circle with black outline */
export function MemphisSolidDot({
  color = '#12B3A4',
  outlineColor = '#17140D',
  strokeWidth = 3.5,
  size = 24,
  motion = 'bob',
  delayMs,
  className = '',
}: MemphisShapeProps) {
  return (
    <svg
      aria-hidden="true"
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
      style={resolveMotionStyle(delayMs)}
      className={`pointer-events-none select-none ${MOTION_CLASS[motion]} ${className}`.trim()}
    >
      <circle cx="16" cy="16" r="11" fill={color} stroke={outlineColor} strokeWidth={strokeWidth} />
    </svg>
  );
}

/**
 * Curated non-interactive backdrop layers placing the 8 animated Memphis shapes
 * inside an overflow-x-hidden, pointer-events-none, low z-index container.
 */
export function MemphisSceneBackdrop({
  variant = 'hero',
}: {
  variant?: 'hero' | 'landing-band' | 'cta' | 'workspace';
}) {
  if (variant === 'cta') {
    return (
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 z-0 overflow-hidden overflow-x-hidden select-none"
      >
        <MemphisQuarterArc
          color="#FFC531"
          size={58}
          motion="sway"
          className="absolute right-6 top-5 hidden opacity-90 sm:block"
        />
        <MemphisStripedCircle
          color="#12B3A4"
          size={52}
          motion="bob"
          delayMs={400}
          className="absolute bottom-4 right-20 hidden opacity-90 md:block"
        />
        <MemphisPlus
          color="#3AA0FF"
          size={36}
          motion="spin"
          className="absolute bottom-5 left-8 hidden opacity-80 lg:block"
        />
        <MemphisZigzag
          color="#FF5B57"
          size={66}
          motion="drift"
          delayMs={700}
          className="absolute right-44 top-6 hidden opacity-85 lg:block"
        />
      </div>
    );
  }

  if (variant === 'landing-band') {
    return (
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 z-0 overflow-hidden overflow-x-hidden select-none"
      >
        <MemphisHalfCircle
          color="#FFC531"
          size={54}
          motion="bob"
          className="absolute left-4 top-8 hidden opacity-80 lg:block"
        />
        <MemphisDottedCircle
          color="#3AA0FF"
          size={50}
          motion="spin"
          className="absolute right-6 top-10 hidden opacity-75 md:block"
        />
        <MemphisSquiggle
          color="#12B3A4"
          size={88}
          motion="sway"
          delayMs={350}
          className="absolute bottom-8 left-8 hidden opacity-80 xl:block"
        />
        <MemphisTriangle
          color="#6B5BE6"
          size={40}
          motion="drift"
          delayMs={600}
          className="absolute bottom-10 right-8 hidden opacity-80 lg:block"
        />
      </div>
    );
  }

  if (variant === 'workspace') {
    return (
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 z-0 overflow-hidden overflow-x-hidden select-none"
      >
        <MemphisDottedCircle
          color="#FFC531"
          size={44}
          motion="spin"
          className="absolute right-6 top-20 hidden opacity-45 2xl:block"
        />
        <MemphisQuarterArc
          color="#6B5BE6"
          size={46}
          motion="sway"
          delayMs={300}
          className="absolute bottom-8 right-6 hidden opacity-40 2xl:block"
        />
        <MemphisZigzag
          color="#12B3A4"
          size={64}
          motion="drift"
          delayMs={500}
          className="absolute bottom-6 left-6 hidden opacity-40 2xl:block"
        />
      </div>
    );
  }

  // Default: Hero showcase featuring all 9 distinct animated Memphis confetti shapes
  return (
    <div
      aria-hidden="true"
      className="pointer-events-none absolute inset-0 z-0 overflow-hidden overflow-x-hidden select-none"
    >
      {/* 1. Violet plus-sign (top-left) — spin */}
      <MemphisPlus
        color="#6B5BE6"
        size={40}
        motion="spin"
        className="absolute left-[3%] top-[3%] opacity-90 sm:top-[7%]"
      />
      {/* 2. Coral striped circle (bottom-left) — spin */}
      <MemphisStripedCircle
        color="#FF5B57"
        size={52}
        motion="spin"
        delayMs={300}
        className="absolute bottom-[3%] left-[2%] sm:bottom-[8%] sm:left-[3%]"
      />
      {/* 3. Mustard dotted circle (top-center) — drift */}
      <MemphisDottedCircle
        color="#FFC531"
        size={56}
        motion="drift"
        delayMs={500}
        className="absolute left-[43%] top-[5%] hidden md:block"
      />
      {/* 4. Coral triangle (top-right) — drift */}
      <MemphisTriangle
        color="#FF5B57"
        size={46}
        motion="drift"
        delayMs={200}
        className="absolute right-[4%] top-[3%] sm:top-[7%]"
      />
      {/* 5. Black squiggle 'bacteria' line (bottom-center) — sway */}
      <MemphisSquiggle
        color="#17140D"
        outlineColor="#17140D"
        size={92}
        motion="sway"
        delayMs={450}
        className="absolute bottom-[5%] left-[35%] hidden sm:block"
      />
      {/* 6. Sky-blue zigzag (bottom-right) — bob */}
      <MemphisZigzag
        color="#3AA0FF"
        size={68}
        motion="bob"
        delayMs={650}
        className="absolute bottom-[4%] right-[4%] sm:bottom-[8%] sm:right-[5%]"
      />
      {/* 7. Teal quarter-arc (mid-left edge on wide screens) — sway */}
      <MemphisQuarterArc
        color="#12B3A4"
        size={50}
        motion="sway"
        delayMs={800}
        className="absolute left-[1.5%] top-[48%] hidden xl:block"
      />
      {/* 8. Mustard half-circle (mid-right edge on wide screens) — bob */}
      <MemphisHalfCircle
        color="#FFC531"
        size={56}
        motion="bob"
        delayMs={900}
        className="absolute right-[2%] top-[44%] hidden xl:block"
      />
      {/* 9. Small solid teal dot (upper mid-right) — bob */}
      <MemphisSolidDot
        color="#12B3A4"
        size={22}
        motion="bob"
        delayMs={150}
        className="absolute right-[18%] top-[14%] hidden lg:block"
      />
    </div>
  );
}

export function MemphisShapeCluster({ className = '' }: { className?: string }) {
  return (
    <div
      aria-hidden="true"
      className={`pointer-events-none select-none flex items-center gap-2 ${className}`.trim()}
    >
      <MemphisStripedCircle color="#12B3A4" size={40} motion="bob" />
      <MemphisQuarterArc color="#FFC531" size={42} motion="sway" delayMs={250} />
      <MemphisTriangle color="#FF5B57" size={38} motion="drift" delayMs={450} />
      <MemphisPlus color="#3AA0FF" size={32} motion="spin" delayMs={650} />
    </div>
  );
}

export function MemphisDotPattern({ className = '' }: { className?: string }) {
  return (
    <svg
      aria-hidden="true"
      width="96"
      height="64"
      viewBox="0 0 96 64"
      fill="none"
      className={`pointer-events-none select-none opacity-40 ${className}`.trim()}
    >
      {[12, 36, 60, 84].map((x) =>
        [12, 32, 52].map((y) => (
          <circle key={`${x}-${y}`} cx={x} cy={y} r="2.5" fill="#17140D" />
        )),
      )}
    </svg>
  );
}
