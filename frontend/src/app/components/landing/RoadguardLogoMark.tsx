/**
 * Server-safe ROADGUARD shield-and-road brand emblem.
 * Kept separate from the client LandingNav so Server Components
 * (LandingCtaSection, LandingFooter) do not pull client boundaries.
 */
export function RoadguardLogoMark() {
  return (
    <span
      className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-[12px] border-[2.5px] border-[#17140D] bg-[#78008F] shadow-[2px_2px_0_0_#17140D]"
      aria-hidden="true"
    >
      <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
        {/* Shield silhouette */}
        <path
          d="M12 2.5L4.5 5.6V11.2C4.5 16.05 7.7 20.1 12 21.5C16.3 20.1 19.5 16.05 19.5 11.2V5.6L12 2.5Z"
          fill="#FFC531"
          stroke="#17140D"
          strokeWidth="1.8"
          strokeLinejoin="round"
        />
        {/* Road curving inside shield */}
        <path d="M9.2 18L11.2 8.2H12.8L14.8 18H9.2Z" fill="#17140D" />
        {/* Center lane dashes */}
        <line x1="12" y1="10" x2="12" y2="11.6" stroke="#FFFFFF" strokeWidth="1.4" strokeLinecap="round" />
        <line x1="12" y1="13.5" x2="12" y2="15.2" stroke="#FFFFFF" strokeWidth="1.4" strokeLinecap="round" />
      </svg>
    </span>
  );
}
