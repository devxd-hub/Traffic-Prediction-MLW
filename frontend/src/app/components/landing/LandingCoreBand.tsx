const CORE_PIPELINE_DISCIPLINES = [
  'Traffic Telemetry',
  'XGBoost Models',
  'Isolation Forest',
  'SHAP Attribution',
  'Hybrid RAG + LLM',
] as const;

/**
 * Full-bleed near-black tonal break showcasing ROADGUARD's verified analytical
 * pipeline disciplines (zero fabricated customer logos or metrics).
 */
export default function LandingCoreBand() {
  return (
    <section
      aria-label="ROADGUARD core analytical pipelines"
      className="border-y-[3px] border-[#17140D] bg-[#17140D] text-[#F5EFE2]"
    >
      <div className="mx-auto flex w-full max-w-[1360px] flex-wrap items-center justify-between gap-6 px-5 py-6 sm:px-8">
        <span className="rg-font-display text-xs font-extrabold uppercase tracking-[0.12em] text-[#FFC531]">
          Built on Verified Pipelines
        </span>

        <div className="flex flex-wrap items-center gap-x-8 gap-y-2.5">
          {CORE_PIPELINE_DISCIPLINES.map((item) => (
            <span
              key={item}
              className="rg-font-display text-base font-bold tracking-tight text-[#F5EFE2]/85 sm:text-lg"
            >
              {item}
            </span>
          ))}
        </div>
      </div>
    </section>
  );
}
