import { AlertTriangle, Check, CloudRain, TrendingUp } from 'lucide-react';

const ILLUSTRATIVE_HORIZON_BARS = [
  { label: 'T-2', height: '44%', bg: 'bg-[#FFC531]' },
  { label: 'T-1', height: '62%', bg: 'bg-[#FF5B57]' },
  { label: 'Now', height: '52%', bg: 'bg-[#6B5BE6]' },
  { label: '+15m', height: '82%', bg: 'bg-[#12B3A4]' },
  { label: '+30m', height: '70%', bg: 'bg-[#3AA0FF]' },
  { label: '+60m', height: '94%', bg: 'bg-[#78008F]' },
] as const;

const SYSTEM_CHECKLIST = [
  { label: 'Multi-horizon speed & anomaly checks active', done: true },
  { label: 'Hybrid RAG safety regulations corpus ready', done: true },
  { label: 'Loop-detector GPS geocoding pending (0/532)', done: false },
] as const;

/**
 * Tilted (-2deg) Memphis browser-chrome showcase combining the ROADGUARD
 * multi-lane city road illustration, illustrative horizon bar profile,
 * system status checklist, and floating telemetry cards.
 */
export default function HeroRoadVisual() {
  return (
    <div className="relative mx-auto w-full max-w-[570px] py-6">
      {/* Main Tilted Browser-Chrome Showcase Card */}
      <div className="relative overflow-hidden rounded-[22px] border-[3px] border-[#17140D] bg-white shadow-[8px_8px_0_0_#17140D] transition-transform duration-200 lg:-rotate-2 lg:hover:rotate-0">
        {/* Browser Chrome Bar */}
        <div className="flex items-center justify-between gap-2 border-b-[2.5px] border-[#17140D] bg-[#FBF7EE] px-4 py-2.5">
          <div className="flex items-center gap-1.5" aria-hidden="true">
            <span className="h-3 w-3 rounded-full border-[2px] border-[#17140D] bg-[#FF5B57]" />
            <span className="h-3 w-3 rounded-full border-[2px] border-[#17140D] bg-[#FFC531]" />
            <span className="h-3 w-3 rounded-full border-[2px] border-[#17140D] bg-[#12B3A4]" />
          </div>
          <span className="rg-font-display truncate text-xs font-extrabold text-[#17140D]">
            ROADGUARD · Corridor Monitor
          </span>
          <span className="rounded-full border-[1.5px] border-[#17140D] bg-[#12B3A4] px-2.5 py-0.5 text-[10px] font-extrabold text-[#17140D]">
            Illustrative
          </span>
        </div>

        <div className="space-y-3 p-3.5">
          {/* City-Road + Location Pin Vector Illustration */}
          <svg
            viewBox="0 0 520 268"
            fill="none"
            role="img"
            aria-label="Illustration of a multi-lane city road monitored by ROADGUARD sensors and location marker"
            className="block h-auto w-full rounded-[14px] border-2 border-[#17140D] bg-[#FBF7EE]"
          >
            <rect x="0" y="0" width="520" height="268" fill="#FBF7EE" />
            <rect x="16" y="14" width="126" height="58" rx="10" fill="#DAF5F2" stroke="#17140D" strokeWidth="2" />
            <rect x="378" y="14" width="126" height="58" rx="10" fill="#EBE8FC" stroke="#17140D" strokeWidth="2" />
            <rect x="16" y="196" width="126" height="58" rx="10" fill="#FFF3CC" stroke="#17140D" strokeWidth="2" />
            <rect x="378" y="196" width="126" height="58" rx="10" fill="#DCEFFF" stroke="#17140D" strokeWidth="2" />

            {/* Urban motifs */}
            <circle cx="52" cy="43" r="13" fill="#12B3A4" stroke="#17140D" strokeWidth="2" />
            <circle cx="88" cy="39" r="10" fill="#FFC531" stroke="#17140D" strokeWidth="2" />
            <rect x="406" y="26" width="30" height="34" rx="6" fill="#6B5BE6" stroke="#17140D" strokeWidth="2" />
            <rect x="448" y="32" width="32" height="28" rx="6" fill="#FFFFFF" stroke="#17140D" strokeWidth="2" />
            <rect x="34" y="208" width="42" height="34" rx="6" fill="#FFFFFF" stroke="#17140D" strokeWidth="2" />
            <circle cx="110" cy="225" r="13" fill="#12B3A4" stroke="#17140D" strokeWidth="2" />
            <rect x="396" y="208" width="36" height="32" rx="6" fill="#3AA0FF" stroke="#17140D" strokeWidth="2" />
            <circle cx="468" cy="225" r="13" fill="#FFC531" stroke="#17140D" strokeWidth="2" />

            {/* Horizontal Multi-Lane Road & Vertical Crossroad */}
            <rect x="0" y="84" width="520" height="100" fill="#2E2920" stroke="#17140D" strokeWidth="2.5" />
            <rect x="196" y="0" width="128" height="268" fill="#2E2920" stroke="#17140D" strokeWidth="2.5" />
            <rect x="196" y="84" width="128" height="100" fill="#2E2920" />

            {/* Crosswalks */}
            {[94, 114, 134, 154, 172].map((y) => (
              <rect key={`cw-l-${y}`} x="174" y={y} width="16" height="8" rx="2" fill="#F5EFE2" />
            ))}
            {[94, 114, 134, 154, 172].map((y) => (
              <rect key={`cw-r-${y}`} x="330" y={y} width="16" height="8" rx="2" fill="#F5EFE2" />
            ))}

            {/* Median & Lane Lines */}
            <line x1="0" y1="134" x2="164" y2="134" stroke="#FFC531" strokeWidth="3.5" />
            <line x1="356" y1="134" x2="520" y2="134" stroke="#FFC531" strokeWidth="3.5" />
            <line x1="260" y1="0" x2="260" y2="72" stroke="#FFC531" strokeWidth="3.5" />
            <line x1="260" y1="196" x2="260" y2="268" stroke="#FFC531" strokeWidth="3.5" />

            <line x1="0" y1="109" x2="162" y2="109" stroke="#F5EFE2" strokeWidth="2" strokeDasharray="10 10" />
            <line x1="0" y1="159" x2="162" y2="159" stroke="#F5EFE2" strokeWidth="2" strokeDasharray="10 10" />
            <line x1="358" y1="109" x2="520" y2="109" stroke="#F5EFE2" strokeWidth="2" strokeDasharray="10 10" />
            <line x1="358" y1="159" x2="520" y2="159" stroke="#F5EFE2" strokeWidth="2" strokeDasharray="10 10" />

            {/* Vector Vehicles */}
            <g>
              <rect x="34" y="144" width="54" height="20" rx="7" fill="#FF5B57" stroke="#17140D" strokeWidth="2" />
              <rect x="46" y="148" width="24" height="12" rx="4" fill="#FBF7EE" stroke="#17140D" strokeWidth="1.5" />
            </g>
            <g>
              <rect x="412" y="94" width="52" height="20" rx="7" fill="#12B3A4" stroke="#17140D" strokeWidth="2" />
              <rect x="424" y="98" width="24" height="12" rx="4" fill="#FBF7EE" stroke="#17140D" strokeWidth="1.5" />
            </g>
            <g>
              <rect x="382" y="146" width="74" height="22" rx="7" fill="#FFC531" stroke="#17140D" strokeWidth="2" />
              <rect x="394" y="150" width="15" height="14" rx="3" fill="#FFFFFF" stroke="#17140D" strokeWidth="1.5" />
              <rect x="415" y="150" width="15" height="14" rx="3" fill="#FFFFFF" stroke="#17140D" strokeWidth="1.5" />
              <rect x="436" y="150" width="12" height="14" rx="3" fill="#17140D" />
            </g>
            <g>
              <rect x="218" y="14" width="24" height="44" rx="7" fill="#3AA0FF" stroke="#17140D" strokeWidth="2" />
              <rect x="222" y="34" width="16" height="14" rx="4" fill="#FBF7EE" stroke="#17140D" strokeWidth="1.5" />
            </g>
            <g>
              <rect x="278" y="210" width="24" height="44" rx="7" fill="#6B5BE6" stroke="#17140D" strokeWidth="2" />
              <rect x="282" y="218" width="16" height="14" rx="4" fill="#FBF7EE" stroke="#17140D" strokeWidth="1.5" />
            </g>

            {/* Central Location Marker */}
            <circle cx="260" cy="134" r="34" fill="#78008F" fillOpacity="0.22" stroke="#78008F" strokeWidth="2" strokeDasharray="5 5" />
            <circle cx="260" cy="134" r="20" fill="#FFFFFF" fillOpacity="0.92" stroke="#17140D" strokeWidth="2" />
            <g className="rg-bob" style={{ transformOrigin: '260px 134px' }}>
              <path
                d="M260 92C246 92 234 103 234 118C234 137 260 158 260 158C260 158 286 137 286 118C286 103 274 92 260 92Z"
                fill="#78008F"
                stroke="#17140D"
                strokeWidth="3"
                strokeLinejoin="round"
              />
              <circle cx="260" cy="118" r="9" fill="#FFC531" stroke="#17140D" strokeWidth="2.5" />
            </g>
          </svg>

          {/* Bottom Split: Outlined 6-Bar Profile + 3-Row System Checklist */}
          <div className="grid gap-3 sm:grid-cols-2">
            {/* 6-Bar Memphis Chart Panel */}
            <div className="rounded-[14px] border-2 border-[#17140D] bg-[#FBF7EE] p-3">
              <div className="mb-2 flex items-center justify-between gap-2">
                <span className="rg-font-display text-[0.74rem] font-extrabold text-[#17140D]">
                  Horizon Profile
                </span>
                <span className="rounded-full border border-[#17140D] bg-[#DAF5F2] px-2 py-0.5 text-[10px] font-bold text-[#17140D]">
                  Demo
                </span>
              </div>
              <div className="flex h-16 items-end gap-1.5" aria-hidden="true">
                {ILLUSTRATIVE_HORIZON_BARS.map((bar) => (
                  <div key={bar.label} className="flex h-full flex-1 flex-col items-center justify-end gap-1">
                    <div
                      className={`w-full rounded-t-[6px] border-2 border-[#17140D] ${bar.bg}`}
                      style={{ height: bar.height }}
                    />
                  </div>
                ))}
              </div>
            </div>

            {/* 3-Item Outlined Checklist */}
            <div className="space-y-1.5">
              {SYSTEM_CHECKLIST.map((item) => (
                <div
                  key={item.label}
                  className="flex items-center gap-2 rounded-[10px] border-2 border-[#17140D] bg-[#FBF7EE] px-2.5 py-1.5"
                >
                  <span
                    aria-hidden="true"
                    className={`inline-flex h-4 w-4 shrink-0 items-center justify-center rounded-[5px] border-[1.5px] border-[#17140D] ${
                      item.done ? 'bg-[#12B3A4] text-white' : 'bg-white'
                    }`}
                  >
                    {item.done ? <Check size={11} strokeWidth={3} /> : null}
                  </span>
                  <span className="truncate text-[0.7rem] font-semibold text-[#17140D]">
                    {item.label}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Floating Signal Cards: tidy wrapping row on mobile, inset corner overlays on tablet, overhanging accents on desktop */}
      <div className="mt-3 flex flex-wrap gap-2.5 sm:mt-0 sm:block">
        {/* Floating Card 1: Traffic Analytics (top-left) */}
        <div className="rg-bob relative z-20 inline-flex items-center gap-2.5 rounded-[14px] border-[2.5px] border-[#17140D] bg-white px-3.5 py-2 shadow-[4px_4px_0_0_#17140D] sm:absolute sm:left-2 sm:top-0 lg:-left-6">
          <span className="rg-icon-chip rg-icon-chip-sm rg-icon-chip-teal">
            <TrendingUp size={15} />
          </span>
          <div className="leading-tight">
            <div className="rg-font-display text-[0.76rem] font-bold text-[#17140D]">
              Traffic Analytics
            </div>
            <div className="text-[0.68rem] font-medium text-[#524B40]">
              Multi-horizon forecasts
            </div>
          </div>
        </div>

        {/* Floating Card 2: Accident Alert (top-right) */}
        <div className="rg-drift relative z-20 inline-flex items-center gap-2.5 rounded-[14px] border-[2.5px] border-[#17140D] bg-[#FFE4E3] px-3.5 py-2 shadow-[4px_4px_0_0_#17140D] sm:absolute sm:right-2 sm:top-16 lg:-right-4">
          <span className="rg-icon-chip rg-icon-chip-sm rg-icon-chip-coral">
            <AlertTriangle size={15} />
          </span>
          <div className="leading-tight">
            <div className="rg-font-display text-[0.76rem] font-bold text-[#17140D]">
              Accident Alerts
            </div>
            <div className="text-[0.68rem] font-medium text-[#6E100E]">
              Risk &amp; anomaly signals
            </div>
          </div>
        </div>

        {/* Floating Card 3: Weather Signal (bottom-left) */}
        <div className="rg-bob relative z-20 inline-flex items-center gap-2.5 rounded-[14px] border-[2.5px] border-[#17140D] bg-[#DCEFFF] px-3.5 py-2 shadow-[4px_4px_0_0_#17140D] sm:absolute sm:-bottom-1 sm:left-2 lg:-left-5">
          <span className="rg-icon-chip rg-icon-chip-sm rg-icon-chip-sky">
            <CloudRain size={15} />
          </span>
          <div className="leading-tight">
            <div className="rg-font-display text-[0.76rem] font-bold text-[#17140D]">
              Weather Context
            </div>
            <div className="text-[0.68rem] font-medium text-[#0B3F75]">
              Road condition factors
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
