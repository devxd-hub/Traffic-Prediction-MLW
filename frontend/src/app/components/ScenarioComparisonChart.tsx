'use client';

import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ROADGUARD_PALETTE } from '../../styles/design-system';

export default function ScenarioComparisonChart({
  baselineValue,
  scenarioValue,
  unitLabel,
}: {
  baselineValue: number | null;
  scenarioValue: number | null;
  unitLabel: string;
}) {
  if (baselineValue === null || scenarioValue === null) {
    return null;
  }

  const data = [
    { name: 'Baseline', value: baselineValue, fill: ROADGUARD_PALETTE.brand.charcoalBlack },
    { name: 'Hypothetical', value: scenarioValue, fill: ROADGUARD_PALETTE.brand.coralRed },
  ];

  return (
    <div className="rounded-xl border border-[var(--rg-border-default)] bg-[var(--rg-cream-elevated)] p-3.5">
      <div className="mb-2 flex items-center justify-between text-xs">
        <span className="font-bold text-[var(--rg-charcoal)]">
          Baseline vs. Hypothetical Output ({unitLabel})
        </span>
        <span className="text-[11px] text-[var(--rg-ink-muted)]">
          Charcoal = Baseline · Coral = Simulated
        </span>
      </div>
      <div className="h-44 w-full">
        <ResponsiveContainer width="100%" height={168}>
          <BarChart data={data} margin={{ top: 8, right: 16, left: -10, bottom: 0 }} barSize={56}>
            <CartesianGrid stroke={ROADGUARD_PALETTE.chart.gridLine} strokeDasharray="3 3" vertical={false} />
            <XAxis
              dataKey="name"
              tick={{ fill: ROADGUARD_PALETTE.brand.charcoalBlack, fontSize: 12, fontWeight: 600 }}
              axisLine={{ stroke: ROADGUARD_PALETTE.surfaces.borderDefault }}
              tickLine={false}
            />
            <YAxis
              tick={{ fill: ROADGUARD_PALETTE.chart.axisLabel, fontSize: 11 }}
              axisLine={false}
              tickLine={false}
              width={56}
            />
            <Tooltip
              cursor={{ fill: 'rgba(32, 32, 32, 0.05)' }}
              contentStyle={{
                background: ROADGUARD_PALETTE.chart.tooltipBg,
                border: `1px solid ${ROADGUARD_PALETTE.brand.charcoalBlack}`,
                borderRadius: 10,
                color: ROADGUARD_PALETTE.chart.tooltipText,
                fontSize: 12,
              }}
            />
            <Bar dataKey="value" radius={[8, 8, 0, 0]} isAnimationActive={false}>
              {data.map((entry) => (
                <Cell key={entry.name} fill={entry.fill} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
