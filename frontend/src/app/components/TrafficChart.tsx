'use client';

import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
} from 'recharts';

const data = [
  { time: '06:00', flow: 210, speed: 48 },
  { time: '08:00', flow: 380, speed: 31 },
  { time: '10:00', flow: 320, speed: 38 },
  { time: '12:00', flow: 290, speed: 41 },
  { time: '14:00', flow: 350, speed: 35 },
  { time: '16:00', flow: 430, speed: 28 },
  { time: '18:00', flow: 510, speed: 22 },
  { time: '20:00', flow: 330, speed: 37 },
  { time: '22:00', flow: 190, speed: 52 },
];

export default function TrafficChart() {
  return (
    <section className="panel">
      <div className="panel-title">Traffic flow trend</div>
      <div className="panel-subtitle">
        Illustrative hourly profile — not live sensor readings
      </div>
      <div className="chart-wrap">
        <ResponsiveContainer width="100%" height="100%">
          <AreaChart
            data={data}
            margin={{ top: 10, right: 8, left: -18, bottom: 0 }}
          >
            <defs>
              <linearGradient id="flowFill" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#84cc16" stopOpacity={0.25} />
                <stop offset="100%" stopColor="#84cc16" stopOpacity={0} />
              </linearGradient>
            </defs>
            <CartesianGrid
              stroke="#25313d"
              strokeDasharray="3 3"
              vertical={false}
            />
            <XAxis
              dataKey="time"
              tick={{ fill: '#8493a3', fontSize: 11 }}
              axisLine={false}
              tickLine={false}
            />
            <YAxis
              tick={{ fill: '#8493a3', fontSize: 11 }}
              axisLine={false}
              tickLine={false}
            />
            <Tooltip
              contentStyle={{
                background: '#111820',
                border: '1px solid #25313d',
                borderRadius: 8,
                color: '#e6edf3',
              }}
            />
            <Area
              type="monotone"
              dataKey="flow"
              stroke="#84cc16"
              strokeWidth={2}
              fill="url(#flowFill)"
            />
          </AreaChart>
        </ResponsiveContainer>
      </div>
      <div className="footer-note">
        Example values for UI development only. Replace with validated backend
        data.
      </div>
    </section>
  );
}