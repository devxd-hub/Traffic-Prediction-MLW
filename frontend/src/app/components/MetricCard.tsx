import type { ReactNode } from 'react';

export default function MetricCard({
  title,
  value,
  foot,
  icon,
  trend,
}: {
  title: string;
  value: string;
  foot: string;
  icon: ReactNode;
  trend?: string;
}) {
  return (
    <section className="panel">
      <div className="metric-top">
        <div>
          <div className="panel-subtitle">{title}</div>
        </div>
        <div className="metric-icon">{icon}</div>
      </div>
      <div className="metric-value">{value}</div>
      <div className="metric-foot">
        {trend && <span className="trend">{trend} </span>}
        {foot}
      </div>
    </section>
  );
}