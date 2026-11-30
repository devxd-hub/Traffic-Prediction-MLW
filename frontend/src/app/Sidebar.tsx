'use client';

import { Activity, LayoutDashboard, Gauge, ShieldAlert, Database } from 'lucide-react';

const items = [
  { label: 'Overview', icon: LayoutDashboard },
  { label: 'Traffic Monitor', icon: Activity },
  { label: 'Risk Prediction', icon: ShieldAlert },
  { label: 'Accident Analytics', icon: Gauge },
  { label: 'Data & Insights', icon: Database },
];

export default function Sidebar() {
  return (
    <aside className="sidebar">
      <div className="brand">
        <span className="brand-mark">R</span>
        <div>
          <strong>ROADGUARD</strong>
          <small>Traffic intelligence</small>
        </div>
      </div>
      <div className="nav-label">WORKSPACE</div>
      <nav>
        {items.map(({ label, icon: Icon }, i) => (
          <a
            key={label}
            href="#"
            className={`nav-item ${i === 0 ? 'active' : ''}`}
          >
            <Icon size={18} />
            <span>{label}</span>
            {i === 0 && <span className="nav-dot" />}
          </a>
        ))}
      </nav>
      <div className="sidebar-bottom">
        <span className="status-pip" />
        Prototype mode
        <small>Illustrative data</small>
      </div>
    </aside>
  );
}
