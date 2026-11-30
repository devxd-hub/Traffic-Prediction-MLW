'use client';

import Sidebar from './Sidebar';
import Topbar from './Topbar';
import { Activity, Car, AlertTriangle, ShieldCheck } from 'lucide-react';

export default function Home() {
  return (
    <div className="dashboard-shell">
      <Sidebar />
      <div className="main-area">
        <Topbar />
        <main className="content">
          <div className="page-heading">
            <div>
              <h1>Traffic & Safety Overview</h1>
              <p>Real-time corridor analytics, congestion trends, and incident risk indicators.</p>
            </div>
            <div className="tag">Live Monitoring Active</div>
          </div>

          {/* 4 Metric Cards */}
          <div className="grid-metrics">
            <div className="panel">
              <div className="metric-top">
                <span className="panel-title">Avg Flow Speed</span>
                <div className="metric-icon">
                  <Activity size={18} />
                </div>
              </div>
              <div className="metric-value">54.2 km/h</div>
              <div className="metric-foot">
                <span className="trend">+3.4%</span> vs last hour
              </div>
            </div>

            <div className="panel">
              <div className="metric-top">
                <span className="panel-title">Active Vehicles</span>
                <div className="metric-icon">
                  <Car size={18} />
                </div>
              </div>
              <div className="metric-value">14,820</div>
              <div className="metric-foot">
                <span className="trend warn">+12%</span> congestion buildup
              </div>
            </div>

            <div className="panel">
              <div className="metric-top">
                <span className="panel-title">Incident Alerts</span>
                <div className="metric-icon">
                  <AlertTriangle size={18} />
                </div>
              </div>
              <div className="metric-value">6 Active</div>
              <div className="metric-foot">
                <span className="trend warn">2 High Severity</span> in sector 4
              </div>
            </div>

            <div className="panel">
              <div className="metric-top">
                <span className="panel-title">Safety Index</span>
                <div className="metric-icon">
                  <ShieldCheck size={18} />
                </div>
              </div>
              <div className="metric-value">88.4%</div>
              <div className="metric-foot">
                <span className="trend">+1.2%</span> compliance rate
              </div>
            </div>
          </div>

          {/* Main Grid: Graph + Risk Score */}
          <div className="main-grid">
            <div className="panel">
              <div className="panel-title">Corridor Traffic Density & Speed</div>
              <div className="panel-subtitle">Sensor network telemetry (METR-LA / PEMS-BAY Feed)</div>
              <div className="chart-wrap flex flex-col justify-end">
                <div className="h-44 w-full flex items-end gap-2 pt-6">
                  {[45, 52, 58, 62, 55, 48, 42, 38, 50, 64, 70, 68, 59, 53, 49, 56, 61, 65, 58, 52].map((val, idx) => (
                    <div key={idx} className="flex-1 flex flex-col items-center gap-1.5 h-full justify-end">
                      <div
                        className="w-full rounded-t"
                        style={{
                          height: `${val}%`,
                          backgroundColor: val > 60 ? 'var(--lime)' : 'var(--amber)',
                          opacity: 0.85
                        }}
                      />
                    </div>
                  ))}
                </div>
                <div className="legend mt-4">
                  <span>Optimal Speed Flow (&gt;50 km/h)</span>
                  <span className="before:!bg-[var(--amber)]">Congested Speed Window (&lt;50 km/h)</span>
                </div>
              </div>
            </div>

            <div className="panel">
              <div className="panel-title">Predicted Risk Level</div>
              <div className="panel-subtitle">ML accident probability assessment</div>
              <div className="risk-score">62<span className="text-xl font-normal text-muted"> / 100</span></div>
              <div className="risk-bar">
                <span></span>
              </div>
              <div className="risk-caption">
                Moderate Risk. Wet pavement and sudden deceleration clusters detected along junction corridors.
              </div>
            </div>
          </div>

          {/* Lower Grid: Incident Feed */}
          <div className="lower-grid">
            <div className="panel">
              <div className="panel-title">Recent Corridor Incidents & Traffic Violations</div>
              <div className="panel-subtitle">Automated road monitoring logs</div>
              <div className="mt-2">
                <div className="alert-row">
                  <div className="alert-bullet red" />
                  <div>
                    <strong>Collision Alert — Outer Ring Road (Km 14.2)</strong>
                    <small>Two-vehicle sideswipe reported. Emergency services notified. Expected delay: 18 min.</small>
                  </div>
                </div>
                <div className="alert-row">
                  <div className="alert-bullet" />
                  <div>
                    <strong>Heavy Slowdown — North Expressway Interchange</strong>
                    <small>High vehicle density bottleneck detected by sensor node 402.</small>
                  </div>
                </div>
                <div className="alert-row">
                  <div className="alert-bullet" />
                  <div>
                    <strong>Overspeeding Cluster — Highway Corridor West</strong>
                    <small>Repeated speed violations recorded above 90 km/h threshold.</small>
                  </div>
                </div>
              </div>
            </div>

            <div className="panel flex flex-col justify-between">
              <div>
                <div className="panel-title">System Status</div>
                <div className="panel-subtitle">Model and dataset ingestion</div>
                <div className="mt-4 space-y-2 text-xs text-muted">
                  <div className="flex justify-between py-1 border-b border-[var(--line)]">
                    <span>Dataset Feeds</span>
                    <span className="text-[var(--lime)]">METR-LA / PEMS-BAY Loaded</span>
                  </div>
                  <div className="flex justify-between py-1 border-b border-[var(--line)]">
                    <span>Prediction Engine</span>
                    <span className="text-[var(--lime)]">Online</span>
                  </div>
                  <div className="flex justify-between py-1 border-b border-[var(--line)]">
                    <span>Telemetric Refresh</span>
                    <span>Every 30s</span>
                  </div>
                </div>
              </div>
              <div className="footer-note">
                RoadGuard AI Traffic Intelligence Prototype
              </div>
            </div>
          </div>
        </main>
      </div>
    </div>
  );
}
