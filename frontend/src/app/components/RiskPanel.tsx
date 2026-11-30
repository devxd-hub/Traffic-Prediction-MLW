import { ShieldAlert } from 'lucide-react';

export default function RiskPanel() {
  return (
    <section className="panel">
      <div className="metric-top">
        <div>
          <div className="panel-title">Risk snapshot</div>
          <div className="panel-subtitle">Prototype indicator</div>
        </div>
        <div className="metric-icon">
          <ShieldAlert size={17} />
        </div>
      </div>
      <div className="risk-score">
        62 <span style={{ fontSize: 14 }}>/ 100</span>
      </div>
      <div className="risk-caption">Moderate — illustrative score</div>
      <div className="risk-bar">
        <span />
      </div>
      <div className="risk-caption">
        This is not a validated accident probability or prediction.
      </div>
      <div className="footer-note">
        Model output will appear here after the pipeline is connected and
        evaluated.
      </div>
    </section>
  );
}
