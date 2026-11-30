const alerts = [
  {
    level: 'red',
    title: 'High congestion window',
    detail: 'Example peak-period corridor illustration',
    time: 'Sample event',
  },
  {
    level: '',
    title: 'Sensor-data quality check',
    detail: 'Missing-data review suggested',
    time: 'Sample event',
  },
  {
    level: '',
    title: 'Road-safety insight',
    detail: 'Review speed and collision context together',
    time: 'Sample event',
  },
];

export default function AlertList() {
  return (
    <section className="panel">
      <div className="panel-title">Recent insights</div>
      <div className="panel-subtitle">Illustrative entries</div>
      {alerts.map((a, i) => (
        <div className="alert-row" key={i}>
          <span className={`alert-bullet ${a.level}`} />
          <div>
            <strong>{a.title}</strong>
            <small>{a.detail}</small>
            <small>{a.time}</small>
          </div>
        </div>
      ))}
    </section>
  );
}