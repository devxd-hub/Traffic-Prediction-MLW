'use client';

import { formatShortUtcTime } from '../../lib/trafficSeries';
import type { AnomalyEvent } from '../../types/roadguard';
import { DataCard, EmptyState, ErrorState, LoadingState, StatusBadge, toneFromStatus } from '../../components/ui';

export default function AlertList({
  events,
  loading,
  error,
}: {
  events: AnomalyEvent[];
  loading?: boolean;
  error?: string | null;
}) {
  return (
    <DataCard tone="white">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <div className="panel-title">Detected Traffic Anomalies</div>
          <div className="panel-subtitle">
            Unsupervised statistical deviations (is_confirmed_incident = false — never confirmed crashes).
          </div>
        </div>
        <StatusBadge tone="neutral">{events.length} event(s)</StatusBadge>
      </div>

      <div className="mt-3">
        {loading ? (
          <LoadingState message="Loading anomaly events from backend..." />
        ) : error ? (
          <ErrorState title="Anomaly feed unavailable" message={error} />
        ) : events.length === 0 ? (
          <EmptyState
            title="No stored anomaly events"
            message="No persisted anomaly events matched the query. Score a sensor slice to inspect detections."
          />
        ) : (
          events.map((ev) => {
            const ts = ev.event_timestamp_utc ?? ev.timestamp;
            const isOutage = ev.detection_status === 'SENSOR_OUTAGE_EXCLUDED';
            const isFlagged =
              ev.detection_status === 'STATISTICAL_ANOMALY' ||
              ev.detection_status === 'POSSIBLE_TRAFFIC_DISRUPTION';
            const roadLabel = ev.road_id ?? ev.road_segment_id ?? 'Unmapped (0/532 geocoded)';
            const methodLabel = ev.model_name ? ev.model_name.replaceAll('_', ' ') : 'IsolationForest';
            const versionLabel = ev.model_version ?? 'v1';

            return (
              <div className="alert-row" key={ev.event_id}>
                <span className={`alert-bullet ${isFlagged ? 'coral' : ''}`} aria-hidden="true" />
                <div className="min-w-0 flex-1 space-y-1">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <StatusBadge tone={toneFromStatus(ev.detection_status)} dot>
                        {ev.detection_status}
                      </StatusBadge>
                      <strong className="text-[var(--rg-charcoal)]">
                        Sensor {ev.sensor_id} ({ev.dataset_id})
                      </strong>
                    </div>
                    <span className="text-[11px] font-medium text-[var(--rg-ink-muted)]">
                      Unconfirmed signal (not a crash)
                    </span>
                  </div>

                  <div className="flex flex-wrap gap-x-4 gap-y-0.5 text-xs text-[var(--rg-ink-muted)]">
                    <span>
                      Score:{' '}
                      <strong className="rg-tabular text-[var(--rg-charcoal)]">
                        {isOutage || ev.anomaly_score === null
                          ? 'Excluded (Sensor Outage)'
                          : ev.anomaly_score.toFixed(4)}
                      </strong>{' '}
                      (threshold {ev.detection_threshold})
                    </span>
                    <span>Road: {roadLabel}</span>
                    <span>
                      Method: <strong className="text-[var(--rg-charcoal)]">{methodLabel}</strong> ({versionLabel})
                    </span>
                  </div>

                  <small>Detection Timestamp: {formatShortUtcTime(ts)}</small>
                </div>
              </div>
            );
          })
        )}
      </div>
    </DataCard>
  );
}
