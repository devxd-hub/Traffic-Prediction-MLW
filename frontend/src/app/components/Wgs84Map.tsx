'use client';

import { useMemo, useState } from 'react';
import { MapPin } from 'lucide-react';
import { ROADGUARD_PALETTE } from '../../styles/design-system';
import type { GeoRoadRiskHotspot, RiskHotspotsData } from '../../types/roadguard';
import { DataCard, EmptyState, ErrorState, LoadingState, StatusBadge } from '../../components/ui';

interface PointItem {
  id: string;
  label: string;
  lat: number;
  lon: number;
  kind: 'predicted_only' | 'confirmed_history' | 'road_only' | 'accident_point';
  hotspot?: GeoRoadRiskHotspot;
  raw?: Record<string, unknown>;
}

export default function Wgs84Map({
  data,
  loading,
  error,
}: {
  data: RiskHotspotsData | null;
  loading?: boolean;
  error?: string | null;
}) {
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const points: PointItem[] = useMemo(() => {
    if (!data) return [];
    const list: PointItem[] = data.hotspots.map((h) => ({
      id: `road:${h.road_id}`,
      label: h.road_name || h.road_id,
      lat: h.centroid_lat,
      lon: h.centroid_lon,
      kind: h.is_confirmed_accident_location
        ? 'confirmed_history'
        : h.predicted_risk
          ? 'predicted_only'
          : 'road_only',
      hotspot: h,
    }));

    data.nearby_recorded_accidents.forEach((acc, idx) => {
      const lat = typeof acc.latitude === 'number' ? acc.latitude : null;
      const lon = typeof acc.longitude === 'number' ? acc.longitude : null;
      if (lat !== null && lon !== null) {
        list.push({
          id: `acc:${String(acc.accident_id ?? idx)}`,
          label: String(acc.source_record_key ?? acc.city_or_state ?? 'Recorded Accident'),
          lat,
          lon,
          kind: 'accident_point',
          raw: acc,
        });
      }
    });
    return list;
  }, [data]);

  const projected = useMemo(() => {
    if (points.length === 0) return { items: [], minLat: 0, maxLat: 0, minLon: 0, maxLon: 0 };
    const lats = points.map((p) => p.lat);
    const lons = points.map((p) => p.lon);
    const minLat = Math.min(...lats);
    const maxLat = Math.max(...lats);
    const minLon = Math.min(...lons);
    const maxLon = Math.max(...lons);
    const latSpan = Math.max(0.01, maxLat - minLat);
    const lonSpan = Math.max(0.01, maxLon - minLon);

    const width = 560;
    const height = 260;
    const pad = 34;

    const items = points.map((p) => {
      const x = pad + ((p.lon - minLon) / lonSpan) * (width - pad * 2);
      const y = height - pad - ((p.lat - minLat) / latSpan) * (height - pad * 2);
      return { ...p, x, y };
    });
    return { items, minLat, maxLat, minLon, maxLon };
  }, [points]);

  const selected =
    projected.items.find((p) => p.id === selectedId) ?? projected.items[0] ?? null;

  return (
    <DataCard tone="white">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="panel-title flex items-center gap-2">
            <MapPin size={16} className="text-[var(--rg-coral)]" aria-hidden="true" />
            WGS84 Spatial Corridor Map (SRID 4326)
          </div>
          <div className="panel-subtitle">
            Strict separation of model predicted risk vs. verified historical crash records.
          </div>
        </div>
        {data ? (
          <StatusBadge tone="neutral">
            SRID {data.srid} · {data.query_mode} · {data.total_road_hotspots} road(s)
          </StatusBadge>
        ) : null}
      </div>

      <div className="mt-3">
        {loading ? (
          <LoadingState message="Querying geospatial road segments & crash records..." />
        ) : error ? (
          <ErrorState title="Spatial map query failed" message={error} />
        ) : !data ? (
          <EmptyState
            title="Submit a WGS84 bounding box or radius query"
            message="Use latitude/longitude or min/max WGS84 bounds to inspect mapped spatial records."
          />
        ) : projected.items.length === 0 ? (
          <EmptyState
            title="No geocoded records in queried region"
            message="Zero spatial records matched the WGS84 coordinates in this query."
            notes={data.coverage_notes}
          />
        ) : (
          <div className="space-y-3">
            <div className="overflow-hidden rounded-[16px] border-2 border-[#17140D] bg-[var(--rg-cream-elevated)] p-2 shadow-[3px_3px_0_0_#17140D]">
              <svg
                viewBox="0 0 560 260"
                role="img"
                aria-label="WGS84 coordinate map of road segments and recorded accidents"
                className="h-64 w-full"
              >
                {[65, 130, 195].map((gy) => (
                  <line
                    key={gy}
                    x1={20}
                    y1={gy}
                    x2={540}
                    y2={gy}
                    stroke={ROADGUARD_PALETTE.chart.gridLine}
                    strokeDasharray="4 4"
                  />
                ))}
                {[140, 280, 420].map((gx) => (
                  <line
                    key={gx}
                    x1={gx}
                    y1={20}
                    x2={gx}
                    y2={240}
                    stroke={ROADGUARD_PALETTE.chart.gridLine}
                    strokeDasharray="4 4"
                  />
                ))}

                <text x={24} y={248} fill={ROADGUARD_PALETTE.chart.axisLabel} fontSize={10}>
                  Lon {projected.minLon.toFixed(4)}°..{projected.maxLon.toFixed(4)}°
                </text>
                <text x={395} y={16} fill={ROADGUARD_PALETTE.chart.axisLabel} fontSize={10}>
                  Lat {projected.minLat.toFixed(4)}°..{projected.maxLat.toFixed(4)}°
                </text>

                {projected.items.map((pt) => {
                  const isSel = selected?.id === pt.id;
                  const fill =
                    pt.kind === 'confirmed_history' || pt.kind === 'accident_point'
                      ? '#FF5B57'
                      : pt.kind === 'predicted_only'
                        ? '#78008F'
                        : '#12B3A4';
                  return (
                    <g
                      key={pt.id}
                      onClick={() => setSelectedId(pt.id)}
                      style={{ cursor: 'pointer' }}
                    >
                      {isSel ? (
                        <circle
                          cx={pt.x}
                          cy={pt.y}
                          r={13}
                          fill="none"
                          stroke={ROADGUARD_PALETTE.brand.charcoalBlack}
                          strokeWidth={2}
                        />
                      ) : null}
                      {pt.kind === 'predicted_only' ? (
                        <rect
                          x={pt.x - 6}
                          y={pt.y - 6}
                          width={12}
                          height={12}
                          transform={`rotate(45 ${pt.x} ${pt.y})`}
                          fill={fill}
                          stroke="#FFFFFF"
                          strokeWidth={1.5}
                        />
                      ) : (
                        <circle cx={pt.x} cy={pt.y} r={7} fill={fill} stroke="#FFFFFF" strokeWidth={1.5} />
                      )}
                      <text x={pt.x + 11} y={pt.y + 4} fill={ROADGUARD_PALETTE.brand.charcoalBlack} fontSize={10} fontWeight={600}>
                        {pt.label.slice(0, 26)}
                      </text>
                    </g>
                  );
                })}
              </svg>
            </div>

            <div className="flex flex-wrap gap-4 text-[11px] font-medium text-[var(--rg-ink-muted)]">
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block h-2.5 w-2.5 rotate-45 border border-[#17140D] bg-[#78008F]" aria-hidden="true" />
                Predicted Risk Only (Not Confirmed Crash)
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block h-2.5 w-2.5 rounded-full border border-[#17140D] bg-[#FF5B57]" aria-hidden="true" />
                Verified Historical Crash Aggregate
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="inline-block h-2.5 w-2.5 rounded-full border border-[#17140D] bg-[#12B3A4]" aria-hidden="true" />
                Mapped Road Segment
              </span>
            </div>

            {selected ? (
              <div className="rounded-[14px] border-2 border-[#17140D] bg-[var(--rg-cream-elevated)] p-3 text-xs shadow-[2px_2px_0_0_#17140D]">
                {selected.hotspot ? (
                  <div className="grid gap-2 sm:grid-cols-2">
                    <div>
                      <div className="font-bold text-[var(--rg-charcoal)]">
                        {selected.hotspot.road_name || selected.hotspot.road_id}
                      </div>
                      <div className="mt-1 font-mono text-[11px] text-[var(--rg-ink-muted)]">
                        road_id: {selected.hotspot.road_id} · region: {selected.hotspot.region_name}
                      </div>
                      <div className="mt-1 text-[11px] text-[var(--rg-ink-muted)]">
                        WGS84: {selected.hotspot.centroid_lat.toFixed(5)}, {selected.hotspot.centroid_lon.toFixed(5)}
                        {selected.hotspot.distance_m !== null
                          ? ` · Distance: ${selected.hotspot.distance_m.toFixed(1)} m`
                          : ''}
                      </div>
                    </div>
                    <div className="space-y-1 text-[11px]">
                      <div>
                        <strong className="text-[var(--rg-charcoal)]">Model Predicted Risk:</strong>{' '}
                        {selected.hotspot.predicted_risk
                          ? `${String(selected.hotspot.predicted_risk.predicted_value)} (${String(selected.hotspot.predicted_risk.risk_category)})`
                          : 'None linked'}
                      </div>
                      <div>
                        <strong className="text-[var(--rg-coral)]">Historical Accident Record:</strong>{' '}
                        {selected.hotspot.historical_accident_summary
                          ? `${selected.hotspot.historical_accident_summary.total_accidents_reported} crash(es), ${selected.hotspot.historical_accident_summary.total_fatalities_reported} fatalitie(s)`
                          : 'None linked (predicted risk only)'}
                      </div>
                    </div>
                  </div>
                ) : (
                  <div>
                    <div className="font-bold text-[var(--rg-charcoal)]">
                      Recorded Crash Aggregate ({String(selected.raw?.coordinate_granularity ?? 'centroid')}): {selected.label}
                    </div>
                    <div className="mt-1 text-[11px] text-[var(--rg-ink-muted)]">
                      WGS84: {selected.lat.toFixed(5)}, {selected.lon.toFixed(5)} · Year:{' '}
                      {String(selected.raw?.report_year ?? '2024')} · Accidents:{' '}
                      {String(selected.raw?.accidents_count ?? 'N/A')} · Fatalities:{' '}
                      {String(selected.raw?.fatalities_count ?? 'N/A')} · Road ID:{' '}
                      <code>{selected.raw?.road_id ? String(selected.raw.road_id) : 'Null'}</code> · Source:{' '}
                      {String(selected.raw?.source_dataset ?? 'verified_record')}
                    </div>
                  </div>
                )}
              </div>
            ) : null}

            {data.coverage_notes.length > 0 ? (
              <div className="text-[11px] text-[var(--rg-ink-muted)]">{data.coverage_notes.join(' ')}</div>
            ) : null}
          </div>
        )}
      </div>
    </DataCard>
  );
}
