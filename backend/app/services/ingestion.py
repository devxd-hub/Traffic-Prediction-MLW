"""Reproducible Database Ingestion of Verified Supplied ROADGUARD Datasets (Phase 4).

Strictly ingests ONLY genuine repository datasets, real processed splits, real Group A model
inference/anomaly/SHAP outputs, and verified knowledge corpus metadata. Never fabricates data,
coordinates, road_id mappings, or confirmed crash incidents.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.core.config import PROJECT_ROOT
from backend.app.explainability import RoadguardExplainer, standardize_explanation
from backend.app.ml.accident_risk.inference import AccidentRiskRequest, REQUIRED_RAW_INPUT_FIELDS
from backend.app.ml.anomaly.events import AnomalyEventService
from backend.app.ml.anomaly.features import build_anomaly_feature_slice
from backend.app.ml.traffic.forecasting_config import ForecastingConfig
from backend.app.ml.traffic.forecasting_data import load_prepared_splits
from backend.app.ml.traffic.inference import ForecastRequest, TrafficForecastEngine
from backend.app.models.intelligence import AnomalyEvent, KnowledgeDocument, Prediction
from backend.app.models.telemetry import TrafficObservation
from backend.app.rag.chunking import DEFAULT_CHUNKS_DIR, load_chunks
from backend.app.services._storage_utils import normalize_utc_dt
from backend.app.services.accidents import (
    ingest_morth_city_risk_csv,
    ingest_morth_state_accidents_csv,
)
from backend.app.services.anomalies import save_anomaly_event
from backend.app.services.explanations import save_explanation
from backend.app.services.predictions import (
    save_accident_risk_prediction,
    save_traffic_forecast_prediction,
)


def ingest_traffic_test_windows(
    db: Session,
    *,
    steps_per_sensor: int = 48,
    datasets: Sequence[str] = ("metr_la", "pems_bay"),
) -> Dict[str, Any]:
    """Ingest contiguous held-out 5-min speed telemetry across all verified sensors (road_id=None)."""
    cfg = ForecastingConfig()
    summary: Dict[str, Any] = {"datasets": {}, "total_inserted": 0, "total_skipped_duplicates": 0}

    for ds in datasets:
        panel, splits, _ = load_prepared_splits(ds, cfg)
        start_idx = int(splits.val_end)
        end_idx = min(int(splits.total_timestamps), start_idx + max(1, int(steps_per_sensor)))

        window_ts = [normalize_utc_dt(pd.Timestamp(panel.timestamps[t]).isoformat(), "observed_at_utc") for t in range(start_idx, end_idx)]
        ts_min, ts_max = window_ts[0], window_ts[-1]
        existing_rows = db.execute(
            select(TrafficObservation.sensor_id, TrafficObservation.observed_at_utc).where(
                TrafficObservation.dataset_id == ds,
                TrafficObservation.observed_at_utc >= ts_min,
                TrafficObservation.observed_at_utc <= ts_max,
            )
        ).all()
        existing_keys = {
            (str(r[0]), normalize_utc_dt(r[1], "observed_at_utc"))
            for r in existing_rows
        }

        to_insert: List[TrafficObservation] = []
        skipped = 0
        speed_mat = panel.data[start_idx:end_idx, :, panel.speed_index]

        for s_idx, raw_sid in enumerate(panel.sensor_ids):
            sid = str(raw_sid)
            for rel_t, obs_dt in enumerate(window_ts):
                if (sid, obs_dt) in existing_keys:
                    skipped += 1
                    continue
                raw_val = speed_mat[rel_t, s_idx]
                spd: Optional[float] = float(raw_val) if np.isfinite(raw_val) else None
                outage = 1 if (spd is not None and spd == 0.0) else 0
                to_insert.append(
                    TrafficObservation(
                        dataset_id=ds,
                        sensor_id=sid,
                        road_id=None,
                        observed_at_utc=obs_dt,
                        traffic_speed_mph=spd,
                        measurement_unit="mph",
                        source_name=f"{ds}_test.npz",
                        is_outage_zero=outage,
                        latitude=None,
                        longitude=None,
                        metadata_json={
                            "sensor_index": int(s_idx),
                            "split": "test",
                            "road_id_status": "unmapped_coordinates_unavailable",
                        },
                    )
                )

        if to_insert:
            db.bulk_save_objects(to_insert)
            db.flush()

        summary["datasets"][ds] = {
            "sensors": len(panel.sensor_ids),
            "steps_per_sensor": len(window_ts),
            "start_utc": ts_min.isoformat(),
            "end_utc": ts_max.isoformat(),
            "inserted": len(to_insert),
            "skipped_duplicates": skipped,
            "road_id_mapped_count": 0,
        }
        summary["total_inserted"] += len(to_insert)
        summary["total_skipped_duplicates"] += skipped

    return summary


def ingest_supplied_accident_records(db: Session) -> Dict[str, Any]:
    """Ingest real MoRTH 2024 city and state crash records preserving road_id=None."""
    city_csv = PROJECT_ROOT / "datasets" / "processed" / "accident_risk" / "indian_city_annual_risk_profile.csv"
    state_acc_csv = PROJECT_ROOT / "datasets" / "processed" / "road-accidents-2024-states-road-accidents_geospatial.csv"
    state_fat_csv = PROJECT_ROOT / "datasets" / "processed" / "road-accidents-2024-states-fatalities_geospatial.csv"

    city_res = ingest_morth_city_risk_csv(db, city_csv)
    state_res = ingest_morth_state_accidents_csv(db, state_acc_csv, state_fat_csv)
    return {
        "cities": city_res,
        "states": state_res,
        "total_inserted": int(city_res["inserted"]) + int(state_res["inserted"]),
        "total_skipped": int(city_res["skipped_duplicates"]) + int(state_res["skipped_duplicates"]),
    }


def ingest_real_anomaly_detections(
    db: Session,
    *,
    max_scan_steps: int = 40,
) -> Dict[str, Any]:
    """Run Group A IsolationForest + TreeSHAP across real held-out slices and persist real events."""
    cfg = ForecastingConfig()
    explainer = RoadguardExplainer()

    inserted = 0
    skipped = 0
    statuses_seen: Dict[str, int] = {}
    targets_per_status = {
        "STATISTICAL_ANOMALY": 4,
        "POSSIBLE_TRAFFIC_DISRUPTION": 4,
        "SENSOR_OUTAGE_EXCLUDED": 2,
        "NORMAL": 2,
    }

    for ds in ("metr_la", "pems_bay"):
        spec = cfg.dataset_specs[ds]
        panel, splits, _ = load_prepared_splits(ds, cfg)
        svc = AnomalyEventService(dataset_id=ds, model_id="isolation_forest")
        bundle = svc.load()
        stats = bundle["baseline_stats"]

        start_abs = splits.val_end + cfg.history_window_steps
        end_abs = min(splits.total_timestamps, start_abs + max(10, int(max_scan_steps)))
        feat_sl, _, clean_tr = build_anomaly_feature_slice(
            panel, start_abs, end_abs, stats, spec.sampling_interval_minutes, spec.zero_is_missing
        )
        n_steps, n_sensors, n_feats = feat_sl.shape
        flat = feat_sl.reshape(-1, n_feats)
        sids = [str(panel.sensor_ids[i % n_sensors]) for i in range(flat.shape[0])]
        tss = [pd.Timestamp(panel.timestamps[start_abs + (i // n_sensors)]) for i in range(flat.shape[0])]
        spds = [float(panel.data[start_abs + (i // n_sensors), i % n_sensors, panel.speed_index]) for i in range(flat.shape[0])]
        chgs = [
            float((flat[i, 1] * stats.raw_stds[1]) + stats.raw_means[1]) if clean_tr[i // n_sensors, i % n_sensors] else None
            for i in range(flat.shape[0])
        ]
        all_evs = svc.score_and_format_events(
            feature_matrix=flat,
            sensor_ids=sids,
            timestamps=tss,
            observed_speeds_mph=spds,
            clean_speed_changes_mph=chgs,
        )

        existing_anoms = {
            (str(r[0]), str(r[1]), normalize_utc_dt(r[2], "event_timestamp_utc"))
            for r in db.execute(
                select(AnomalyEvent.dataset_id, AnomalyEvent.sensor_id, AnomalyEvent.event_timestamp_utc).where(
                    AnomalyEvent.dataset_id == ds
                )
            ).all()
        }

        captured_per_status: Dict[str, int] = {}
        seen_sensors: set[str] = set()
        for idx, ev in enumerate(all_evs):
            st = str(ev.detection_status)
            cap = targets_per_status.get(st, 2)
            if captured_per_status.get(st, 0) >= cap:
                continue
            if ev.sensor_id in seen_sensors and captured_per_status.get(st, 0) >= 1:
                continue
            captured_per_status[st] = captured_per_status.get(st, 0) + 1
            seen_sensors.add(ev.sensor_id)

            ev_ts = normalize_utc_dt(ev.timestamp, "event_timestamp_utc")
            if (ds, str(ev.sensor_id), ev_ts) in existing_anoms:
                statuses_seen[st] = statuses_seen.get(st, 0) + 1
                skipped += 1
                continue

            ev_dict = ev.to_dict()
            res_save = save_anomaly_event(db, ev_dict, on_duplicate="skip")
            statuses_seen[st] = statuses_seen.get(st, 0) + 1
            if res_save["status"] == "INSERTED":
                existing_anoms.add((ds, str(ev.sensor_id), ev_ts))
                inserted += 1
                if st != "SENSOR_OUTAGE_EXCLUDED":
                    local_exp = explainer.explain_anomaly_local(ev, flat[idx].tolist(), top_k=5)
                    std = standardize_explanation(local_exp, top_k=5, prediction_reference=ev_dict)
                    save_explanation(
                        db,
                        {**std.to_rag_summary(), "method": "TreeSHAP"},
                        anomaly_event_id=ev.event_id,
                        on_duplicate="skip",
                    )
            else:
                skipped += 1

    return {"inserted": inserted, "skipped_duplicates": skipped, "status_breakdown": statuses_seen}


def ingest_real_baseline_predictions(db: Session, *, risk_sample_count: int = 5) -> Dict[str, Any]:
    """Persist genuine Group A XGBoost traffic forecasts and dataset-backed risk/SHAP evaluations."""
    cfg = ForecastingConfig()
    fc_engine = TrafficForecastEngine(supported_horizons=(15, 30, 60))
    explainer = RoadguardExplainer()
    fc_inserted = 0
    fc_skipped = 0
    rk_inserted = 0
    rk_skipped = 0

    existing_fc = {
        (
            str(r[0]),
            str(r[1]),
            int(r[2] or 0),
            normalize_utc_dt(r[3], "forecast_timestamp_utc") if r[3] is not None else None,
        )
        for r in db.execute(
            select(
                Prediction.dataset_id,
                Prediction.sensor_id,
                Prediction.horizon_minutes,
                Prediction.forecast_timestamp_utc,
            ).where(Prediction.domain == "traffic_forecasting")
        ).all()
    }

    for ds, sid, horizons in (
        ("metr_la", "773869", (15, 30, 60)),
        ("metr_la", "767541", (15,)),
        ("pems_bay", "400001", (15, 30)),
    ):
        panel, splits, _ = load_prepared_splits(ds, cfg)
        bundle = fc_engine.load_dataset(ds)
        s_idx = bundle.sensor_index_map[sid]
        origin_idx = splits.val_end + (cfg.history_window_steps - 1)
        hist_start = origin_idx - cfg.history_window_steps + 1
        speed_mat = panel.data[:, s_idx, panel.speed_index]
        obs = [
            {
                "timestamp": pd.Timestamp(panel.timestamps[t]).isoformat(),
                "traffic_speed": float(speed_mat[t]) if np.isfinite(speed_mat[t]) else None,
            }
            for t in range(hist_start, origin_idx + 1)
        ]
        for h in horizons:
            pred = fc_engine.predict(
                ForecastRequest(
                    dataset_id=ds,
                    sensor_id=sid,
                    forecast_horizon_minutes=h,
                    historical_observations=obs,
                )
            )
            p_dict = pred.to_dict()
            f_ts = (
                normalize_utc_dt(p_dict["forecast_timestamp"], "forecast_timestamp_utc")
                if p_dict.get("forecast_timestamp")
                else None
            )
            if (ds, sid, int(h), f_ts) in existing_fc:
                fc_skipped += 1
                continue
            res = save_traffic_forecast_prediction(
                db,
                p_dict,
                input_payload={"dataset_id": ds, "sensor_id": sid, "horizon_minutes": h, "test_index": 0},
                is_hypothetical=False,
                on_duplicate="skip",
            )
            if res["status"] == "INSERTED":
                existing_fc.add((ds, sid, int(h), f_ts))
                fc_inserted += 1
            else:
                fc_skipped += 1

    existing_risk_record_ids = {
        str((r.input_payload_json or {}).get("record_id"))
        for r in db.scalars(select(Prediction).where(Prediction.domain == "accident_risk")).all()
        if isinstance(r.input_payload_json, dict) and r.input_payload_json.get("record_id")
    }

    prep_csv = PROJECT_ROOT / "datasets" / "processed" / "accident_risk" / "accident_risk_prepared.csv"
    if prep_csv.exists():
        df = pd.read_csv(prep_csv)
        complete_mask = df["missing_feature_count"] == 0 if "missing_feature_count" in df.columns else True
        test_df = df[(df["split"] == "test") & complete_mask].head(max(1, int(risk_sample_count)))
        for _, row in test_df.iterrows():
            rec_id = str(row.get("record_id") or f"row_{int(row['original_row_index'])}")
            if rec_id in existing_risk_record_ids:
                rk_skipped += 1
                continue
            raw_features = {col: row[col] for col in REQUIRED_RAW_INPUT_FIELDS}
            clean_features = {
                k: (float(v) if isinstance(v, (np.floating, float)) else (int(v) if isinstance(v, (np.integer, int)) else str(v)))
                for k, v in raw_features.items()
            }
            req = AccidentRiskRequest.from_mapping(clean_features)
            pred_obj, local_exp = explainer.explain_risk_local(req, model_id="logistic_regression", top_k=5)
            std = standardize_explanation(local_exp, top_k=5, prediction_reference=pred_obj.to_dict())
            pred_res = save_accident_risk_prediction(
                db,
                pred_obj.to_dict(),
                input_payload={"model_id": "logistic_regression", "record_id": rec_id, **clean_features},
                is_hypothetical=True,
                on_duplicate="skip",
            )
            if pred_res["status"] == "INSERTED":
                existing_risk_record_ids.add(rec_id)
                rk_inserted += 1
                save_explanation(db, std.to_dict(), prediction_id=pred_obj.prediction_id, on_duplicate="skip")
            else:
                rk_skipped += 1

    return {
        "traffic_forecasts_inserted": fc_inserted,
        "traffic_forecasts_skipped": fc_skipped,
        "accident_risk_inserted": rk_inserted,
        "accident_risk_skipped": rk_skipped,
    }


def sync_knowledge_documents_ledger(db: Session) -> Dict[str, Any]:
    """Sync the 37 indexed Group B RAG documents from documents_metadata.json into knowledge_documents."""
    meta_path = PROJECT_ROOT / "data" / "knowledge" / "metadata" / "documents_metadata.json"
    if not meta_path.exists():
        return {"inserted": 0, "updated": 0, "skipped": 0}

    meta_json = json.loads(meta_path.read_text(encoding="utf-8"))
    docs = meta_json.get("documents", [])
    chunks = load_chunks(DEFAULT_CHUNKS_DIR)
    chunk_counts = Counter(c.doc_id for c in chunks)
    indexed_at = normalize_utc_dt(meta_json.get("generated_at_utc") or datetime.now(timezone.utc), "indexed_at_utc")

    inserted = 0
    skipped = 0
    for d in docs:
        doc_id = str(d["doc_id"])
        existing = db.get(KnowledgeDocument, doc_id)
        c_count = int(chunk_counts.get(doc_id, 0))
        if existing is not None:
            if existing.chunk_count != c_count:
                existing.chunk_count = c_count
            skipped += 1
            continue
        db.add(
            KnowledgeDocument(
                doc_id=doc_id,
                title=str(d["title"]),
                source=str(d["source"]),
                category=str(d["category"]),
                document_identifier=d.get("document_identifier"),
                source_authority=str(d.get("source_authority") or ""),
                source_url=d.get("source_url"),
                file_path=str(d.get("file_path") or ""),
                sha256=str(d["sha256"]),
                total_pages=int(d.get("total_pages") or 1),
                chunk_count=c_count,
                qdrant_collection="roadguard_knowledge",
                indexed_at_utc=indexed_at,
            )
        )
        inserted += 1
    db.flush()
    return {"inserted": inserted, "skipped_existing": skipped, "total_docs": len(docs)}


def ingest_all_supplied_data(
    db: Session,
    *,
    traffic_steps_per_sensor: int = 48,
    anomaly_scan_steps: int = 120,
    risk_sample_count: int = 5,
) -> Dict[str, Any]:
    """Run full idempotent Phase 4 database ingestion from genuine repository datasets & ML modules."""
    traffic_res = ingest_traffic_test_windows(db, steps_per_sensor=traffic_steps_per_sensor)
    accident_res = ingest_supplied_accident_records(db)
    anomaly_res = ingest_real_anomaly_detections(db, max_scan_steps=anomaly_scan_steps)
    pred_res = ingest_real_baseline_predictions(db, risk_sample_count=risk_sample_count)
    kb_res = sync_knowledge_documents_ledger(db)
    return {
        "traffic": traffic_res,
        "accidents": accident_res,
        "anomalies": anomaly_res,
        "predictions": pred_res,
        "knowledge_documents": kb_res,
    }
