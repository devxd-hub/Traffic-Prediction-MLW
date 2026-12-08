"""Tests for A32 standardized anomaly output and event representation."""

import json
import numpy as np
import pytest

from backend.app.ml.anomaly import (
    ANOMALY_SCHEMA_VERSION,
    AnomalyEvent,
    AnomalyEventService,
    AnomalyEventValidationError,
    ObservationStatus,
    build_anomaly_event,
    normalize_utc_timestamp,
)
from backend.app.ml.traffic import ForecastingConfig, load_prepared_splits
from backend.app.ml.anomaly import build_anomaly_feature_slice


def test_timestamp_normalization_and_validation_errors():
    # Naive and offset-aware timestamps normalize cleanly to UTC ISO-8601
    assert normalize_utc_timestamp("2012-06-17 20:00:00") == "2012-06-17T20:00:00+00:00"
    assert normalize_utc_timestamp("2012-06-17T13:00:00-07:00") == "2012-06-17T20:00:00+00:00"

    # Missing / malformed timestamps rejected
    for bad_ts in (None, "", "not-a-timestamp", True, float("nan")):
        with pytest.raises(AnomalyEventValidationError):
            normalize_utc_timestamp(bad_ts)


def test_event_validation_rules_and_rejections():
    base_kwargs = dict(
        dataset_id="metr_la",
        sensor_id="773869",
        timestamp="2012-06-04 06:50:00",
        anomaly_score=0.71,
        detection_threshold=0.620345,
        model_name="isolation_forest",
        model_version="A30.1.0-isolation_forest",
        observed_speed_mph=28.0,
    )

    # Valid event without road_segment_id retains sensor_id cleanly
    ev = build_anomaly_event(**base_kwargs)
    assert isinstance(ev, AnomalyEvent)
    assert ev.road_segment_id is None
    assert ev.sensor_id == "773869"
    assert ev.model_version == "A30.1.0-isolation_forest"
    assert ev.detection_status == "STATISTICAL_ANOMALY"
    assert ev.event_category == "STATISTICAL_ANOMALY"

    # Unverified fabricated road_segment_id rejected
    with pytest.raises(AnomalyEventValidationError, match="road_segment_id"):
        build_anomaly_event(**base_kwargs, road_segment_id="road_fake_123")

    # Missing required timestamp rejected
    bad_ts = dict(base_kwargs, timestamp=None)
    with pytest.raises(AnomalyEventValidationError):
        build_anomaly_event(**bad_ts)

    # Invalid anomaly scores rejected
    for bad_score in (float("nan"), float("inf"), -0.5, True, "bad"):
        with pytest.raises(AnomalyEventValidationError):
            build_anomaly_event(**dict(base_kwargs, anomaly_score=bad_score))

    # CONFIRMED_INCIDENT and invalid detection_status rejected
    with pytest.raises(AnomalyEventValidationError, match="CONFIRMED_INCIDENT"):
        build_anomaly_event(**base_kwargs, detection_status="CONFIRMED_INCIDENT")
    with pytest.raises(AnomalyEventValidationError, match="Unsupported detection_status"):
        build_anomaly_event(**base_kwargs, detection_status="UNKNOWN_STATUS")


def test_normal_disruption_and_outage_event_representations():
    # Normal observation -> event_category is None
    ev_norm = build_anomaly_event(
        dataset_id="pems_bay",
        sensor_id="400001",
        timestamp="2017-05-25 21:25:00",
        anomaly_score=0.41,
        detection_threshold=0.634456,
        model_name="isolation_forest",
        model_version="A30.1.0-isolation_forest",
        observed_speed_mph=64.2,
    )
    assert ev_norm.detection_status == ObservationStatus.NORMAL.value
    assert ev_norm.event_category is None
    assert ev_norm.schema_version == ANOMALY_SCHEMA_VERSION

    # Persistence >= 3 steps -> POSSIBLE_TRAFFIC_DISRUPTION
    ev_disr = build_anomaly_event(
        dataset_id="metr_la",
        sensor_id="717489",
        timestamp="2012-06-17 20:00:00",
        anomaly_score=0.75,
        detection_threshold=0.620345,
        model_name="isolation_forest",
        model_version="A30.1.0-isolation_forest",
        observed_speed_mph=14.25,
        consecutive_anomalous_steps=3,
    )
    assert ev_disr.detection_status == ObservationStatus.POSSIBLE_TRAFFIC_DISRUPTION.value
    assert ev_disr.event_category == "TRAFFIC_DISRUPTION"

    # Outage observation (0.0 mph) -> SENSOR_OUTAGE_EXCLUDED & score None
    ev_out = build_anomaly_event(
        dataset_id="metr_la",
        sensor_id="716939",
        timestamp="2012-06-04 04:45:00",
        anomaly_score=None,
        detection_threshold=0.620345,
        model_name="isolation_forest",
        model_version="A30.1.0-isolation_forest",
        observed_speed_mph=0.0,
    )
    assert ev_out.detection_status == ObservationStatus.SENSOR_OUTAGE_EXCLUDED.value
    assert ev_out.anomaly_score is None
    assert ev_out.traffic_observation["is_sensor_outage"] is True
    # JSON serializable check
    json.dumps(ev_out.to_dict())


def test_real_trained_isolation_forest_event_service_integration():
    """Real model integration test using saved A30 isolation_forest + METR-LA test data."""
    cfg = ForecastingConfig()
    panel, splits, _ = load_prepared_splits("metr_la", cfg)
    svc = AnomalyEventService("metr_la", "isolation_forest")
    bundle = svc.load()
    stats = bundle["baseline_stats"]

    x_te, mask_te, _ = build_anomaly_feature_slice(
        panel, splits.val_end, splits.total_timestamps, stats
    )
    ts_te = panel.timestamps[splits.val_end :]
    spd_te = panel.data[splits.val_end :, :, panel.speed_index]

    t_anom = list(ts_te.astype(str)).index("2012-06-17 20:00:00")
    s_anom = list(panel.sensor_ids).index("717489")
    t_zero, s_zero = int(np.where(~mask_te)[0][0]), int(np.where(~mask_te)[1][0])

    # Pick a clean >60 mph steady point
    t_norm = 5
    while not mask_te[t_norm, 0] or spd_te[t_norm, 0] < 60.0:
        t_norm += 1

    feats = np.stack([x_te[t_anom, s_anom], x_te[t_norm, 0], x_te[t_zero, s_zero]])
    events = svc.score_and_format_events(
        feature_matrix=feats,
        sensor_ids=[panel.sensor_ids[s_anom], panel.sensor_ids[0], panel.sensor_ids[s_zero]],
        timestamps=[ts_te[t_anom], ts_te[t_norm], ts_te[t_zero]],
        observed_speeds_mph=[
            float(spd_te[t_anom, s_anom]),
            float(spd_te[t_norm, 0]),
            float(spd_te[t_zero, s_zero]),
        ],
        consecutive_steps=[3, 1, 0],
    )
    assert len(events) == 3
    assert events[0].detection_status == "POSSIBLE_TRAFFIC_DISRUPTION"
    assert events[0].anomaly_score is not None and events[0].anomaly_score > events[0].detection_threshold
    assert events[0].sensor_id == "717489"
    assert events[0].road_segment_id is None
    assert events[1].detection_status == "NORMAL"
    assert events[2].detection_status == "SENSOR_OUTAGE_EXCLUDED"
    assert events[2].anomaly_score is None
