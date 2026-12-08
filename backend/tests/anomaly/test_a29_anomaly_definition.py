"""Tests for A29 traffic anomaly taxonomy, detection scope config, and output contract."""

from pathlib import Path

import pytest

from backend.app.ml.anomaly import (
    AUTOMATED_DETECTOR_ALLOWED_CATEGORIES,
    AnomalyDetectionScopeConfig,
    AnomalyOutputContract,
    EventCategory,
    MONITORED_VARIABLES,
    ObservationStatus,
    UNAVAILABLE_TRAFFIC_VARIABLES,
)


def test_event_taxonomy_blocks_confirmed_incident_for_automated_detectors():
    assert EventCategory.CONFIRMED_INCIDENT not in AUTOMATED_DETECTOR_ALLOWED_CATEGORIES
    assert AUTOMATED_DETECTOR_ALLOWED_CATEGORIES == frozenset(
        {EventCategory.STATISTICAL_ANOMALY, EventCategory.TRAFFIC_DISRUPTION}
    )

    with pytest.raises(ValueError, match="CONFIRMED_INCIDENT"):
        AnomalyOutputContract(
            event_id="evt-1",
            dataset_id="metr_la",
            sensor_id="773869",
            road_id=None,
            timestamp="2012-06-04T06:50:00",
            observation_status=ObservationStatus.POSSIBLE_TRAFFIC_DISRUPTION,
            event_category=EventCategory.CONFIRMED_INCIDENT,
            anomaly_score=4.5,
            detection_threshold=3.0,
            observed_speed_mph=20.0,
            expected_baseline_speed_mph=62.0,
            consecutive_anomalous_steps=3,
        )


def test_monitored_variables_and_scope_config_reuse_traffic_specs():
    assert "traffic_speed" in MONITORED_VARIABLES
    assert "traffic_flow" in UNAVAILABLE_TRAFFIC_VARIABLES
    assert "traffic_volume" in UNAVAILABLE_TRAFFIC_VARIABLES
    assert "verified_incident_label" in UNAVAILABLE_TRAFFIC_VARIABLES
    assert "road_id" in UNAVAILABLE_TRAFFIC_VARIABLES

    cfg = AnomalyDetectionScopeConfig()
    assert cfg.sampling_interval_minutes == 5
    assert cfg.context_window_steps == 12
    assert cfg.disruption_persistence_steps == 3
    assert cfg.spatial_entity_level == "sensor_id"
    assert cfg.zero_is_sensor_outage is True
    assert set(cfg.dataset_specs.keys()) == {"metr_la", "pems_bay"}

    with pytest.raises(ValueError):
        AnomalyDetectionScopeConfig(context_window_steps=1)


def test_anomaly_output_contract_and_doc_presence():
    out = AnomalyOutputContract(
        event_id="evt-2",
        dataset_id="pems_bay",
        sensor_id="400001",
        road_id=None,
        timestamp="2017-05-25T21:25:00",
        observation_status=ObservationStatus.STATISTICAL_ANOMALY,
        event_category=EventCategory.STATISTICAL_ANOMALY,
        anomaly_score=3.8,
        detection_threshold=3.0,
        observed_speed_mph=28.5,
        expected_baseline_speed_mph=65.0,
        consecutive_anomalous_steps=1,
    )
    payload = out.to_dict()
    assert payload["road_id"] is None
    assert payload["detection_confidence"] is None
    assert payload["observation_status"] == "STATISTICAL_ANOMALY"
    assert payload["event_category"] == "STATISTICAL_ANOMALY"
    assert "rather than calibrated incident probability" in payload["confidence_note"].lower()

    doc_path = Path("E:/PROJECTS/ROADGUARD-1/docs/ml/anomaly/ANOMALY_DEFINITION.md")
    assert doc_path.exists()
    doc_text = doc_path.read_text(encoding="utf-8")
    assert "Statistical Anomaly" in doc_text or "STATISTICAL_ANOMALY" in doc_text
    assert "CONFIRMED_INCIDENT" in doc_text
    assert "Decisions & Architecture Recommended for A30" in doc_text
