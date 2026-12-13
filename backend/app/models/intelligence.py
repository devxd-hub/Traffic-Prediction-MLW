"""ML Model Registry, Predictions, Anomalies, Explanations & Knowledge Document ORM Models (C7)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database.base import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ModelVersion(Base):
    """Canonical Group A ML & Group B embedding model provenance records."""

    __tablename__ = "model_versions"
    __table_args__ = (
        UniqueConstraint("model_name", "model_version", name="uq_model_name_version"),
    )

    model_version_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    model_version: Mapped[str] = mapped_column(String(128), nullable=False)
    model_family: Mapped[str] = mapped_column(String(64), nullable=False)
    task_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    calibration_status: Mapped[str] = mapped_column(String(128), default="NOT_CALIBRATED", nullable=False)
    artifact_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    artifact_sha256: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)


class Prediction(Base):
    """Traffic forecast & accident-risk predictions (preserving hypothetical vs observed separation)."""

    __tablename__ = "predictions"
    __table_args__ = (
        Index("ix_predictions_domain_ts", "domain", "prediction_timestamp_utc"),
    )

    prediction_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    model_version_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("model_versions.model_version_id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    road_id: Mapped[Optional[str]] = mapped_column(
        String(128),
        ForeignKey("road_segments.road_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    dataset_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    sensor_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    domain: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    target_name: Mapped[str] = mapped_column(String(64), default="traffic_speed", nullable=False)
    prediction_timestamp_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    forecast_timestamp_utc: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    horizon_minutes: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    predicted_value: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_class: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    decision_threshold: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    target_unit: Mapped[str] = mapped_column(String(64), nullable=False)
    risk_category: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    calibration_status: Mapped[str] = mapped_column(String(128), nullable=False)
    prediction_status: Mapped[str] = mapped_column(String(64), default="OK", nullable=False)
    is_hypothetical: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    input_payload_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    output_metadata_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    model_version = relationship("ModelVersion")
    explanations = relationship("Explanation", back_populates="prediction")


class AnomalyEvent(Base):
    """Unsupervised IsolationForest anomaly events (never labeled confirmed incidents without crash labels)."""

    __tablename__ = "anomaly_events"
    __table_args__ = (
        Index("ix_anomaly_sensor_ts", "dataset_id", "sensor_id", "event_timestamp_utc"),
        CheckConstraint("is_confirmed_incident = false", name="ck_anomaly_never_confirmed_incident"),
    )

    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    schema_version: Mapped[str] = mapped_column(String(32), default="A32.1.0", nullable=False)
    model_version_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("model_versions.model_version_id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    road_id: Mapped[Optional[str]] = mapped_column(
        String(128),
        ForeignKey("road_segments.road_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    dataset_id: Mapped[str] = mapped_column(String(64), nullable=False)
    sensor_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    event_timestamp_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    anomaly_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    detection_threshold: Mapped[float] = mapped_column(Float, nullable=False)
    detection_status: Mapped[str] = mapped_column(String(64), nullable=False)
    event_category: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    observed_speed_mph: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    metadata_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    is_confirmed_incident: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    model_version = relationship("ModelVersion")
    explanations = relationship("Explanation", back_populates="anomaly_event")


class Explanation(Base):
    """Non-causal local SHAP attributions linked cleanly to a Prediction or AnomalyEvent."""

    __tablename__ = "explanations"

    explanation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    prediction_id: Mapped[Optional[str]] = mapped_column(
        String(64),
        ForeignKey("predictions.prediction_id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    anomaly_event_id: Mapped[Optional[str]] = mapped_column(
        String(64),
        ForeignKey("anomaly_events.event_id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    domain: Mapped[str] = mapped_column(String(64), default="accident_risk", nullable=False)
    explanation_type: Mapped[str] = mapped_column(String(32), default="local", nullable=False)
    model_name: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    model_version: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    road_id: Mapped[Optional[str]] = mapped_column(
        String(128),
        ForeignKey("road_segments.road_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    sensor_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    method: Mapped[str] = mapped_column(String(64), nullable=False)
    feature_attributions_json: Mapped[Any] = mapped_column(JSON, nullable=False)
    is_causal: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    summary_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    metadata_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)

    prediction = relationship("Prediction", back_populates="explanations")
    anomaly_event = relationship("AnomalyEvent", back_populates="explanations")


class KnowledgeDocument(Base):
    """Metadata ledger mirroring Group B RAG indexed documents & Qdrant vector references."""

    __tablename__ = "knowledge_documents"

    doc_id: Mapped[str] = mapped_column(String(160), primary_key=True)
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    source: Mapped[str] = mapped_column(String(256), nullable=False)
    category: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    document_identifier: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    source_authority: Mapped[str] = mapped_column(String(128), nullable=False)
    source_url: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    file_path: Mapped[str] = mapped_column(String(512), nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    total_pages: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    qdrant_collection: Mapped[str] = mapped_column(String(128), default="roadguard_knowledge", nullable=False)
    indexed_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)


class GeneratedReportArchive(Base):
    """Durable, traceable archive for reports generated through the public API."""

    __tablename__ = "generated_report_archives"
    __table_args__ = (
        Index("ix_generated_report_archives_created", "created_at_utc"),
        Index("ix_generated_report_archives_type", "report_type"),
    )

    archive_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    report_type: Mapped[str] = mapped_column(String(64), nullable=False)
    report_payload_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    validation_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    markdown: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_by_user_id: Mapped[Optional[str]] = mapped_column(
        String(64), ForeignKey("users.user_id", ondelete="SET NULL"), nullable=True, index=True
    )
    created_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)
