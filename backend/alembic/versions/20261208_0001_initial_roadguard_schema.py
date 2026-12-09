"""Initial ROADGUARD Relational & PostGIS Spatial Schema (C5–C8).

Revision ID: 20261208_0001
Revises:
Create Date: 2026-12-08
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "20261208_0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    is_pg = bind.dialect.name == "postgresql"

    if is_pg:
        # Fail clearly if PostGIS extension cannot be enabled on target PostgreSQL server
        op.execute(sa.text("CREATE EXTENSION IF NOT EXISTS postgis"))

    # 1. users
    op.create_table(
        "users",
        sa.Column("user_id", sa.String(length=64), nullable=False),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("full_name", sa.String(length=160), nullable=False),
        sa.Column("role", sa.String(length=32), nullable=False),
        sa.Column("hashed_password", sa.String(length=255), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("user_id", name=op.f("pk_users")),
        sa.UniqueConstraint("email", name=op.f("uq_users_email")),
    )
    op.create_index(op.f("ix_users_email"), "users", ["email"], unique=True)

    # 2. road_segments (SRID 4326 WGS84)
    op.create_table(
        "road_segments",
        sa.Column("road_id", sa.String(length=128), nullable=False),
        sa.Column("region_name", sa.String(length=128), nullable=False),
        sa.Column("road_name", sa.String(length=256), nullable=True),
        sa.Column("highway_class", sa.String(length=64), nullable=True),
        sa.Column("speed_limit_kph", sa.Float(), nullable=True),
        sa.Column("lanes", sa.Integer(), nullable=True),
        sa.Column("length_m", sa.Float(), nullable=True),
        sa.Column("srid", sa.Integer(), nullable=False),
        sa.Column("geometry_wkt", sa.Text(), nullable=False),
        sa.Column("centroid_lat", sa.Float(), nullable=False),
        sa.Column("centroid_lon", sa.Float(), nullable=False),
        sa.Column("min_lat", sa.Float(), nullable=False),
        sa.Column("min_lon", sa.Float(), nullable=False),
        sa.Column("max_lat", sa.Float(), nullable=False),
        sa.Column("max_lon", sa.Float(), nullable=False),
        sa.Column("created_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("srid = 4326", name=op.f("ck_road_segments_road_segments_srid_4326")),
        sa.CheckConstraint("centroid_lat >= -90.0 AND centroid_lat <= 90.0", name=op.f("ck_road_segments_road_segments_lat_range")),
        sa.CheckConstraint("centroid_lon >= -180.0 AND centroid_lon <= 180.0", name=op.f("ck_road_segments_road_segments_lon_range")),
        sa.PrimaryKeyConstraint("road_id", name=op.f("pk_road_segments")),
    )
    op.create_index(op.f("ix_road_segments_region_name"), "road_segments", ["region_name"])
    op.create_index(op.f("ix_road_segments_highway_class"), "road_segments", ["highway_class"])
    op.create_index("ix_road_segments_bbox", "road_segments", ["min_lat", "max_lat", "min_lon", "max_lon"])
    op.create_index("ix_road_segments_centroid", "road_segments", ["centroid_lat", "centroid_lon"])

    # 3. road_connections
    op.create_table(
        "road_connections",
        sa.Column("connection_id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("source_road_id", sa.String(length=128), nullable=False),
        sa.Column("target_road_id", sa.String(length=128), nullable=False),
        sa.Column("distance_m", sa.Float(), nullable=False),
        sa.Column("adjacency_weight", sa.Float(), nullable=False),
        sa.Column("connection_type", sa.String(length=64), nullable=False),
        sa.CheckConstraint("source_road_id <> target_road_id", name=op.f("ck_road_connections_ck_no_self_loop_connection")),
        sa.ForeignKeyConstraint(["source_road_id"], ["road_segments.road_id"], name=op.f("fk_road_connections_source_road_id_road_segments"), ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["target_road_id"], ["road_segments.road_id"], name=op.f("fk_road_connections_target_road_id_road_segments"), ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("connection_id", name=op.f("pk_road_connections")),
        sa.UniqueConstraint("source_road_id", "target_road_id", name="uq_road_connections_edge"),
    )
    op.create_index(op.f("ix_road_connections_source_road_id"), "road_connections", ["source_road_id"])
    op.create_index(op.f("ix_road_connections_target_road_id"), "road_connections", ["target_road_id"])

    # 4. traffic_observations
    op.create_table(
        "traffic_observations",
        sa.Column("observation_id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("dataset_id", sa.String(length=64), nullable=False),
        sa.Column("sensor_id", sa.String(length=64), nullable=False),
        sa.Column("road_id", sa.String(length=128), nullable=True),
        sa.Column("observed_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.Column("traffic_speed_mph", sa.Float(), nullable=True),
        sa.Column("is_outage_zero", sa.Integer(), nullable=False),
        sa.Column("latitude", sa.Float(), nullable=True),
        sa.Column("longitude", sa.Float(), nullable=True),
        sa.Column("srid", sa.Integer(), nullable=False),
        sa.Column("created_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("latitude IS NULL OR (latitude >= -90.0 AND latitude <= 90.0)", name=op.f("ck_traffic_observations_traffic_lat_range")),
        sa.CheckConstraint("longitude IS NULL OR (longitude >= -180.0 AND longitude <= 180.0)", name=op.f("ck_traffic_observations_traffic_lon_range")),
        sa.ForeignKeyConstraint(["road_id"], ["road_segments.road_id"], name=op.f("fk_traffic_observations_road_id_road_segments"), ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("observation_id", name=op.f("pk_traffic_observations")),
    )
    op.create_index("ix_traffic_obs_sensor_ts", "traffic_observations", ["dataset_id", "sensor_id", "observed_at_utc"])
    op.create_index(op.f("ix_traffic_observations_road_id"), "traffic_observations", ["road_id"])

    # 5. weather_observations
    op.create_table(
        "weather_observations",
        sa.Column("weather_id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("location_name", sa.String(length=128), nullable=False),
        sa.Column("road_id", sa.String(length=128), nullable=True),
        sa.Column("observed_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.Column("weather_condition", sa.String(length=64), nullable=False),
        sa.Column("precipitation_mm", sa.Float(), nullable=True),
        sa.Column("visibility_m", sa.Float(), nullable=True),
        sa.Column("source_provider", sa.String(length=128), nullable=False),
        sa.Column("latitude", sa.Float(), nullable=True),
        sa.Column("longitude", sa.Float(), nullable=True),
        sa.Column("srid", sa.Integer(), nullable=False),
        sa.CheckConstraint("latitude IS NULL OR (latitude >= -90.0 AND latitude <= 90.0)", name=op.f("ck_weather_observations_weather_lat_range")),
        sa.CheckConstraint("longitude IS NULL OR (longitude >= -180.0 AND longitude <= 180.0)", name=op.f("ck_weather_observations_weather_lon_range")),
        sa.ForeignKeyConstraint(["road_id"], ["road_segments.road_id"], name=op.f("fk_weather_observations_road_id_road_segments"), ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("weather_id", name=op.f("pk_weather_observations")),
    )
    op.create_index(op.f("ix_weather_observations_location_name"), "weather_observations", ["location_name"])
    op.create_index(op.f("ix_weather_observations_road_id"), "weather_observations", ["road_id"])

    # 6. accident_records
    op.create_table(
        "accident_records",
        sa.Column("accident_id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("source_record_key", sa.String(length=128), nullable=False),
        sa.Column("source_dataset", sa.String(length=128), nullable=False),
        sa.Column("city_or_state", sa.String(length=128), nullable=False),
        sa.Column("report_year", sa.Integer(), nullable=True),
        sa.Column("road_id", sa.String(length=128), nullable=True),
        sa.Column("occurred_at_utc", sa.DateTime(timezone=True), nullable=True),
        sa.Column("accidents_count", sa.Integer(), nullable=True),
        sa.Column("fatalities_count", sa.Integer(), nullable=True),
        sa.Column("severity_label", sa.String(length=64), nullable=True),
        sa.Column("latitude", sa.Float(), nullable=True),
        sa.Column("longitude", sa.Float(), nullable=True),
        sa.Column("srid", sa.Integer(), nullable=False),
        sa.Column("created_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("latitude IS NULL OR (latitude >= -90.0 AND latitude <= 90.0)", name=op.f("ck_accident_records_accident_lat_range")),
        sa.CheckConstraint("longitude IS NULL OR (longitude >= -180.0 AND longitude <= 180.0)", name=op.f("ck_accident_records_accident_lon_range")),
        sa.ForeignKeyConstraint(["road_id"], ["road_segments.road_id"], name=op.f("fk_accident_records_road_id_road_segments"), ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("accident_id", name=op.f("pk_accident_records")),
        sa.UniqueConstraint("source_record_key", name=op.f("uq_accident_records_source_record_key")),
    )
    op.create_index(op.f("ix_accident_records_city_or_state"), "accident_records", ["city_or_state"])
    op.create_index("ix_accident_coords", "accident_records", ["latitude", "longitude"])

    # 7. model_versions
    op.create_table(
        "model_versions",
        sa.Column("model_version_id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("model_name", sa.String(length=128), nullable=False),
        sa.Column("model_version", sa.String(length=128), nullable=False),
        sa.Column("model_family", sa.String(length=64), nullable=False),
        sa.Column("task_type", sa.String(length=64), nullable=False),
        sa.Column("calibration_status", sa.String(length=128), nullable=False),
        sa.Column("artifact_path", sa.String(length=512), nullable=True),
        sa.Column("artifact_sha256", sa.String(length=64), nullable=True),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("created_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("model_version_id", name=op.f("pk_model_versions")),
        sa.UniqueConstraint("model_name", "model_version", name="uq_model_name_version"),
    )

    # 8. predictions
    op.create_table(
        "predictions",
        sa.Column("prediction_id", sa.String(length=64), nullable=False),
        sa.Column("model_version_id", sa.Integer(), nullable=False),
        sa.Column("road_id", sa.String(length=128), nullable=True),
        sa.Column("dataset_id", sa.String(length=64), nullable=True),
        sa.Column("sensor_id", sa.String(length=64), nullable=True),
        sa.Column("domain", sa.String(length=64), nullable=False),
        sa.Column("prediction_timestamp_utc", sa.DateTime(timezone=True), nullable=False),
        sa.Column("forecast_timestamp_utc", sa.DateTime(timezone=True), nullable=True),
        sa.Column("horizon_minutes", sa.Integer(), nullable=True),
        sa.Column("predicted_value", sa.Float(), nullable=False),
        sa.Column("target_unit", sa.String(length=64), nullable=False),
        sa.Column("risk_category", sa.String(length=64), nullable=True),
        sa.Column("calibration_status", sa.String(length=128), nullable=False),
        sa.Column("is_hypothetical", sa.Boolean(), nullable=False),
        sa.Column("input_payload_json", sa.JSON(), nullable=True),
        sa.ForeignKeyConstraint(["model_version_id"], ["model_versions.model_version_id"], name=op.f("fk_predictions_model_version_id_model_versions"), ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["road_id"], ["road_segments.road_id"], name=op.f("fk_predictions_road_id_road_segments"), ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("prediction_id", name=op.f("pk_predictions")),
    )
    op.create_index(op.f("ix_predictions_sensor_id"), "predictions", ["sensor_id"])

    # 9. anomaly_events
    op.create_table(
        "anomaly_events",
        sa.Column("event_id", sa.String(length=64), nullable=False),
        sa.Column("model_version_id", sa.Integer(), nullable=False),
        sa.Column("road_id", sa.String(length=128), nullable=True),
        sa.Column("dataset_id", sa.String(length=64), nullable=False),
        sa.Column("sensor_id", sa.String(length=64), nullable=False),
        sa.Column("event_timestamp_utc", sa.DateTime(timezone=True), nullable=False),
        sa.Column("anomaly_score", sa.Float(), nullable=False),
        sa.Column("detection_threshold", sa.Float(), nullable=False),
        sa.Column("detection_status", sa.String(length=64), nullable=False),
        sa.Column("observed_speed_mph", sa.Float(), nullable=True),
        sa.Column("is_confirmed_incident", sa.Boolean(), nullable=False),
        sa.ForeignKeyConstraint(["model_version_id"], ["model_versions.model_version_id"], name=op.f("fk_anomaly_events_model_version_id_model_versions"), ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["road_id"], ["road_segments.road_id"], name=op.f("fk_anomaly_events_road_id_road_segments"), ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("event_id", name=op.f("pk_anomaly_events")),
    )

    # 10. explanations
    op.create_table(
        "explanations",
        sa.Column("explanation_id", sa.String(length=64), nullable=False),
        sa.Column("prediction_id", sa.String(length=64), nullable=True),
        sa.Column("anomaly_event_id", sa.String(length=64), nullable=True),
        sa.Column("method", sa.String(length=64), nullable=False),
        sa.Column("feature_attributions_json", sa.JSON(), nullable=False),
        sa.Column("is_causal", sa.Boolean(), nullable=False),
        sa.Column("summary_text", sa.Text(), nullable=True),
        sa.Column("created_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["anomaly_event_id"], ["anomaly_events.event_id"], name=op.f("fk_explanations_anomaly_event_id_anomaly_events"), ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["prediction_id"], ["predictions.prediction_id"], name=op.f("fk_explanations_prediction_id_predictions"), ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("explanation_id", name=op.f("pk_explanations")),
    )

    # 11. knowledge_documents
    op.create_table(
        "knowledge_documents",
        sa.Column("doc_id", sa.String(length=160), nullable=False),
        sa.Column("title", sa.String(length=512), nullable=False),
        sa.Column("source", sa.String(length=256), nullable=False),
        sa.Column("category", sa.String(length=64), nullable=False),
        sa.Column("document_identifier", sa.String(length=128), nullable=True),
        sa.Column("source_authority", sa.String(length=128), nullable=False),
        sa.Column("source_url", sa.String(length=512), nullable=True),
        sa.Column("file_path", sa.String(length=512), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("total_pages", sa.Integer(), nullable=False),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column("qdrant_collection", sa.String(length=128), nullable=False),
        sa.Column("indexed_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("doc_id", name=op.f("pk_knowledge_documents")),
        sa.UniqueConstraint("sha256", name=op.f("uq_knowledge_documents_sha256")),
    )

    # 12. ai_conversations
    op.create_table(
        "ai_conversations",
        sa.Column("conversation_id", sa.String(length=64), nullable=False),
        sa.Column("user_id", sa.String(length=64), nullable=True),
        sa.Column("title", sa.String(length=256), nullable=True),
        sa.Column("last_intent", sa.String(length=64), nullable=True),
        sa.Column("discussed_sensors_json", sa.JSON(), nullable=True),
        sa.Column("discussed_cities_json", sa.JSON(), nullable=True),
        sa.Column("created_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["user_id"], ["users.user_id"], name=op.f("fk_ai_conversations_user_id_users"), ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("conversation_id", name=op.f("pk_ai_conversations")),
    )

    # 13. ai_messages
    op.create_table(
        "ai_messages",
        sa.Column("message_id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("conversation_id", sa.String(length=64), nullable=False),
        sa.Column("role", sa.String(length=32), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("intent", sa.String(length=64), nullable=True),
        sa.Column("llm_model_name", sa.String(length=128), nullable=True),
        sa.Column("validation_status", sa.String(length=32), nullable=True),
        sa.Column("citations_json", sa.JSON(), nullable=True),
        sa.Column("created_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["conversation_id"], ["ai_conversations.conversation_id"], name=op.f("fk_ai_messages_conversation_id_ai_conversations"), ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("message_id", name=op.f("pk_ai_messages")),
    )

    # 14. tool_logs
    op.create_table(
        "tool_logs",
        sa.Column("log_id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("conversation_id", sa.String(length=64), nullable=False),
        sa.Column("message_id", sa.Integer(), nullable=True),
        sa.Column("tool_name", sa.String(length=128), nullable=False),
        sa.Column("arguments_json", sa.JSON(), nullable=False),
        sa.Column("execution_status", sa.String(length=32), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["conversation_id"], ["ai_conversations.conversation_id"], name=op.f("fk_tool_logs_conversation_id_ai_conversations"), ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["message_id"], ["ai_messages.message_id"], name=op.f("fk_tool_logs_message_id_ai_messages"), ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("log_id", name=op.f("pk_tool_logs")),
    )

    # Native PostGIS geometry/geography columns & GiST spatial indexes (SRID 4326) when running on PostgreSQL
    if is_pg:
        op.execute(sa.text("ALTER TABLE road_segments ADD COLUMN geom geometry(LineString, 4326);"))
        op.execute(sa.text("ALTER TABLE road_segments ADD COLUMN centroid_geog geography(Point, 4326);"))
        op.execute(sa.text("CREATE INDEX idx_road_segments_geom_gist ON road_segments USING GIST (geom);"))
        op.execute(sa.text("CREATE INDEX idx_road_segments_centroid_gist ON road_segments USING GIST (centroid_geog);"))
        op.execute(sa.text("ALTER TABLE traffic_observations ADD COLUMN point_geog geography(Point, 4326);"))
        op.execute(sa.text("CREATE INDEX idx_traffic_obs_point_gist ON traffic_observations USING GIST (point_geog);"))
        op.execute(sa.text("ALTER TABLE accident_records ADD COLUMN point_geog geography(Point, 4326);"))
        op.execute(sa.text("CREATE INDEX idx_accident_records_point_gist ON accident_records USING GIST (point_geog);"))


def downgrade() -> None:
    for tbl in (
        "tool_logs",
        "ai_messages",
        "ai_conversations",
        "knowledge_documents",
        "explanations",
        "anomaly_events",
        "predictions",
        "model_versions",
        "accident_records",
        "weather_observations",
        "traffic_observations",
        "road_connections",
        "road_segments",
        "users",
    ):
        op.drop_table(tbl)
