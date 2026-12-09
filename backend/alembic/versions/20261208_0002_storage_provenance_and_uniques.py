"""Add Storage Provenance, Units, Metadata JSON & Duplicate Constraints (C11–C15).

Revision ID: 20261208_0002
Revises: 20261208_0001
Create Date: 2026-12-08
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "20261208_0002"
down_revision = "20261208_0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # 1. traffic_observations: measurement_unit, source_name, metadata_json & duplicate uniqueness
    with op.batch_alter_table("traffic_observations") as batch_op:
        batch_op.add_column(sa.Column("measurement_unit", sa.String(length=32), nullable=False, server_default="mph"))
        batch_op.add_column(sa.Column("source_name", sa.String(length=128), nullable=False, server_default="harmonized_telemetry"))
        batch_op.add_column(sa.Column("metadata_json", sa.JSON(), nullable=True))
        batch_op.create_unique_constraint("uq_traffic_obs_dataset_sensor_ts", ["dataset_id", "sensor_id", "observed_at_utc"])

    # 2. weather_observations: metadata_json & source/location/timestamp uniqueness
    with op.batch_alter_table("weather_observations") as batch_op:
        batch_op.add_column(sa.Column("metadata_json", sa.JSON(), nullable=True))
        batch_op.create_unique_constraint("uq_weather_obs_source_loc_ts", ["source_provider", "location_name", "observed_at_utc"])

    # 3. accident_records: attributes_json preserving full MoRTH/source attributes
    with op.batch_alter_table("accident_records") as batch_op:
        batch_op.add_column(sa.Column("attributes_json", sa.JSON(), nullable=True))

    # 4. predictions: target_name, predicted_class, decision_threshold, prediction_status, output_metadata_json
    with op.batch_alter_table("predictions") as batch_op:
        batch_op.add_column(sa.Column("target_name", sa.String(length=64), nullable=False, server_default="traffic_speed"))
        batch_op.add_column(sa.Column("predicted_class", sa.Integer(), nullable=True))
        batch_op.add_column(sa.Column("decision_threshold", sa.Float(), nullable=True))
        batch_op.add_column(sa.Column("prediction_status", sa.String(length=64), nullable=False, server_default="OK"))
        batch_op.add_column(sa.Column("output_metadata_json", sa.JSON(), nullable=True))
        batch_op.create_index("ix_predictions_domain_ts", ["domain", "prediction_timestamp_utc"])

    # 5. anomaly_events: nullable anomaly_score (SENSOR_OUTAGE_EXCLUDED), schema_version, event_category, metadata_json & check constraint
    with op.batch_alter_table("anomaly_events") as batch_op:
        batch_op.alter_column("anomaly_score", existing_type=sa.Float(), nullable=True)
        batch_op.add_column(sa.Column("schema_version", sa.String(length=32), nullable=False, server_default="A32.1.0"))
        batch_op.add_column(sa.Column("event_category", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("metadata_json", sa.JSON(), nullable=True))
        batch_op.create_index("ix_anomaly_sensor_ts", ["dataset_id", "sensor_id", "event_timestamp_utc"])
        batch_op.create_check_constraint("ck_anomaly_never_confirmed_incident", "is_confirmed_incident = false")

    # 6. explanations: domain, explanation_type, model_name, model_version, road_id, sensor_id, metadata_json
    with op.batch_alter_table("explanations") as batch_op:
        batch_op.add_column(sa.Column("domain", sa.String(length=64), nullable=False, server_default="accident_risk"))
        batch_op.add_column(sa.Column("explanation_type", sa.String(length=32), nullable=False, server_default="local"))
        batch_op.add_column(sa.Column("model_name", sa.String(length=128), nullable=True))
        batch_op.add_column(sa.Column("model_version", sa.String(length=128), nullable=True))
        batch_op.add_column(sa.Column("road_id", sa.String(length=128), nullable=True))
        batch_op.add_column(sa.Column("sensor_id", sa.String(length=64), nullable=True))
        batch_op.add_column(sa.Column("metadata_json", sa.JSON(), nullable=True))
        batch_op.create_foreign_key("fk_explanations_road_id_road_segments", "road_segments", ["road_id"], ["road_id"], ondelete="SET NULL")
        batch_op.create_index("ix_explanations_road_id", ["road_id"])
        batch_op.create_index("ix_explanations_sensor_id", ["sensor_id"])


def downgrade() -> None:
    with op.batch_alter_table("explanations") as batch_op:
        batch_op.drop_index("ix_explanations_sensor_id")
        batch_op.drop_index("ix_explanations_road_id")
        batch_op.drop_constraint("fk_explanations_road_id_road_segments", type_="foreignkey")
        for c in ("metadata_json", "sensor_id", "road_id", "model_version", "model_name", "explanation_type", "domain"):
            batch_op.drop_column(c)

    with op.batch_alter_table("anomaly_events") as batch_op:
        batch_op.drop_constraint("ck_anomaly_never_confirmed_incident", type_="check")
        batch_op.drop_index("ix_anomaly_sensor_ts")
        batch_op.drop_column("metadata_json")
        batch_op.drop_column("event_category")
        batch_op.drop_column("schema_version")
        batch_op.alter_column("anomaly_score", existing_type=sa.Float(), nullable=False)

    with op.batch_alter_table("predictions") as batch_op:
        batch_op.drop_index("ix_predictions_domain_ts")
        for c in ("output_metadata_json", "prediction_status", "decision_threshold", "predicted_class", "target_name"):
            batch_op.drop_column(c)

    with op.batch_alter_table("accident_records") as batch_op:
        batch_op.drop_column("attributes_json")

    with op.batch_alter_table("weather_observations") as batch_op:
        batch_op.drop_constraint("uq_weather_obs_source_loc_ts", type_="unique")
        batch_op.drop_column("metadata_json")

    with op.batch_alter_table("traffic_observations") as batch_op:
        batch_op.drop_constraint("uq_traffic_obs_dataset_sensor_ts", type_="unique")
        batch_op.drop_column("metadata_json")
        batch_op.drop_column("source_name")
        batch_op.drop_column("measurement_unit")
