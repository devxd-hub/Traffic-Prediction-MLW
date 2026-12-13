"""Add durable generated-report archive.

Revision ID: 20261213_0004
Revises: 20261209_0003
Create Date: 2026-12-13
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa

revision = "20261213_0004"
down_revision = "20261209_0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "generated_report_archives",
        sa.Column("archive_id", sa.String(length=64), nullable=False),
        sa.Column("report_type", sa.String(length=64), nullable=False),
        sa.Column("report_payload_json", sa.JSON(), nullable=False),
        sa.Column("validation_json", sa.JSON(), nullable=False),
        sa.Column("markdown", sa.Text(), nullable=True),
        sa.Column("created_by_user_id", sa.String(length=64), nullable=True),
        sa.Column("created_at_utc", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["created_by_user_id"], ["users.user_id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("archive_id"),
    )
    op.create_index("ix_generated_report_archives_created", "generated_report_archives", ["created_at_utc"])
    op.create_index("ix_generated_report_archives_type", "generated_report_archives", ["report_type"])
    op.create_index("ix_generated_report_archives_created_by_user_id", "generated_report_archives", ["created_by_user_id"])


def downgrade() -> None:
    op.drop_index("ix_generated_report_archives_created_by_user_id", table_name="generated_report_archives")
    op.drop_index("ix_generated_report_archives_type", table_name="generated_report_archives")
    op.drop_index("ix_generated_report_archives_created", table_name="generated_report_archives")
    op.drop_table("generated_report_archives")
