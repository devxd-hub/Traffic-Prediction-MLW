"""Storage helpers for server-generated report archives."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.models.intelligence import GeneratedReportArchive


def save_generated_report(
    db: Session,
    *,
    report_type: str,
    report: Dict[str, Any],
    validation: Dict[str, Any],
    markdown: Optional[str],
    created_by_user_id: Optional[str],
) -> GeneratedReportArchive:
    row = GeneratedReportArchive(
        archive_id=f"rpt_{uuid.uuid4().hex}",
        report_type=report_type,
        report_payload_json=report,
        validation_json=validation,
        markdown=markdown,
        created_by_user_id=created_by_user_id,
    )
    db.add(row)
    db.flush()
    return row


def list_generated_reports(
    db: Session,
    *,
    limit: int = 20,
    created_by_user_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    stmt = select(GeneratedReportArchive).order_by(GeneratedReportArchive.created_at_utc.desc()).limit(limit)
    if created_by_user_id:
        stmt = stmt.where(GeneratedReportArchive.created_by_user_id == created_by_user_id)
    rows = db.scalars(stmt).all()
    return [
        {
            "archive_id": row.archive_id,
            "report_type": row.report_type,
            "report": dict(row.report_payload_json or {}),
            "validation": dict(row.validation_json or {}),
            "markdown": row.markdown,
            "created_at_utc": row.created_at_utc.astimezone(timezone.utc).isoformat(),
        }
        for row in rows
    ]
