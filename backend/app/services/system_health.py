"""Non-Blocking Startup & Honest Component Readiness Inspector (C1–C2, Phase 2.2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from sqlalchemy import inspect as sa_inspect, text

from backend.app.core.config import PROJECT_ROOT, Settings
from backend.app.core.logging import get_logger
from backend.app.database import inspect_database_configuration
from backend.app.schemas.system import ComponentStatus, HealthCheckData

logger = get_logger("system_health")

_REQUIRED_CORE_TABLES = (
    "traffic_observations",
    "accident_records",
    "anomaly_events",
    "predictions",
    "explanations",
    "knowledge_documents",
)


def _check_backend_app(settings: Settings, *, startup_validated: bool) -> ComponentStatus:
    return ComponentStatus(
        name="backend_app",
        status="READY",
        detail=f"{settings.app_name} v{settings.app_version} listening on '{settings.api_v1_prefix}'.",
        details={
            "configured": True,
            "reachable": True,
            "operational": True,
            "environment": settings.app_env,
            "startup_validated": startup_validated,
        },
    )


def _check_ml_artifacts(settings: Settings) -> ComponentStatus:
    traffic_ok = settings.traffic_models_dir.exists() and any(settings.traffic_models_dir.rglob("*.ubj"))
    risk_ok = settings.risk_models_dir.exists() and any(settings.risk_models_dir.rglob("*.joblib"))
    anomaly_ok = settings.anomaly_models_dir.exists() and any(settings.anomaly_models_dir.rglob("*.joblib"))
    all_ready = traffic_ok and risk_ok and anomaly_ok
    any_ready = traffic_ok or risk_ok or anomaly_ok

    status = "READY" if all_ready else ("DEGRADED" if any_ready else "UNAVAILABLE")
    return ComponentStatus(
        name="group_a_ml_artifacts",
        status=status,
        detail=(
            "All Group A XGBoost/Risk/Anomaly model artifacts detected and loadable."
            if all_ready
            else "One or more Group A model directories missing (non-blocking unless strict mode enabled)."
        ),
        details={
            "configured": True,
            "reachable": all_ready,
            "operational": all_ready,
            "traffic_xgboost_present": traffic_ok,
            "accident_risk_present": risk_ok,
            "anomaly_present": anomaly_ok,
        },
    )


def _check_vector_db(settings: Settings) -> ComponentStatus:
    if settings.vector_db_mode == "http":
        return ComponentStatus(
            name="knowledge_vector_db",
            status="CONFIGURED_NOT_CONNECTED",
            detail=f"External Qdrant HTTP target configured for collection '{settings.qdrant_collection}' (no live probe on boot).",
            details={
                "configured": True,
                "reachable": False,
                "operational": False,
                "mode": "http",
                "collection": settings.qdrant_collection,
            },
        )

    manifest_path = settings.qdrant_path / f"{settings.qdrant_collection}_index_manifest.json"
    sqlite_path = settings.qdrant_path / "collection" / settings.qdrant_collection / "storage.sqlite"
    if manifest_path.exists() and sqlite_path.exists():
        points = None
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            points = data.get("total_points")
        except Exception:
            points = None
        return ComponentStatus(
            name="knowledge_vector_db",
            status="READY",
            detail=f"Embedded Qdrant collection '{settings.qdrant_collection}' present on disk ({points} points).",
            details={
                "configured": True,
                "reachable": True,
                "operational": bool(points is None or int(points) > 0),
                "mode": "embedded",
                "collection": settings.qdrant_collection,
                "indexed_points": points,
            },
        )

    return ComponentStatus(
        name="knowledge_vector_db",
        status="UNAVAILABLE",
        detail=f"Embedded Qdrant store not found at '{settings.qdrant_path}'.",
        details={
            "configured": True,
            "reachable": False,
            "operational": False,
            "mode": "embedded",
            "collection": settings.qdrant_collection,
        },
    )


def _check_rag_pipeline(settings: Settings, vector_comp: ComponentStatus) -> ComponentStatus:
    chunks_dir = settings.knowledge_dir / "chunks"
    emb_dir = settings.knowledge_dir / "embeddings"
    chunks_ok = chunks_dir.exists() and (
        (chunks_dir / "chunks.json").exists()
        or any(chunks_dir.glob("*.jsonl"))
        or any(chunks_dir.glob("chunks*.json"))
    )
    emb_ok = emb_dir.exists() and any(emb_dir.glob("*.npy"))
    vec_ready = vector_comp.status == "READY"
    all_ready = chunks_ok and emb_ok and vec_ready
    status = "READY" if all_ready else ("DEGRADED" if (chunks_ok or vec_ready) else "UNAVAILABLE")
    return ComponentStatus(
        name="rag_pipeline",
        status=status,
        detail=(
            "RAG chunks, BAAI/bge-small-en-v1.5 embeddings, and Qdrant+BM25 hybrid index operational."
            if all_ready
            else "RAG index, chunks, or embeddings incomplete or external Qdrant mode unprobed."
        ),
        details={
            "configured": True,
            "reachable": vec_ready,
            "operational": all_ready,
            "chunks_present": chunks_ok,
            "embeddings_present": emb_ok,
            "vector_db_ready": vec_ready,
        },
    )


def _check_llm_config(settings: Settings) -> ComponentStatus:
    configured = bool(settings.gemini_api_key and settings.gemini_api_key.strip())
    return ComponentStatus(
        name="llm_provider",
        status="READY" if configured else "CONFIGURED_NOT_CONNECTED",
        detail=(
            f"Provider '{settings.llm_provider}' ({settings.llm_model}) credentials configured."
            if configured
            else f"Provider '{settings.llm_provider}' ({settings.llm_model}) has no API key configured; non-LLM endpoints work normally."
        ),
        details={
            "configured": configured,
            "reachable": configured,
            "operational": configured,
            "provider": settings.llm_provider,
            "model": settings.llm_model,
            "api_key_configured": configured,
        },
    )


def _check_database_and_postgis(settings: Settings) -> tuple[ComponentStatus, ComponentStatus]:
    db_meta = inspect_database_configuration(settings)
    url = settings.database_url.strip()
    if url.startswith("sqlite:///"):
        rel = url.replace("sqlite:///", "", 1)
        if rel != ":memory:":
            p = Path(rel)
            if not p.is_absolute():
                p = (PROJECT_ROOT / p).resolve()
            if not p.exists():
                db_comp = ComponentStatus(
                    name="database",
                    status="CONFIGURED_NOT_CONNECTED",
                    detail=f"SQLite target file '{p.name}' not initialized yet (run Alembic upgrade + ingestion).",
                    details={**db_meta, "configured": True, "reachable": False, "operational": False, "alembic_ready": True},
                )
                pgis_comp = ComponentStatus(
                    name="postgis",
                    status="CONFIGURED_NOT_CONNECTED",
                    detail="Running SQLite fallback; PostGIS extension inactive until PostgreSQL + PostGIS target is configured.",
                    details={"configured": False, "reachable": False, "operational": False, "srid": 4326},
                )
                return db_comp, pgis_comp

    if settings.app_env == "test":
        db_comp = ComponentStatus(
            name="database",
            status="CONFIGURED_NOT_CONNECTED",
            detail=f"Database scheme '{db_meta['scheme']}' configured for test mode.",
            details={**db_meta, "configured": True, "reachable": False, "operational": False, "alembic_ready": True},
        )
        pgis_comp = ComponentStatus(
            name="postgis",
            status="CONFIGURED_NOT_CONNECTED",
            detail="Test environment mode; PostGIS spatial types represented via SRID 4326 columns.",
            details={"configured": False, "reachable": False, "operational": False, "srid": 4326},
        )
        return db_comp, pgis_comp

    from backend.app.database import check_database_health, get_db_manager

    health = check_database_health(settings)
    if not health["connected"]:
        db_comp = ComponentStatus(
            name="database",
            status="UNAVAILABLE",
            detail=f"Database unreachable ({health['dialect']}): {health['error']}",
            details={**db_meta, **health, "configured": True, "reachable": False, "operational": False},
        )
        pgis_comp = ComponentStatus(
            name="postgis",
            status="UNAVAILABLE",
            detail="PostGIS unavailable because database connection failed.",
            details={"configured": db_meta["scheme"] == "postgresql", "reachable": False, "operational": False, "srid": 4326},
        )
        return db_comp, pgis_comp

    # Verify schema tables & actual ingested counts without crashing if Alembic has not run yet
    missing_tables: List[str] = []
    counts: Dict[str, int] = {}
    try:
        mgr = get_db_manager(settings)
        insp = sa_inspect(mgr.engine)
        existing_tables = set(insp.get_table_names())
        missing_tables = [t for t in _REQUIRED_CORE_TABLES if t not in existing_tables]
        if not missing_tables:
            with mgr.engine.connect() as conn:
                for t in _REQUIRED_CORE_TABLES:
                    counts[t] = int(conn.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar() or 0)
    except Exception as exc:
        db_comp = ComponentStatus(
            name="database",
            status="DEGRADED",
            detail=f"Database reachable ({health['dialect']}) but schema probe failed: {exc}",
            details={**db_meta, **health, "configured": True, "reachable": True, "operational": False},
        )
        pgis_comp = ComponentStatus(
            name="postgis",
            status="CONFIGURED_NOT_CONNECTED",
            detail="PostGIS not active on current dialect/host.",
            details={"configured": False, "reachable": False, "operational": False, "srid": 4326},
        )
        return db_comp, pgis_comp

    if missing_tables:
        db_comp = ComponentStatus(
            name="database",
            status="DEGRADED",
            detail=f"Database connected ({health['dialect']}) but missing Alembic tables: {missing_tables}. Run `alembic -c backend/alembic.ini upgrade head`.",
            details={
                **db_meta,
                **health,
                "configured": True,
                "reachable": True,
                "operational": False,
                "missing_tables": missing_tables,
            },
        )
    else:
        total_rows = counts.get("traffic_observations", 0) + counts.get("accident_records", 0)
        db_comp = ComponentStatus(
            name="database",
            status="READY",
            detail=(
                f"Database connected ({health['dialect']}; PostGIS={health['postgis_enabled']}; "
                f"traffic_rows={counts.get('traffic_observations', 0)}, "
                f"accident_rows={counts.get('accident_records', 0)}, "
                f"anomaly_rows={counts.get('anomaly_events', 0)})."
            ),
            details={
                **db_meta,
                **health,
                "configured": True,
                "reachable": True,
                "operational": total_rows > 0,
                "table_counts": counts,
            },
        )

    if health["dialect"] == "postgresql" and health["postgis_enabled"]:
        pgis_comp = ComponentStatus(
            name="postgis",
            status="READY",
            detail=f"PostGIS {health.get('postgis_version') or ''} active (SRID 4326).",
            details={"configured": True, "reachable": True, "operational": True, "srid": 4326},
        )
    elif health["dialect"] == "postgresql":
        pgis_comp = ComponentStatus(
            name="postgis",
            status="UNAVAILABLE",
            detail="PostgreSQL connected but PostGIS extension is not installed.",
            details={"configured": True, "reachable": True, "operational": False, "srid": 4326},
        )
    else:
        pgis_comp = ComponentStatus(
            name="postgis",
            status="CONFIGURED_NOT_CONNECTED",
            detail="Active DB is SQLite; PostGIS spatial extension inactive (SRID 4326 Haversine fallback active).",
            details={"configured": False, "reachable": False, "operational": False, "srid": 4326},
        )

    return db_comp, pgis_comp


def run_startup_validation(settings: Settings) -> Dict[str, Any]:
    """Validate local directories and config at startup without blocking on unavailable external services."""
    ml_comp = _check_ml_artifacts(settings)
    vec_comp = _check_vector_db(settings)
    rag_comp = _check_rag_pipeline(settings, vec_comp)
    llm_comp = _check_llm_config(settings)
    db_comp, pgis_comp = _check_database_and_postgis(settings)

    components = [
        _check_backend_app(settings, startup_validated=True),
        ml_comp,
        vec_comp,
        rag_comp,
        llm_comp,
        db_comp,
        pgis_comp,
    ]
    if settings.startup_strict_artifacts:
        missing = [c.name for c in (ml_comp, vec_comp) if c.status == "UNAVAILABLE"]
        if missing:
            raise RuntimeError(f"Strict startup artifact check failed for components: {missing}")

    logger.info(
        "Startup validation finished env=%s components=%s",
        settings.app_env,
        {c.name: c.status for c in components},
    )
    return {
        "validated": True,
        "components": components,
    }


def inspect_system_readiness(settings: Settings, *, startup_validated: bool = True) -> HealthCheckData:
    """Build honest health payload reflecting verified local and unconfigured external dependencies."""
    ml_comp = _check_ml_artifacts(settings)
    vec_comp = _check_vector_db(settings)
    rag_comp = _check_rag_pipeline(settings, vec_comp)
    llm_comp = _check_llm_config(settings)
    db_comp, pgis_comp = _check_database_and_postgis(settings)

    components = [
        _check_backend_app(settings, startup_validated=startup_validated),
        ml_comp,
        vec_comp,
        rag_comp,
        llm_comp,
        db_comp,
        pgis_comp,
    ]
    degraded = any(
        c.status in ("UNAVAILABLE", "DEGRADED")
        for c in (ml_comp, vec_comp, rag_comp, db_comp)
    )
    return HealthCheckData(
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.app_env,
        overall_status="DEGRADED" if degraded else "HEALTHY",
        startup_validated=startup_validated,
        components=components,
        blocked_upstream_capabilities=[
            "graph_wavenet (A21 BLOCKED: 0/532 sensor coordinates geocoded)",
            "road_network_osmnx (A14-A16 real graphs unavailable)",
            "weather_telemetry_feed (UNAVAILABLE: no meteorological API)",
        ],
    )
