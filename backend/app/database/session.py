"""Reusable Database Engine, Connection Pooling, Session Lifecycle & Health Checks (C5, C9)."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Generator, Optional

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.core.config import Settings, get_settings
from backend.app.core.logging import get_logger, redact_url_credentials

logger = get_logger("database")


class DatabaseConnectionError(RuntimeError):
    """Raised when database initialization, pooling, or connectivity fails."""


def build_engine(
    database_url: Optional[str] = None,
    *,
    echo: bool = False,
    pool_size: int = 5,
    max_overflow: int = 10,
    pool_timeout: int = 15,
    pool_recycle: int = 1800,
) -> Engine:
    """Create a configured SQLAlchemy Engine supporting PostgreSQL pooling and SQLite test DBs."""
    url = (database_url or get_settings().database_url).strip()
    if not url:
        raise DatabaseConnectionError("Database URL cannot be empty.")

    if url.startswith("sqlite"):
        connect_args: Dict[str, Any] = {"check_same_thread": False}
        kwargs: Dict[str, Any] = {"echo": echo, "connect_args": connect_args, "future": True}
        if url in ("sqlite://", "sqlite:///:memory:"):
            kwargs["poolclass"] = StaticPool
        engine = create_engine(url, **kwargs)

        @event.listens_for(engine, "connect")
        def _enable_sqlite_fks(dbapi_conn: Any, _conn_rec: Any) -> None:
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.close()

        return engine

    # PostgreSQL / production pooling defaults
    connect_args_pg: Dict[str, Any] = {}
    if url.startswith("postgresql"):
        connect_args_pg["connect_timeout"] = 5

    return create_engine(
        url,
        echo=echo,
        future=True,
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_timeout=pool_timeout,
        pool_recycle=pool_recycle,
        pool_pre_ping=True,
        connect_args=connect_args_pg,
    )


class DatabaseManager:
    """Thread-safe container owning SQLAlchemy Engine and SessionLocal factory."""

    def __init__(self, database_url: Optional[str] = None) -> None:
        self.database_url = (database_url or get_settings().database_url).strip()
        self.engine: Engine = build_engine(self.database_url)
        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autocommit=False,
            autoflush=False,
            expire_on_commit=False,
            class_=Session,
        )

    @contextmanager
    def session_scope(self) -> Generator[Session, None, None]:
        """Provide a transactional session scope that commits on success and rolls back cleanly on error."""
        session: Session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def dependency_session(self) -> Generator[Session, None, None]:
        """FastAPI dependency yielding a database session and guaranteeing cleanup/rollback."""
        session: Session = self.SessionLocal()
        try:
            yield session
            if session.in_transaction():
                session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def check_health(self) -> Dict[str, Any]:
        """Verify live DB connectivity and inspect PostGIS extension status when dialect is PostgreSQL."""
        redacted = redact_url_credentials(self.database_url)
        dialect = self.engine.dialect.name
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
                postgis_ver: Optional[str] = None
                if dialect == "postgresql":
                    res = conn.execute(
                        text("SELECT extversion FROM pg_extension WHERE extname = 'postgis'")
                    ).scalar()
                    postgis_ver = str(res) if res else None
            return {
                "connected": True,
                "dialect": dialect,
                "redacted_url": redacted,
                "postgis_enabled": postgis_ver is not None,
                "postgis_version": postgis_ver,
                "error": None,
            }
        except SQLAlchemyError as exc:
            logger.warning("Database health probe failed (%s): %s", dialect, exc)
            return {
                "connected": False,
                "dialect": dialect,
                "redacted_url": redacted,
                "postgis_enabled": False,
                "postgis_version": None,
                "error": str(exc),
            }

    def dispose(self) -> None:
        self.engine.dispose()


_DEFAULT_DB_MANAGER: Optional[DatabaseManager] = None


def get_db_manager(settings: Optional[Settings] = None) -> DatabaseManager:
    global _DEFAULT_DB_MANAGER
    target_url = (settings.database_url if settings else get_settings().database_url).strip()
    if _DEFAULT_DB_MANAGER is None or _DEFAULT_DB_MANAGER.database_url != target_url:
        if _DEFAULT_DB_MANAGER is not None:
            _DEFAULT_DB_MANAGER.dispose()
        _DEFAULT_DB_MANAGER = DatabaseManager(database_url=target_url)
    return _DEFAULT_DB_MANAGER


def reset_db_manager() -> None:
    global _DEFAULT_DB_MANAGER
    if _DEFAULT_DB_MANAGER is not None:
        _DEFAULT_DB_MANAGER.dispose()
        _DEFAULT_DB_MANAGER = None


def get_db() -> Generator[Session, None, None]:
    """FastAPI-injectable DB session generator."""
    yield from get_db_manager().dependency_session()


def check_database_health(settings: Optional[Settings] = None) -> Dict[str, Any]:
    return get_db_manager(settings).check_health()
