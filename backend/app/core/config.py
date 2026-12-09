"""Centralized Environment-Backed Backend Settings & Validation (C2, C26–C29)."""

from __future__ import annotations

from functools import lru_cache
import json
import os
from pathlib import Path
import secrets
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _resolve_repo_path(raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _parse_bool(val: Any, default: bool = False) -> bool:
    if val is None or str(val).strip() == "":
        return default
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"1", "true", "yes", "on"}


def _parse_cors_origins(raw: Any) -> List[str]:
    if raw is None or raw == "":
        return [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:3001",
            "http://127.0.0.1:3001",
        ]
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    txt = str(raw).strip()
    if txt.startswith("["):
        parsed = json.loads(txt)
        if not isinstance(parsed, list):
            raise ValueError("ROADGUARD_CORS_ORIGINS JSON value must be a list.")
        return [str(x).strip() for x in parsed if str(x).strip()]
    return [part.strip() for part in txt.split(",") if part.strip()]


def _normalize_database_url(raw_url: str) -> str:
    url = str(raw_url or "").strip()
    if url.startswith("sqlite:///") and not url.startswith("sqlite:////") and url not in ("sqlite://", "sqlite:///:memory:"):
        raw_path = url[len("sqlite:///"):]
        if raw_path != ":memory:":
            p = Path(raw_path)
            if not p.is_absolute():
                resolved = (PROJECT_ROOT / p).resolve()
                return f"sqlite:///{resolved.as_posix()}"
    return url


class Settings(BaseModel):
    """Validated ROADGUARD backend configuration loaded from environment variables / `.env`."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    # Application metadata
    app_env: Literal["development", "staging", "production", "test"] = "development"
    app_name: str = Field(default="ROADGUARD Backend API", min_length=1)
    app_version: str = Field(default="0.1.0", min_length=1)
    api_v1_prefix: str = Field(default="/api/v1")
    host: str = Field(default="127.0.0.1", min_length=1)
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    cors_origins: List[str] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:3001",
            "http://127.0.0.1:3001",
        ]
    )
    startup_strict_artifacts: bool = False

    # Database
    database_url: str = Field(default="sqlite:///./data/roadguard_local.db", min_length=1)

    # Vector DB (Qdrant)
    vector_db_mode: Literal["embedded", "http"] = "embedded"
    qdrant_path: Path = Field(default=PROJECT_ROOT / "data" / "knowledge" / "qdrant_db")
    qdrant_url: Optional[str] = None
    qdrant_collection: str = Field(default="roadguard_knowledge", min_length=1)

    # Artifact & data paths
    models_dir: Path = Field(default=PROJECT_ROOT / "models")
    traffic_models_dir: Path = Field(default=PROJECT_ROOT / "models" / "traffic")
    risk_models_dir: Path = Field(default=PROJECT_ROOT / "models" / "accident_risk")
    anomaly_models_dir: Path = Field(default=PROJECT_ROOT / "models" / "anomaly")
    processed_data_dir: Path = Field(default=PROJECT_ROOT / "datasets" / "processed")
    knowledge_dir: Path = Field(default=PROJECT_ROOT / "data" / "knowledge")

    # Authentication, Authorization & API Security (C26–C28)
    auth_required: bool = False
    allow_self_registration: bool = True
    jwt_secret_key: str = Field(default_factory=lambda: secrets.token_urlsafe(48), repr=False)
    jwt_algorithm: Literal["HS256"] = "HS256"
    jwt_access_token_expire_minutes: int = Field(default=60, ge=1, le=1440)
    api_key_header_enabled: bool = False
    api_access_key: Optional[str] = Field(default=None, repr=False)
    rate_limit_enabled: bool = True
    rate_limit_requests_per_minute: int = Field(default=120, ge=1, le=10000)
    rate_limit_auth_per_minute: int = Field(default=30, ge=1, le=1000)
    max_request_body_bytes: int = Field(default=1_048_576, ge=1024, le=52_428_800)

    # LLM Provider
    llm_provider: Literal["gemini"] = "gemini"
    llm_model: str = Field(default="gemini-3.5-flash-lite", min_length=1)
    gemini_api_key: Optional[str] = Field(default=None, repr=False)
    llm_timeout_sec: float = Field(default=30.0, gt=0.0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_output_tokens: int = Field(default=1536, ge=64)

    @field_validator("api_v1_prefix")
    @classmethod
    def _validate_prefix(cls, v: str) -> str:
        s = v.strip()
        if not s.startswith("/"):
            raise ValueError("api_v1_prefix must start with '/'.")
        return s.rstrip("/") or "/api/v1"

    @field_validator("database_url", mode="before")
    @classmethod
    def _normalize_db_url(cls, v: Any) -> str:
        return _normalize_database_url(str(v or "sqlite:///./data/roadguard_local.db"))

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, v: Any) -> str:
        return str(v or "INFO").strip().upper()

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _normalize_cors(cls, v: Any) -> List[str]:
        return _parse_cors_origins(v)

    @field_validator(
        "qdrant_path",
        "models_dir",
        "traffic_models_dir",
        "risk_models_dir",
        "anomaly_models_dir",
        "processed_data_dir",
        "knowledge_dir",
        mode="before",
    )
    @classmethod
    def _normalize_path(cls, v: Any) -> Path:
        if isinstance(v, Path):
            return v if v.is_absolute() else (PROJECT_ROOT / v)
        return _resolve_repo_path(str(v))

    @model_validator(mode="after")
    def _validate_cross_field_rules(self) -> "Settings":
        if self.app_env == "production" and "*" in self.cors_origins:
            raise ValueError("Wildcard CORS origin '*' is not permitted when app_env='production'.")
        if self.vector_db_mode == "http" and not (self.qdrant_url and self.qdrant_url.strip()):
            raise ValueError("qdrant_url is required when vector_db_mode='http'.")
        if self.api_key_header_enabled and not (self.api_access_key and self.api_access_key.strip()):
            raise ValueError("api_access_key must be configured when api_key_header_enabled=true.")
        if len(self.jwt_secret_key.strip()) < 16:
            raise ValueError("jwt_secret_key must be at least 16 characters.")
        return self

    @classmethod
    def from_env(cls, *, load_dotenv_file: bool = True) -> "Settings":
        if load_dotenv_file:
            try:
                from dotenv import load_dotenv

                load_dotenv(PROJECT_ROOT / ".env", override=False)
            except Exception:
                pass

        env = os.environ
        app_env = env.get("ROADGUARD_ENV", "development").strip().lower()
        gemini_key = env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY")
        access_key = env.get("ROADGUARD_API_ACCESS_KEY")
        qdrant_url = env.get("ROADGUARD_QDRANT_URL")
        jwt_secret = env.get("ROADGUARD_JWT_SECRET_KEY")

        if app_env == "production":
            if not (jwt_secret and len(jwt_secret.strip()) >= 32):
                raise ValueError(
                    "ROADGUARD_JWT_SECRET_KEY (>= 32 chars) must be explicitly set when app_env is production."
                )
            resolved_jwt_secret = jwt_secret.strip()
        else:
            resolved_jwt_secret = (
                jwt_secret.strip() if (jwt_secret and jwt_secret.strip()) else secrets.token_urlsafe(48)
            )

        default_auth_req = app_env in ("production", "staging")

        return cls(
            app_env=app_env,
            app_name=env.get("ROADGUARD_APP_NAME", "ROADGUARD Backend API").strip(),
            app_version=env.get("ROADGUARD_APP_VERSION", "0.1.0").strip(),
            api_v1_prefix=env.get("ROADGUARD_API_V1_PREFIX", "/api/v1").strip(),
            host=env.get("ROADGUARD_HOST", "127.0.0.1").strip(),
            port=int(env.get("ROADGUARD_PORT", "8000")),
            log_level=env.get("ROADGUARD_LOG_LEVEL", "INFO").strip(),
            cors_origins=env.get(
                "ROADGUARD_CORS_ORIGINS",
                "http://localhost:3000,http://127.0.0.1:3000,http://localhost:3001,http://127.0.0.1:3001",
            ),
            startup_strict_artifacts=_parse_bool(env.get("ROADGUARD_STARTUP_STRICT_ARTIFACTS"), False),
            database_url=env.get("ROADGUARD_DATABASE_URL", "sqlite:///./data/roadguard_local.db").strip(),
            vector_db_mode=env.get("ROADGUARD_VECTOR_DB_MODE", "embedded").strip().lower(),
            qdrant_path=env.get("ROADGUARD_QDRANT_PATH", "data/knowledge/qdrant_db").strip(),
            qdrant_url=qdrant_url.strip() if qdrant_url and qdrant_url.strip() else None,
            qdrant_collection=env.get("ROADGUARD_QDRANT_COLLECTION", "roadguard_knowledge").strip(),
            models_dir=env.get("ROADGUARD_MODELS_DIR", "models").strip(),
            traffic_models_dir=env.get("ROADGUARD_TRAFFIC_MODELS_DIR", "models/traffic").strip(),
            risk_models_dir=env.get("ROADGUARD_RISK_MODELS_DIR", "models/accident_risk").strip(),
            anomaly_models_dir=env.get("ROADGUARD_ANOMALY_MODELS_DIR", "models/anomaly").strip(),
            processed_data_dir=env.get("ROADGUARD_PROCESSED_DATA_DIR", "datasets/processed").strip(),
            knowledge_dir=env.get("ROADGUARD_KNOWLEDGE_DIR", "data/knowledge").strip(),
            auth_required=_parse_bool(env.get("ROADGUARD_AUTH_REQUIRED"), default_auth_req),
            allow_self_registration=_parse_bool(env.get("ROADGUARD_ALLOW_SELF_REGISTRATION"), True),
            jwt_secret_key=resolved_jwt_secret,
            jwt_algorithm="HS256",
            jwt_access_token_expire_minutes=int(env.get("ROADGUARD_JWT_EXPIRE_MINUTES", "60")),
            api_key_header_enabled=_parse_bool(env.get("ROADGUARD_API_KEY_HEADER_ENABLED"), False),
            api_access_key=access_key.strip() if access_key and access_key.strip() else None,
            rate_limit_enabled=_parse_bool(env.get("ROADGUARD_RATE_LIMIT_ENABLED"), True),
            rate_limit_requests_per_minute=int(env.get("ROADGUARD_RATE_LIMIT_RPM", "120")),
            rate_limit_auth_per_minute=int(env.get("ROADGUARD_RATE_LIMIT_AUTH_RPM", "30")),
            max_request_body_bytes=int(env.get("ROADGUARD_MAX_REQUEST_BODY_BYTES", "1048576")),
            llm_provider=env.get("ROADGUARD_LLM_PROVIDER", "gemini").strip().lower(),
            llm_model=env.get("ROADGUARD_LLM_MODEL", "gemini-3.5-flash-lite").strip(),
            gemini_api_key=gemini_key.strip() if gemini_key and gemini_key.strip() else None,
            llm_timeout_sec=float(env.get("ROADGUARD_LLM_TIMEOUT_SEC", "30.0")),
            llm_max_retries=int(env.get("ROADGUARD_LLM_MAX_RETRIES", "2")),
            llm_temperature=float(env.get("ROADGUARD_LLM_TEMPERATURE", "0.2")),
            llm_max_output_tokens=int(env.get("ROADGUARD_LLM_MAX_OUTPUT_TOKENS", "1536")),
        )

    def safe_public_dict(self) -> Dict[str, Any]:
        """Serialize public settings omitting secret credentials, JWT signing keys, and DB passwords."""
        from .logging import redact_url_credentials

        return {
            "app_env": self.app_env,
            "app_name": self.app_name,
            "app_version": self.app_version,
            "api_v1_prefix": self.api_v1_prefix,
            "host": self.host,
            "port": self.port,
            "log_level": self.log_level,
            "cors_origins": list(self.cors_origins),
            "startup_strict_artifacts": self.startup_strict_artifacts,
            "database_url": redact_url_credentials(self.database_url),
            "vector_db_mode": self.vector_db_mode,
            "qdrant_path": str(self.qdrant_path),
            "qdrant_url": redact_url_credentials(self.qdrant_url) if self.qdrant_url else None,
            "qdrant_collection": self.qdrant_collection,
            "models_dir": str(self.models_dir),
            "processed_data_dir": str(self.processed_data_dir),
            "knowledge_dir": str(self.knowledge_dir),
            "auth_required": self.auth_required,
            "allow_self_registration": self.allow_self_registration,
            "jwt_algorithm": self.jwt_algorithm,
            "jwt_access_token_expire_minutes": self.jwt_access_token_expire_minutes,
            "api_key_header_enabled": self.api_key_header_enabled,
            "api_access_key_configured": bool(self.api_access_key),
            "rate_limit_enabled": self.rate_limit_enabled,
            "rate_limit_requests_per_minute": self.rate_limit_requests_per_minute,
            "rate_limit_auth_per_minute": self.rate_limit_auth_per_minute,
            "max_request_body_bytes": self.max_request_body_bytes,
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "llm_credentials_configured": bool(self.gemini_api_key),
            "llm_timeout_sec": self.llm_timeout_sec,
            "llm_max_retries": self.llm_max_retries,
            "llm_temperature": self.llm_temperature,
            "llm_max_output_tokens": self.llm_max_output_tokens,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()


def reset_settings_cache() -> None:
    get_settings.cache_clear()
