"""Structured Backend Logging & Secret/PII Sanitization Utilities (C1–C2, C29)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
import re
import sys
from typing import Any, Dict, Optional

_CRED_URL_RE = re.compile(r"(://[^:/\s]+:)([^@/\s]+)(@)")
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9\-_=]+\.[A-Za-z0-9\-_=]+\.?[A-Za-z0-9\-_=]*", re.IGNORECASE)
_GEMINI_KEY_RE = re.compile(r"\bAIza[0-9A-Za-z\-_]{12,}\b")
_KV_SECRET_RE = re.compile(
    r"((?:password|passwd|pwd|secret|jwt_secret_key|api_key|api_access_key|access_token|authorization|x-api-key)\s*[:=]\s*['\"]?)([^\s,'\"&;}{]+)",
    re.IGNORECASE,
)


def sanitize_sensitive_text(text: str) -> str:
    """Redact DB passwords, Bearer JWTs, Gemini API keys, and credential pairs from log strings."""
    if not text:
        return text
    cleaned = _CRED_URL_RE.sub(r"\1***\3", text)
    cleaned = _BEARER_RE.sub(r"\1[REDACTED_TOKEN]", cleaned)
    cleaned = _GEMINI_KEY_RE.sub("[REDACTED_API_KEY]", cleaned)
    cleaned = _KV_SECRET_RE.sub(r"\1[REDACTED]", cleaned)
    return cleaned


def redact_url_credentials(raw_url: str) -> str:
    """Mask embedded passwords in database or service URLs cleanly."""
    if not raw_url:
        return raw_url
    return _CRED_URL_RE.sub(r"\1***\3", raw_url)


class SecretSanitizingFilter(logging.Filter):
    """Logging filter that guarantees credentials and tokens are scrubbed before emission."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            sanitized = sanitize_sensitive_text(rendered)
            if sanitized != rendered:
                record.msg = sanitized
                record.args = ()
        except Exception:
            pass
        return True


def configure_logging(level: str = "INFO") -> logging.Logger:
    """Configure consistent application-level logging on stdout with secret redaction."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root_logger = logging.getLogger("roadguard")
    root_logger.disabled = False
    root_logger.setLevel(numeric_level)

    if not any(isinstance(f, SecretSanitizingFilter) for f in root_logger.filters):
        root_logger.addFilter(SecretSanitizingFilter())

    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S%z",
        )
        handler.setFormatter(formatter)
        handler.addFilter(SecretSanitizingFilter())
        root_logger.addHandler(handler)
    else:
        for h in root_logger.handlers:
            h.setLevel(numeric_level)
            if not any(isinstance(f, SecretSanitizingFilter) for f in h.filters):
                h.addFilter(SecretSanitizingFilter())

    return root_logger


def get_logger(name: str = "roadguard") -> logging.Logger:
    lg = logging.getLogger(name if name.startswith("roadguard") else f"roadguard.{name}")
    lg.disabled = False
    return lg


def log_structured_event(
    logger_name: str,
    event: str,
    *,
    level: int = logging.INFO,
    request_id: Optional[str] = None,
    actor_id: Optional[str] = None,
    role: Optional[str] = None,
    path: Optional[str] = None,
    status_code: Optional[int] = None,
    outcome: Optional[str] = None,
    reason: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
) -> None:
    """Emit a single-line JSON structured operational/security log safely sanitized."""
    payload: Dict[str, Any] = {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "event": event,
        "outcome": outcome,
        "status_code": status_code,
        "request_id": request_id,
        "actor_id": actor_id,
        "role": role,
        "path": path,
        "reason": sanitize_sensitive_text(reason) if reason else None,
        "details": details or {},
    }
    clean = {k: v for k, v in payload.items() if v is not None and v != {}}
    get_logger(logger_name).log(level, sanitize_sensitive_text(json.dumps(clean, default=str)))
