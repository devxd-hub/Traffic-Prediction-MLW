"""Comprehensive Authentication, RBAC Authorization, API Hardening & Logging Tests (C26–C29)."""

from __future__ import annotations

import logging
from pathlib import Path
import sys
from typing import Dict

from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest
from sqlalchemy import func, select

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import Settings, reset_settings_cache  # noqa: E402
from backend.app.core.logging import sanitize_sensitive_text  # noqa: E402
from backend.app.core.security import create_access_token, verify_password  # noqa: E402
from backend.app.database import DatabaseManager, reset_db_manager  # noqa: E402
from backend.app.llm.tools import execute_validated_tool  # noqa: E402
from backend.app.main import create_app  # noqa: E402
from backend.app.models.auth_and_ai import User  # noqa: E402
from backend.app.services.auth import create_user_account  # noqa: E402

STRONG_PASS = "Roadguard!Sec2026"
ADMIN_PASS = "AdminGuard!Sec2026"
JWT_TEST_SECRET = "test-only-hmac-secret-at-least-32-chars-long-999"


def _make_alembic_cfg(db_url: str) -> AlembicConfig:
    cfg = AlembicConfig(str(PROJECT_ROOT / "backend" / "alembic.ini"))
    cfg.set_main_option("script_location", str(PROJECT_ROOT / "backend" / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    return cfg


@pytest.fixture()
def secured_env(tmp_path: Path):
    """Isolated migrated DB + secured FastAPI TestClient with auth_required=True and seeded admin."""
    reset_db_manager()
    reset_settings_cache()
    db_file = tmp_path / "sec_c26_c29.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    alembic_command.upgrade(_make_alembic_cfg(db_url), "head")

    mgr = DatabaseManager(database_url=db_url)
    with mgr.session_scope() as db:
        admin_user = create_user_account(
            db,
            email="admin@roadguard.local",
            full_name="ROADGUARD Chief Admin",
            password=ADMIN_PASS,
            role="admin",
        )
        admin_id = admin_user.user_id
    mgr.dispose()

    settings = Settings(
        app_env="test",
        database_url=db_url,
        auth_required=True,
        allow_self_registration=True,
        jwt_secret_key=JWT_TEST_SECRET,
        jwt_access_token_expire_minutes=30,
        cors_origins=["http://localhost:3000"],
        rate_limit_enabled=True,
        rate_limit_requests_per_minute=100,
        rate_limit_auth_per_minute=30,
        max_request_body_bytes=65536,
    )
    app_inst = create_app(settings=settings)
    with TestClient(app_inst, raise_server_exceptions=False) as client:
        yield client, app_inst, settings, db_url, admin_id
    reset_db_manager()
    reset_settings_cache()


# ==============================================================================
# 1. C26 — AUTHENTICATION LIFECYCLE, PASSWORD HASHING, EXPIRATION & LOGOUT
# ==============================================================================


def test_c26_registration_login_me_expired_tampered_and_logout(secured_env) -> None:
    """Test C26 registration, scrypt hashes, login, /auth/me, expired/bad tokens & logout revocation."""
    client, _, settings, db_url, _ = secured_env

    # 1. Weak password rejected; privilege escalation (`role='admin'`) rejected via extra='forbid'
    assert client.post(
        "/api/v1/auth/register",
        json={"email": "weak@roadguard.local", "full_name": "Weak", "password": "short"},
    ).status_code == 422

    assert client.post(
        "/api/v1/auth/register",
        json={
            "email": "attacker@roadguard.local",
            "full_name": "Attacker",
            "password": STRONG_PASS,
            "role": "admin",
        },
    ).status_code == 422

    # 2. Valid self-registration -> always assigns role='user', hashed scrypt password stored in DB
    r_reg = client.post(
        "/api/v1/auth/register",
        json={"email": "driver.analyst@roadguard.local", "full_name": "Traffic Analyst", "password": STRONG_PASS},
    )
    assert r_reg.status_code == 201
    u_data = r_reg.json()["data"]
    assert u_data["role"] == "user"
    assert "hashed_password" not in r_reg.text
    assert STRONG_PASS not in r_reg.text

    # Duplicate email -> 409
    assert client.post(
        "/api/v1/auth/register",
        json={"email": "driver.analyst@roadguard.local", "full_name": "Dup", "password": STRONG_PASS},
    ).status_code == 409

    # Verify DB hash is salted scrypt, not plaintext
    mgr = DatabaseManager(database_url=db_url)
    try:
        with mgr.session_scope() as db:
            row = db.scalars(select(User).where(User.email == "driver.analyst@roadguard.local")).first()
            assert row is not None
            assert row.hashed_password.startswith("scrypt$")
            assert row.hashed_password != STRONG_PASS
            assert verify_password(STRONG_PASS, row.hashed_password) is True
            assert verify_password("WrongPass!999", row.hashed_password) is False
            uid = row.user_id
    finally:
        mgr.dispose()

    # 3. Invalid password login -> 401
    r_bad_login = client.post(
        "/api/v1/auth/login",
        json={"email": "driver.analyst@roadguard.local", "password": "WrongPassword!999"},
    )
    assert r_bad_login.status_code == 401

    # 4. Valid login -> Bearer JWT
    r_login = client.post(
        "/api/v1/auth/login",
        json={"email": "driver.analyst@roadguard.local", "password": STRONG_PASS},
    )
    assert r_login.status_code == 200
    tok = r_login.json()["data"]["access_token"]
    assert r_login.json()["data"]["token_type"] == "bearer"
    assert r_login.headers.get("Cache-Control") == "no-store"

    # 5. Missing/malformed/tampered/expired token rejections
    assert client.get("/api/v1/auth/me").status_code == 401
    assert client.get("/api/v1/auth/me", headers={"Authorization": "Basic dXNlcjpwYXNz"}).status_code == 401
    assert client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {tok}tamper"}).status_code == 401

    expired_tok, _, _ = create_access_token(
        user_id=uid,
        role="user",
        settings=settings,
        expires_delta_seconds=-10,
    )
    r_exp = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {expired_tok}"})
    assert r_exp.status_code == 401
    assert r_exp.json()["error"]["code"] == "TOKEN_EXPIRED"

    # 6. Valid /auth/me + protected traffic history
    auth_hdr = {"Authorization": f"Bearer {tok}"}
    assert client.get("/api/v1/auth/me", headers=auth_hdr).status_code == 200
    assert client.get("/api/v1/traffic/history", headers=auth_hdr).status_code == 200

    # Protected operational route rejects anonymous caller when auth_required=True
    assert client.get("/api/v1/traffic/history").status_code == 401

    # 7. Logout revokes token persistently -> same token rejected with 401 TOKEN_REVOKED
    r_out = client.post("/api/v1/auth/logout", headers=auth_hdr)
    assert r_out.status_code == 200
    assert r_out.json()["data"]["revoked"] is True

    r_after = client.get("/api/v1/auth/me", headers=auth_hdr)
    assert r_after.status_code == 401
    assert r_after.json()["error"]["code"] == "TOKEN_REVOKED"


# ==============================================================================
# 2. C27 — AUTHORIZATION (USER vs ADMIN RBAC)
# ==============================================================================


def test_c27_rbac_authorization_and_account_deactivation(secured_env) -> None:
    """Verify server-side RBAC restricts /admin/* to admin role and blocks deactivated users."""
    client, _, _, _, admin_id = secured_env

    # Register and log in regular user
    client.post(
        "/api/v1/auth/register",
        json={"email": "regular@roadguard.local", "full_name": "Regular User", "password": STRONG_PASS},
    )
    u_login = client.post(
        "/api/v1/auth/login",
        json={"email": "regular@roadguard.local", "password": STRONG_PASS},
    ).json()["data"]
    user_hdr = {"Authorization": f"Bearer {u_login['access_token']}"}
    user_id = u_login["user"]["user_id"]

    # Regular user denied access to ALL admin routes -> 403 FORBIDDEN
    assert client.get("/api/v1/admin/users", headers=user_hdr).status_code == 403
    assert client.get("/api/v1/admin/system/audit", headers=user_hdr).status_code == 403
    assert client.post(
        "/api/v1/admin/users",
        headers=user_hdr,
        json={"email": "x@y.com", "full_name": "X", "password": STRONG_PASS, "role": "admin"},
    ).status_code == 403
    assert client.patch(
        f"/api/v1/admin/users/{user_id}/role",
        headers=user_hdr,
        json={"role": "admin"},
    ).status_code == 403

    # Admin logs in -> full access to admin routes
    a_tok = client.post(
        "/api/v1/auth/login",
        json={"email": "admin@roadguard.local", "password": ADMIN_PASS},
    ).json()["data"]["access_token"]
    admin_hdr = {"Authorization": f"Bearer {a_tok}"}

    r_list = client.get("/api/v1/admin/users", headers=admin_hdr)
    assert r_list.status_code == 200
    assert r_list.json()["data"]["count"] == 2
    assert "hashed_password" not in r_list.text

    r_audit = client.get("/api/v1/admin/system/audit", headers=admin_hdr)
    assert r_audit.status_code == 200
    assert JWT_TEST_SECRET not in r_audit.text

    # Admin self-demotion blocked cleanly
    assert client.patch(
        f"/api/v1/admin/users/{admin_id}/role",
        headers=admin_hdr,
        json={"role": "user"},
    ).status_code == 400

    # Admin deactivates regular user -> immediately blocks user token (401) and login (403)
    assert client.patch(
        f"/api/v1/admin/users/{user_id}/status",
        headers=admin_hdr,
        json={"is_active": False},
    ).status_code == 200
    assert client.get("/api/v1/auth/me", headers=user_hdr).status_code == 401
    assert client.post(
        "/api/v1/auth/login",
        json={"email": "regular@roadguard.local", "password": STRONG_PASS},
    ).status_code == 403


# ==============================================================================
# 3. C28 & C29 — RATE LIMITING, SIZE LIMITS, CORS, SQLI, LOG SANITIZATION
# ==============================================================================


def test_c28_rate_limit_request_size_cors_and_sqli_protection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify rate limit 429, payload size 413, CORS restrictions, production env guard & SQLi safety."""
    reset_db_manager()
    db_file = tmp_path / "sec_hardening.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    alembic_command.upgrade(_make_alembic_cfg(db_url), "head")

    # Production env requires explicit non-empty >=32-char JWT secret
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("ROADGUARD_ENV", "production")
        mp.delenv("ROADGUARD_JWT_SECRET_KEY", raising=False)
        with pytest.raises(ValueError, match="ROADGUARD_JWT_SECRET_KEY"):
            Settings.from_env(load_dotenv_file=False)

    with pytest.raises(ValidationError, match="Wildcard CORS"):
        Settings(app_env="production", cors_origins=["*"], jwt_secret_key=JWT_TEST_SECRET)

    tight_settings = Settings(
        app_env="test",
        database_url=db_url,
        auth_required=False,
        jwt_secret_key=JWT_TEST_SECRET,
        cors_origins=["http://localhost:3000"],
        rate_limit_enabled=True,
        rate_limit_requests_per_minute=10,
        rate_limit_auth_per_minute=3,
        max_request_body_bytes=1024,
    )
    app_inst = create_app(settings=tight_settings)

    # Register a bad route only on this test app to verify 500 stack-trace suppression
    @app_inst.get("/api/v1/_test_internal_boom")
    def _boom():
        raise RuntimeError(f"Secret crash details password={STRONG_PASS} bearer_leak=Bearer abc.def.ghi")

    with TestClient(app_inst, raise_server_exceptions=False) as client:
        # 1. Security headers + CORS allow vs disallow
        r_cors_ok = client.get("/api/v1/health", headers={"Origin": "http://localhost:3000"})
        assert r_cors_ok.status_code == 200
        assert r_cors_ok.headers.get("access-control-allow-origin") == "http://localhost:3000"
        assert r_cors_ok.headers.get("x-content-type-options") == "nosniff"
        assert r_cors_ok.headers.get("x-frame-options") == "DENY"

        r_cors_bad = client.get("/api/v1/health", headers={"Origin": "https://untrusted.example.com"})
        assert "access-control-allow-origin" not in r_cors_bad.headers

        # 2. Request-size limit (413 CONTENT_TOO_LARGE)
        oversized_payload = {"email": "a@b.com", "full_name": "X" * 2048, "password": STRONG_PASS}
        r_big = client.post("/api/v1/auth/register", json=oversized_payload)
        assert r_big.status_code == 413
        assert r_big.json()["error"]["code"] == "CONTENT_TOO_LARGE"

        # 3. Rate limiting on auth endpoint (limit=3/min -> 4th returns 429 + Retry-After)
        for _ in range(3):
            r_try = client.post("/api/v1/auth/login", json={"email": "nobody@roadguard.local", "password": "BadPassword1!"})
            assert r_try.status_code == 401
        r_429 = client.post("/api/v1/auth/login", json={"email": "nobody@roadguard.local", "password": "BadPassword1!"})
        assert r_429.status_code == 429
        assert r_429.json()["error"]["code"] == "RATE_LIMIT_EXCEEDED"
        assert int(r_429.headers["Retry-After"]) >= 1

        # 4. SQL injection resilience: rejected on SafeIdentifier & safely parameterized in search/history
        r_sqli_id = client.get("/api/v1/traffic/history", params={"sensor_id": "773869' OR '1'='1"})
        assert r_sqli_id.status_code == 422

        # Unrestricted / unknown AI tool blocked
        tool_res = execute_validated_tool("exec_sql", {"query": "DROP TABLE users;"})
        assert tool_res["status"] == "ERROR"
        assert "Unauthorized or unknown tool" in tool_res["error"]

        # 5. Internal unhandled 500 suppresses stack trace & secrets completely
        r_500 = client.get("/api/v1/_test_internal_boom")
        assert r_500.status_code == 500
        assert r_500.json()["error"]["code"] == "INTERNAL_SERVER_ERROR"
        assert STRONG_PASS not in r_500.text
        assert "RuntimeError" not in r_500.text
        assert "Traceback" not in r_500.text

    # Confirm users table remains completely intact after SQLi attempts
    mgr = DatabaseManager(database_url=db_url)
    try:
        with mgr.session_scope() as db:
            assert int(db.scalar(select(func.count()).select_from(User)) or 0) == 0
    finally:
        mgr.dispose()
    reset_db_manager()


def test_c29_log_secret_sanitization_and_audit_emission(secured_env, caplog: pytest.LogCaptureFixture) -> None:
    """Verify logs record auth/RBAC/error events without leaking passwords, JWTs, or API keys."""
    client, _, _, _, _ = secured_env

    # Unit check on log sanitizer
    raw = (
        "Failed auth Authorization: Bearer eyJabc.def.ghi "
        "url=postgresql://u:MySecretDBPass@db:5432/rg "
        "gemini=AIzaSyFakeKey1234567890 password=TopSecretUserPass!"
    )
    scrubbed = sanitize_sensitive_text(raw)
    assert "eyJabc.def.ghi" not in scrubbed
    assert "MySecretDBPass" not in scrubbed
    assert "AIzaSyFakeKey1234567890" not in scrubbed
    assert "TopSecretUserPass!" not in scrubbed

    captured_messages = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured_messages.append(self.format(record))

    rg_logger = logging.getLogger("roadguard")
    mem_handler = _ListHandler()
    mem_handler.setLevel(logging.INFO)
    from backend.app.core.logging import SecretSanitizingFilter
    mem_handler.addFilter(SecretSanitizingFilter())
    rg_logger.addHandler(mem_handler)
    try:
        with caplog.at_level(logging.INFO):
            client.post(
                "/api/v1/auth/register",
                json={"email": "logcheck@roadguard.local", "full_name": "Log Check", "password": STRONG_PASS},
            )
            r_login = client.post(
                "/api/v1/auth/login",
                json={"email": "logcheck@roadguard.local", "password": STRONG_PASS},
            )
            tok = r_login.json()["data"]["access_token"]
            # Trigger bad login + RBAC 403 denial
            client.post("/api/v1/auth/login", json={"email": "logcheck@roadguard.local", "password": "WrongPassword99!"})
            client.get("/api/v1/admin/users", headers={"Authorization": f"Bearer {tok}"})
    finally:
        rg_logger.removeHandler(mem_handler)

    joined_logs = "\n".join(captured_messages + [rec.getMessage() for rec in caplog.records])
    assert "AUTH_USER_REGISTERED" in joined_logs
    assert "AUTH_LOGIN_SUCCESS" in joined_logs
    assert "AUTH_LOGIN_FAILED" in joined_logs
    assert "RBAC_FORBIDDEN" in joined_logs
    assert STRONG_PASS not in joined_logs
    assert "WrongPassword99!" not in joined_logs
    assert tok not in joined_logs
    assert JWT_TEST_SECRET not in joined_logs
