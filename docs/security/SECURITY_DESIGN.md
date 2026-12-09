# ROADGUARD — Milestone C.5 Authentication & Security Design (`C26–C29`)

## 1. Unified Authentication Architecture (`C26`)

ROADGUARD enforces a **single unified authentication pipeline** (`backend/app/api/v1/deps.py` -> `resolve_principal_optional`), avoiding competing auth systems:

1. **Password Storage (`backend/app/core/security.py`):**
   - Passwords are hashed using Python standard library `hashlib.scrypt` (`N=16384`, `r=8`, `p=1`, `dklen=32`) with a 16-byte CSPRNG salt per user (`scrypt$16384$8$1$<salt_b64>$<hash_b64>`).
   - Constant-time verification (`hmac.compare_digest`), plus constant-time `verify_dummy_password()` on unknown email addresses to prevent user enumeration timing leaks.
   - Minimum strength enforced (`10..128` characters, at least one letter and one digit/symbol, zero null bytes). Plaintext passwords are never stored, serialized, or logged.

2. **Signed Bearer Access Tokens (`PyJWT` HS256):**
   - Issued by `POST /api/v1/auth/login` containing explicit `sub` (`user_id`), `role` (`"user" | "admin"`), `jti` (UUIDv4 hex), `type="access"`, `iat`, and `exp`.
   - Algorithm pinned strictly to `["HS256"]` (`options={"require": ["sub", "role", "jti", "exp", "iat"]}`).
   - In `production`, `ROADGUARD_JWT_SECRET_KEY` (>= 32 chars) is mandatory at startup (`Settings.from_env`). In `development`/`test`, an ephemeral CSPRNG secret is generated if unset so zero hardcoded fallback strings exist.

3. **Token Revocation & Account Deactivation (`RevokedToken`):**
   - Alembic migration `20261209_0003_auth_revoked_tokens` adds `revoked_tokens (jti PK, user_id FK, expires_at_utc, revoked_at_utc)`.
   - `POST /api/v1/auth/logout` persists the token's `jti` into `revoked_tokens`. Every authenticated request checks both `revoked_tokens` AND live `users.is_active` status, so logged-out or deactivated accounts are rejected immediately (`401`).

4. **Service Key Compatibility:**
   - Optional `X-API-Key` support (`ROADGUARD_API_KEY_HEADER_ENABLED=true`) resolves into the same `AuthenticatedPrincipal` model using constant-time `hmac.compare_digest`, rather than running a parallel authorization path. Invalid Bearer tokens are always rejected with `401` even in dev/test mode.

---

## 2. Authorization & Role-Based Access Control (`C27`)

Authorization is enforced strictly on the backend via `get_current_user` and `require_roles(...)`:

| Role | Privileges & Protected Endpoints | Restrictions |
|---|---|---|
| **`user`** *(legacy `'analyst'` mapped cleanly)* | `GET /api/v1/auth/me`, `POST /api/v1/auth/logout`; all operational routes (`/traffic/*`, `/risk/*`, `/anomalies/*`, `/knowledge/*`, `/ai/*`, `/scenarios/*`, `/reports/*`) | Self-registration always forces `role="user"` (`extra="forbid"` rejects client-supplied `"role": "admin"` with `422`); receives `403 FORBIDDEN` on `/api/v1/admin/*` |
| **`admin`** | Full `user` privileges plus `GET /api/v1/admin/users`, `POST /api/v1/admin/users`, `PATCH /api/v1/admin/users/{user_id}/role`, `PATCH /api/v1/admin/users/{user_id}/status`, `GET /api/v1/admin/system/audit` | Cannot demote or deactivate own active admin account (`400`); initial admin accounts must be provisioned via DB seed / CLI or existing admin |

- **Environment Enforcement:** `ROADGUARD_AUTH_REQUIRED` defaults to `true` when `app_env` is `"production"` or `"staging"` (requiring credentials on all operational C16–C25 endpoints), and `false` only in `"development"`/`"test"` unless explicitly enabled. `/auth/me`, `/auth/logout`, and `/admin/*` always enforce Bearer JWT regardless of `ROADGUARD_AUTH_REQUIRED`.

---

## 3. API Security Controls (`C28`)

- **Input Validation:** Strict Pydantic v2 `extra="forbid"`, `SafeIdentifier` (blocks `..`, `/`, `\`, SQL/control metacharacters), `ValidEmail`, `UTCTimestamp`, `FiniteFloat` (blocks booleans/`NaN`/`Inf`), and WGS84 coordinate bounds.
- **SQL Injection Prevention:** All database operations use SQLAlchemy 2.0 parameterized statements/ORM expressions (`select(...).where(...)`); no raw string SQL concatenation exists.
- **CORS Restrictions:** Configurable `ROADGUARD_CORS_ORIGINS`; explicit method allowlist (`GET`, `POST`, `PATCH`, `DELETE`, `OPTIONS`) and header allowlist (`Authorization`, `Content-Type`, `X-API-Key`, `X-Request-ID`). Wildcard `"*"` is blocked at startup in `production` and automatically disables `allow_credentials`.
- **Rate Limiting:** App-scoped thread-safe `SlidingWindowRateLimiter` (60-second window) enforcing separate throttles for auth routes (`ROADGUARD_RATE_LIMIT_AUTH_RPM`, default `30/min`) and general API routes (`ROADGUARD_RATE_LIMIT_RPM`, default `120/min`), returning `429 RATE_LIMIT_EXCEEDED` with `Retry-After`. (`/api/v1/health` exempt for liveness probes.)
- **Request-Size Limits & Security Headers:** Middleware enforces `ROADGUARD_MAX_REQUEST_BODY_BYTES` (default `1,048,576` bytes = 1 MiB) via both `Content-Length` and buffered body checks, returning `413 CONTENT_TOO_LARGE`. Responses include `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, and `Cache-Control: no-store` on `/auth/` and `/admin/` routes.
- **AI Tool & File Safety:** Group B tool calls pass through allowlisted `ROADGUARD_TOOLS` + Pydantic validation in `execute_validated_tool` (no arbitrary shell/SQL/filesystem access); zero user file-upload endpoints are exposed.

---

## 4. Structured Logging & Error Handling (`C29`)

- **Secret Sanitization (`backend/app/core/logging.py`):** `SecretSanitizingFilter` + `sanitize_sensitive_text()` redact Bearer JWTs, database DSN passwords, `AIza...` keys, and credential `key=value` fragments before log emission.
- **Audit Telemetry:** `log_structured_event()` emits single-line JSON events across `roadguard.security.*`, `roadguard.api.*`, and `roadguard.services.*` for:
  - Registration, login successes/failures, invalid/expired/revoked tokens, logouts
  - RBAC `403` denials and admin user/role/status mutations
  - Rate limit (`429`) and oversized payload (`413`) rejections
  - Request validation (`422`), AI tool failures, database failures, and unhandled `500` exceptions
- **Safe Client Error Responses:** Global exception handlers (`backend/app/core/exceptions.py`) serialize sanitized `ErrorResponse` JSON without ever returning stack traces, internal class names, file paths, password hashes, or API keys.

---

## 5. Known Limitations & Operational Requirements

1. **In-Memory Rate Limiter Scope:** `SlidingWindowRateLimiter` is process-local; multi-worker horizontal deployments should back rate limits with Redis or an ingress API gateway.
2. **Initial Admin Provisioning:** Because self-registration intentionally forbids assigning `"admin"`, production deployments must bootstrap the first administrator directly via database migration/CLI (`create_user_account(..., role="admin")`) before calling `/api/v1/admin/users`.
3. **Host `.env` / PostgreSQL Setup:** Automated security & RBAC tests ran against Alembic-migrated isolated SQLite databases with test secrets; production deployment requires setting a strong `ROADGUARD_JWT_SECRET_KEY`, `ROADGUARD_DATABASE_URL`, and TLS/HTTPS termination at the reverse proxy.
4. **Refresh Tokens:** Single short-lived access tokens (`60m` default) with explicit DB JTI revocation are implemented; refresh-token rotation and MFA are not yet implemented.
