"""ROADGUARD Authentication, Account Provisioning & RBAC Services (C26–C27)."""

from .service import (
    AuthServiceError,
    authenticate_user,
    create_user_account,
    get_active_user_by_id,
    is_token_revoked,
    list_user_accounts,
    revoke_access_token,
    update_user_role,
    update_user_status,
)

__all__ = [
    "AuthServiceError",
    "authenticate_user",
    "create_user_account",
    "get_active_user_by_id",
    "is_token_revoked",
    "list_user_accounts",
    "revoke_access_token",
    "update_user_role",
    "update_user_status",
]
