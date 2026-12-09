"""User, AI Conversation, Message & Tool Execution Log Models (C7)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database.base import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    """ROADGUARD application user account metadata."""

    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    full_name: Mapped[str] = mapped_column(String(160), nullable=False)
    role: Mapped[str] = mapped_column(String(32), default="analyst", nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)

    conversations = relationship("AIConversation", back_populates="user")
    revoked_tokens = relationship("RevokedToken", back_populates="user", cascade="all, delete-orphan")


class RevokedToken(Base):
    """Persisted JWT revocation blacklist supporting explicit logout & token invalidation (C26)."""

    __tablename__ = "revoked_tokens"

    jti: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("users.user_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    expires_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    revoked_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)

    user = relationship("User", back_populates="revoked_tokens")


class AIConversation(Base):
    """Persistent conversation session backing Group B B32 SessionContextStore."""

    __tablename__ = "ai_conversations"

    conversation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[Optional[str]] = mapped_column(
        String(64),
        ForeignKey("users.user_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    title: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    last_intent: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    discussed_sensors_json: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    discussed_cities_json: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    created_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)
    updated_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, onupdate=_utc_now, nullable=False)

    user = relationship("User", back_populates="conversations")
    messages = relationship("AIMessage", back_populates="conversation", cascade="all, delete-orphan")


class AIMessage(Base):
    """Individual turn in a persisted AI conversation with citations & validation audit."""

    __tablename__ = "ai_messages"

    message_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("ai_conversations.conversation_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    role: Mapped[str] = mapped_column(String(32), nullable=False)  # user | assistant
    content: Mapped[str] = mapped_column(Text, nullable=False)
    intent: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    llm_model_name: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    validation_status: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    citations_json: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    created_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)

    conversation = relationship("AIConversation", back_populates="messages")
    tool_logs = relationship("ToolLog", back_populates="message")


class ToolLog(Base):
    """Auditable tool invocation trace linked to an AI conversation turn."""

    __tablename__ = "tool_logs"

    log_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("ai_conversations.conversation_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    message_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("ai_messages.message_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    tool_name: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    arguments_json: Mapped[dict] = mapped_column(JSON, nullable=False)
    execution_status: Mapped[str] = mapped_column(String(32), nullable=False)  # OK | UNAVAILABLE | ERROR
    latency_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at_utc: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utc_now, nullable=False)

    message = relationship("AIMessage", back_populates="tool_logs")
