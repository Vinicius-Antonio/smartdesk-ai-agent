"""Contratos de dados (Pydantic v2) para o SmartDesk AI Agent."""

from app.schemas.chat import (
    HandoffSummary,
    IntentClassification,
    IntentType,
    SessionDetailResponse,
    SessionMessage,
    TelemetryData,
    WebhookRequest,
    WebhookResponse,
)

__all__ = [
    "HandoffSummary",
    "IntentClassification",
    "IntentType",
    "SessionDetailResponse",
    "SessionMessage",
    "TelemetryData",
    "WebhookRequest",
    "WebhookResponse",
]
