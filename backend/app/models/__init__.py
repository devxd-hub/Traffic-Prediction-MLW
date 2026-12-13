"""ROADGUARD Persistence ORM Models (All 14 Entities Registered on Base.metadata)."""

from .auth_and_ai import AIConversation, AIMessage, RevokedToken, ToolLog, User
from .intelligence import AnomalyEvent, Explanation, GeneratedReportArchive, KnowledgeDocument, ModelVersion, Prediction
from .road import RoadConnection, RoadSegment
from .telemetry import AccidentRecord, TrafficObservation, WeatherObservation

__all__ = [
    "AIConversation",
    "AIMessage",
    "AccidentRecord",
    "AnomalyEvent",
    "Explanation",
    "GeneratedReportArchive",
    "KnowledgeDocument",
    "ModelVersion",
    "Prediction",
    "RevokedToken",
    "RoadConnection",
    "RoadSegment",
    "ToolLog",
    "TrafficObservation",
    "User",
    "WeatherObservation",
]
