"""Lightweight Session-Isolated Conversation Context Memory (B32)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence
import uuid


@dataclass(frozen=True)
class ConversationTurnSummary:
    """Compact turn memory record omitting heavy raw feature arrays."""

    turn_index: int
    timestamp_utc: str
    user_query: str
    intent: str
    sub_focus: Optional[str]
    answer_summary: str
    tools_invoked: List[str] = field(default_factory=list)
    citation_markers: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ConversationSession:
    """Isolated conversation state holding only useful artifacts and entities per session."""

    session_id: str
    max_turns: int = 10
    turns: List[ConversationTurnSummary] = field(default_factory=list)
    discussed_sensors: List[str] = field(default_factory=list)
    discussed_cities: List[str] = field(default_factory=list)
    last_intent: Optional[str] = None
    last_traffic_prediction: Optional[Dict[str, Any]] = None
    last_risk_prediction: Optional[Dict[str, Any]] = None
    last_risk_scenario_input: Optional[Dict[str, Any]] = None
    last_anomaly_event: Optional[Dict[str, Any]] = None
    last_explanation: Optional[Dict[str, Any]] = None
    last_comparison: Optional[Dict[str, Any]] = None
    last_risk_report: Optional[Dict[str, Any]] = None
    last_historical_accidents: Optional[Dict[str, Any]] = None
    last_citations: List[Dict[str, Any]] = field(default_factory=list)

    def record_sensor(self, sensor_id: Optional[str]) -> None:
        if sensor_id and sensor_id.strip():
            sid = sensor_id.strip()
            if sid not in self.discussed_sensors:
                self.discussed_sensors.append(sid)

    def record_city(self, city: Optional[str]) -> None:
        if city and city.strip():
            cname = city.strip()
            if cname not in self.discussed_cities:
                self.discussed_cities.append(cname)

    def append_turn(
        self,
        *,
        user_query: str,
        intent: str,
        sub_focus: Optional[str],
        answer_text: str,
        tools_invoked: Sequence[str],
        citations: Sequence[Mapping[str, Any]],
    ) -> None:
        self.last_intent = intent
        summary = answer_text.strip()
        if len(summary) > 360:
            summary = summary[:360].rsplit(" ", 1)[0] + "..."
        self.turns.append(
            ConversationTurnSummary(
                turn_index=len(self.turns) + 1,
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                user_query=user_query,
                intent=intent,
                sub_focus=sub_focus,
                answer_summary=summary,
                tools_invoked=list(tools_invoked),
                citation_markers=[str(c.get("marker", "")) for c in citations if c.get("marker")],
            )
        )
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns :]
        if citations:
            self.last_citations = [dict(c) for c in citations]

    def build_relevant_history_summary(self, *, max_recent_turns: int = 3) -> Dict[str, Any]:
        """Return compact dictionary summarizing prior session artifacts cleanly."""
        return {
            "session_id": self.session_id,
            "turn_count": len(self.turns),
            "discussed_sensors": list(self.discussed_sensors),
            "discussed_cities": list(self.discussed_cities),
            "recent_turns": [t.to_dict() for t in self.turns[-max_recent_turns:]],
            "last_traffic_prediction": self.last_traffic_prediction,
            "last_risk_prediction": self.last_risk_prediction,
            "last_anomaly_event": self.last_anomaly_event,
            "last_explanation": self.last_explanation,
            "last_comparison": self.last_comparison,
            "last_risk_report": self.last_risk_report,
        }


class SessionContextStore:
    """In-memory multi-session store keeping conversation contexts strictly isolated."""

    def __init__(self, max_turns_per_session: int = 10) -> None:
        self._sessions: Dict[str, ConversationSession] = {}
        self.max_turns_per_session = int(max_turns_per_session)

    def get_or_create(self, session_id: Optional[str] = None) -> ConversationSession:
        sid = session_id.strip() if (isinstance(session_id, str) and session_id.strip()) else str(uuid.uuid4())
        if sid not in self._sessions:
            self._sessions[sid] = ConversationSession(
                session_id=sid,
                max_turns=self.max_turns_per_session,
            )
        return self._sessions[sid]

    def get(self, session_id: str) -> Optional[ConversationSession]:
        return self._sessions.get(session_id)

    def clear_session(self, session_id: str) -> bool:
        return self._sessions.pop(session_id, None) is not None

    def list_session_ids(self) -> List[str]:
        return sorted(self._sessions.keys())
