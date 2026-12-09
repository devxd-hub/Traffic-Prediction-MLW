"""Pydantic Schemas for Knowledge Search (C22) & AI Chat Orchestration (C23)."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from backend.app.schemas.common import SafeIdentifier


CANONICAL_KNOWLEDGE_CATEGORIES = (
    "laws_and_regulations",
    "government_reports",
    "road_safety_guidelines",
    "research_papers",
    "technical_documentation",
)

KNOWLEDGE_CATEGORY_ALIASES = {
    "mv_act": "laws_and_regulations",
    "nhai": "government_reports",
    "who": "road_safety_guidelines",
    "research": "research_papers",
    "ml_docs": "technical_documentation",
}


class KnowledgeSearchRequest(BaseModel):
    """Request payload for C22 Knowledge Search API (Group B Hybrid RRF RAG)."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=2, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=10)
    category: Optional[
        Literal[
            "laws_and_regulations",
            "government_reports",
            "road_safety_guidelines",
            "research_papers",
            "technical_documentation",
            "mv_act",
            "nhai",
            "who",
            "research",
            "ml_docs",
        ]
    ] = None

    def normalized_category(self) -> Optional[str]:
        if self.category is None:
            return None
        return KNOWLEDGE_CATEGORY_ALIASES.get(self.category, self.category)


class KnowledgeChunkHit(BaseModel):
    """Traceable retrieved document chunk returned alongside formatted context."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    title: str
    source: str
    category: str
    page: Optional[int] = None
    section: Optional[str] = None
    excerpt: str
    score: Optional[float] = None


class KnowledgeSearchData(BaseModel):
    """Grounded RAG retrieval result with source citations."""

    model_config = ConfigDict(extra="forbid")

    query: str
    category_filter: Optional[str] = None
    total_hits: int
    context_text: str
    hits: List[KnowledgeChunkHit] = Field(default_factory=list)
    citations: List[Dict[str, Any]] = Field(default_factory=list)


class AIChatRequest(BaseModel):
    """Request payload for C23 AI Chat API connecting to Group B RoadguardOrchestrator."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(..., min_length=1, max_length=4000)
    session_id: Optional[SafeIdentifier] = Field(
        default=None,
        description="Optional conversation ID; omit to start a new session.",
    )
    traffic_input: Optional[Dict[str, Any]] = None
    risk_input: Optional[Dict[str, Any]] = None
    anomaly_input: Optional[Dict[str, Any]] = None
    scenario_input: Optional[Dict[str, Any]] = None
    identifiers: Optional[List[SafeIdentifier]] = None
    location_name: Optional[str] = Field(default=None, max_length=128)
    test_index: int = Field(default=0, ge=0)
    expect_json: bool = False
    generate_report: bool = False


class AIChatData(BaseModel):
    """Structured AI response with intent, citations, tool outputs & session context."""

    model_config = ConfigDict(extra="forbid")

    orchestration_status: str
    session_id: str
    query: str
    intent: str
    intent_confidence: float
    is_follow_up: bool
    tools_selected: List[str] = Field(default_factory=list)
    tool_outputs: List[Dict[str, Any]] = Field(default_factory=list)
    anomaly_output: Optional[Dict[str, Any]] = None
    scenario_result: Optional[Dict[str, Any]] = None
    generated_report: Optional[Dict[str, Any]] = None
    report_validation: Optional[Dict[str, Any]] = None
    answer_text: str
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    response_validation: Optional[Dict[str, Any]] = None
    citation_validation: Optional[Dict[str, Any]] = None
    session_turns_count: int = 0
    discussed_sensors: List[str] = Field(default_factory=list)
    discussed_cities: List[str] = Field(default_factory=list)
    model_name: str
    provider: str
    error: Optional[str] = None
