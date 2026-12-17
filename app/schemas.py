"""Pydantic data contracts shared across API, LangGraph agent, RAG, and MCP layers."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    """Document citation returned for RAG-grounded answers."""

    document: str
    section: str
    relevance_score: float = Field(ge=0.0, le=1.0)
    snippet: str


class SecurityCheckResult(BaseModel):
    """Outcome of input or output security guardrail checks."""

    allowed: bool
    category: Literal[
        "safe",
        "prompt_injection",
        "sql_injection",
        "out_of_domain",
        "unauthorized_access",
        "output_validation_failed",
    ]
    reason: str = ""
    redactions_applied: list[str] = Field(default_factory=list)


class ChatRequest(BaseModel):
    """Request payload for /chat endpoint."""

    question: str = Field(..., min_length=1, max_length=2000)
    employee_id: str | None = Field(
        default=None,
        description="Authenticated employee ID making the request (e.g., E102).",
    )
    include_audio: bool = Field(default=False, description="Whether to synthesize TTS audio.")


class ChatResponse(BaseModel):
    """Structured response payload returned by /chat and /voice."""

    answer: str
    route: Literal["rag", "database", "ticket", "blocked", "out_of_domain", "auth_required", "no_source"]
    citations: list[Citation] = Field(default_factory=list)
    security: SecurityCheckResult
    tool_used: str | None = None
    ticket_created: dict[str, Any] | None = None
    transcript: str | None = None
    audio_base64: str | None = None
    audio_mime_type: str | None = None
    llm_mode: str = "gemini"
    db_backend: str | None = None


class TicketCreateRequest(BaseModel):
    """Request payload for creating a mock helpdesk ticket."""

    employee_id: str = Field(..., pattern=r"^E\d{3,6}$")
    category: Literal["HR", "IT"]
    priority: Literal["P1", "P2", "P3"] = "P3"
    subject: str = Field(..., min_length=3, max_length=200)
    description: str = Field(..., min_length=5, max_length=2000)


class HealthResponse(BaseModel):
    """Service health and capability status."""

    status: str
    llm_provider: str
    db_backend: str
    rag_chunks_indexed: int
    embedding_backend: str
    whisper_available: bool
    tts_provider: str
