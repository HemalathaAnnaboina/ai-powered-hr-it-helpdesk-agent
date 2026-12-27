"""Pydantic data contracts shared across API, LangGraph agent, RAG, and MCP layers."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr, field_validator

EMPLOYEE_ID_FULL_RE = re.compile(r"E\d{3,6}", re.ASCII)
VALID_TICKET_CATEGORIES = frozenset({"HR", "IT"})
VALID_TICKET_PRIORITIES = frozenset({"P1", "P2", "P3"})

IntentCategory = Literal[
    "employee_data",
    "hr_policy",
    "it_support",
    "ticket_management",
    "conversation_followup",
    "out_of_domain",
]


def normalize_and_validate_employee_id(value: Any) -> str:
    """Strictly validate and normalize an employee ID (e.g., E102)."""
    if not isinstance(value, str):
        raise ValueError(f"Invalid employee ID format: '{value}'. Expected format like E102.")
    if any(ch in value for ch in ("\n", "\r", "\x00")):
        raise ValueError("Invalid employee ID format: control characters are not permitted.")
    cleaned = value.strip().upper()
    if len(cleaned) > 16 or not EMPLOYEE_ID_FULL_RE.fullmatch(cleaned):
        raise ValueError(f"Invalid employee ID format: '{value}'. Expected format like E102.")
    return cleaned


class MCPEmployeeLookupInput(BaseModel):
    """Strict input schema for read-only MCP employee data tools."""

    model_config = ConfigDict(extra="forbid", strict=True)

    target_employee_id: StrictStr = Field(..., min_length=4, max_length=16)
    requester_employee_id: StrictStr = Field(..., min_length=4, max_length=16)

    @field_validator("target_employee_id", "requester_employee_id")
    @classmethod
    def _validate_emp_id(cls, value: str) -> str:
        return normalize_and_validate_employee_id(value)


class MCPTicketCreateInput(BaseModel):
    """Strict input schema for the MCP create_ticket tool."""

    model_config = ConfigDict(extra="forbid", strict=True)

    employee_id: StrictStr = Field(..., min_length=4, max_length=16)
    category: StrictStr = Field(..., min_length=2, max_length=8)
    priority: StrictStr = Field(..., min_length=2, max_length=8)
    subject: StrictStr = Field(..., min_length=3, max_length=200)
    description: StrictStr = Field(..., min_length=5, max_length=2000)
    requester_employee_id: StrictStr | None = Field(default=None, min_length=4, max_length=16)

    @field_validator("employee_id")
    @classmethod
    def _validate_employee_id(cls, value: str) -> str:
        return normalize_and_validate_employee_id(value)

    @field_validator("requester_employee_id")
    @classmethod
    def _validate_requester_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return normalize_and_validate_employee_id(value)

    @field_validator("category")
    @classmethod
    def _validate_category(cls, value: str) -> str:
        if any(ch in value for ch in ("\n", "\r", "\x00")):
            raise ValueError("Invalid ticket category: control characters are not permitted.")
        normalized = value.strip().upper()
        if normalized not in VALID_TICKET_CATEGORIES:
            raise ValueError("Invalid ticket category. Expected 'HR' or 'IT'.")
        return normalized

    @field_validator("priority")
    @classmethod
    def _validate_priority(cls, value: str) -> str:
        if any(ch in value for ch in ("\n", "\r", "\x00")):
            raise ValueError("Invalid ticket priority: control characters are not permitted.")
        normalized = value.strip().upper()
        if normalized not in VALID_TICKET_PRIORITIES:
            raise ValueError("Invalid ticket priority. Expected 'P1', 'P2', or 'P3'.")
        return normalized

    @field_validator("subject")
    @classmethod
    def _validate_subject(cls, value: str) -> str:
        if "\x00" in value or "\n" in value or "\r" in value:
            raise ValueError("Invalid ticket subject: control characters are not permitted.")
        cleaned = value.strip()
        if len(cleaned) < 3 or len(cleaned) > 200:
            raise ValueError("Ticket subject must be between 3 and 200 characters.")
        return cleaned

    @field_validator("description")
    @classmethod
    def _validate_description(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("Invalid ticket description: null bytes are not permitted.")
        cleaned = value.strip()
        if len(cleaned) < 5 or len(cleaned) > 2000:
            raise ValueError("Ticket description must be between 5 and 2000 characters.")
        return cleaned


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
    history: list[dict[str, Any]] = Field(
        default_factory=list,
        max_length=20,
        description="Optional recent conversation turns for follow-up context.",
    )


class ChatResponse(BaseModel):
    """Structured response payload returned by /chat and /voice."""

    answer: str
    intent: str | None = None
    route: Literal[
        "greeting",
        "conversation_followup",
        "rag",
        "it_support",
        "employee_db",
        "ticket",
        "blocked",
        "out_of_domain",
        "auth_required",
        "no_source",
    ]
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

    model_config = ConfigDict(extra="forbid")

    employee_id: str = Field(..., min_length=4, max_length=16)
    category: Literal["HR", "IT"]
    priority: Literal["P1", "P2", "P3"] = "P3"
    subject: str = Field(..., min_length=3, max_length=200)
    description: str = Field(..., min_length=5, max_length=2000)

    @field_validator("employee_id")
    @classmethod
    def _validate_emp(cls, value: str) -> str:
        return normalize_and_validate_employee_id(value)


class HealthResponse(BaseModel):
    """Service health and capability status."""

    status: str
    llm_provider: str
    db_backend: str
    db_error: str | None = None
    rag_chunks_indexed: int
    embedding_backend: str
    whisper_available: bool
    tts_provider: str
