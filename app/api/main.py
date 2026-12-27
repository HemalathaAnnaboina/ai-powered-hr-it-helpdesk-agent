"""FastAPI backend exposing /health, /chat, /voice, /tickets, and /policies/reindex."""

from __future__ import annotations

import base64
import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.agent.graph import run_helpdesk_agent
from app.config import get_settings
from app.mcp_server.client import call_mcp_tool
from app.mcp_server.db import detect_db_backend, detect_db_status, list_mock_tickets
from app.rag.retriever import get_policy_retriever
from app.schemas import ChatRequest, ChatResponse, HealthResponse, TicketCreateRequest
from app.voice.stt import is_whisper_available, transcribe_audio_bytes
from app.voice.tts import synthesize_speech

settings = get_settings()
logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Pre-warm RAG index on startup."""
    retriever = get_policy_retriever()
    logger.info(
        "Helpdesk backend started (chunks=%d, embeddings=%s, db=%s).",
        retriever.store.count(),
        retriever.store.embedding_backend,
        detect_db_backend(),
    )
    yield


app = FastAPI(
    title="AI-Powered HR & IT Helpdesk Agent API",
    version="1.0.0",
    description="LangGraph + RAG + PostgreSQL MCP + Security Guardrails + Whisper/TTS Helpdesk API",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return operational status of LLM, DB, RAG vector store, and voice stack."""
    from app.llm.gemini_client import get_llm_client

    retriever = get_policy_retriever()
    llm = get_llm_client()
    db_status = detect_db_status()
    return HealthResponse(
        status="ok",
        llm_provider=llm.provider_mode,
        db_backend=str(db_status["backend"]),
        db_error=db_status.get("error"),
        rag_chunks_indexed=retriever.store.count(),
        embedding_backend=retriever.store.embedding_backend,
        whisper_available=is_whisper_available(),
        tts_provider=settings.tts_provider,
    )


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """Process a text helpdesk query through guardrails and LangGraph."""
    response = run_helpdesk_agent(
        question=request.question,
        employee_id=request.employee_id,
        history=request.history,
    )
    if request.include_audio:
        audio_bytes, mime_type, _ = synthesize_speech(response.answer)
        if audio_bytes and mime_type:
            response.audio_base64 = base64.b64encode(audio_bytes).decode("ascii")
            response.audio_mime_type = mime_type
    return response


@app.post("/voice", response_model=ChatResponse)
async def voice(
    audio: UploadFile = File(...),
    employee_id: str | None = Form(default=None),
    include_audio: bool = Form(default=True),
    history: str | None = Form(default=None),
) -> ChatResponse:
    """Transcribe voice input with Whisper, run identical agent/guardrails, and return TTS audio."""
    audio_bytes = await audio.read()
    stt_result = transcribe_audio_bytes(audio_bytes)
    if not stt_result["success"]:
        raise HTTPException(status_code=400, detail=f"Speech-to-text failed: {stt_result['error']}")

    transcript = str(stt_result["text"]).strip()
    if not transcript:
        raise HTTPException(status_code=400, detail="No speech could be transcribed from the audio.")

    parsed_history: list[dict] = []
    if history:
        try:
            raw_hist = json.loads(history)
            if isinstance(raw_hist, list):
                parsed_history = [item for item in raw_hist if isinstance(item, dict)][-20:]
        except json.JSONDecodeError:
            parsed_history = []

    response = run_helpdesk_agent(
        question=transcript,
        employee_id=employee_id,
        history=parsed_history,
    )
    response.transcript = transcript

    if include_audio:
        tts_bytes, mime_type, _ = synthesize_speech(response.answer)
        if tts_bytes and mime_type:
            response.audio_base64 = base64.b64encode(tts_bytes).decode("ascii")
            response.audio_mime_type = mime_type

    return response


@app.post("/tickets")
async def create_ticket(request: TicketCreateRequest):
    """Create a mock helpdesk ticket through the MCP create_ticket tool."""
    result = await call_mcp_tool(
        "create_ticket",
        {
            "employee_id": request.employee_id,
            "requester_employee_id": request.employee_id,
            "category": request.category,
            "priority": request.priority,
            "subject": request.subject,
            "description": request.description,
        },
    )
    if not result.get("created"):
        raise HTTPException(status_code=400, detail=result.get("error", "Ticket creation failed."))
    return result


@app.get("/tickets")
def get_tickets(employee_id: str | None = None):
    """List mock helpdesk tickets (optionally scoped to an employee ID)."""
    try:
        return {"tickets": list_mock_tickets(employee_id)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/policies/reindex")
def reindex_policies():
    """Rebuild ChromaDB index from policy Markdown files."""
    retriever = get_policy_retriever()
    count = retriever.store.ensure_indexed(force_reindex=True)
    return {"reindexed_chunks": count, "embedding_backend": retriever.store.embedding_backend}
