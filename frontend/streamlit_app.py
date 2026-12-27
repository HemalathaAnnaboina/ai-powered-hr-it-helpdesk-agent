"""Streamlit UI for the AI-Powered HR & IT Helpdesk Agent."""

from __future__ import annotations

import base64
import json
import os

import httpx
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Acme HR & IT Helpdesk Agent",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Acme Tech Corp — AI HR & IT Helpdesk Agent")
st.caption(
    "LangGraph · Gemini API · ChromaDB RAG · PostgreSQL MCP Server · Security Guardrails · Whisper & TTS"
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_created_ticket" not in st.session_state:
    st.session_state.last_created_ticket = None


def _fetch_health() -> tuple[dict | None, str | None]:
    try:
        resp = httpx.get(f"{BACKEND_URL}/health", timeout=5.0)
        if resp.status_code == 200:
            return resp.json(), None
        return None, f"Health check returned HTTP {resp.status_code}"
    except Exception as exc:
        return None, str(exc)


def _extract_error_detail(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict) and "detail" in data:
            return str(data["detail"])
    except Exception:
        pass
    return resp.text or f"HTTP {resp.status_code}"


def _render_assistant_message(msg: dict) -> None:
    security = msg.get("security", {})
    route = msg.get("route", "rag")

    if route in {"blocked", "out_of_domain", "auth_required"} or not security.get("allowed", True):
        category = security.get("category", route)
        st.error(f"**Security / Access Control [{category}]**\n\n{msg['content']}")
    elif route == "no_source":
        st.warning(msg["content"])
    else:
        st.markdown(msg["content"])

    meta_parts = [f"Route: `{route}`"]
    if msg.get("intent"):
        meta_parts.append(f"Intent: `{msg['intent']}`")
    if msg.get("tool_used"):
        meta_parts.append(f"MCP Tool: `{msg['tool_used']}`")
    if msg.get("db_backend"):
        meta_parts.append(f"DB: `{msg['db_backend']}`")
    if msg.get("llm_mode"):
        meta_parts.append(f"LLM: `{msg['llm_mode']}`")
    if security.get("redactions_applied"):
        meta_parts.append(f"Redactions: `{', '.join(security['redactions_applied'])}`")
    st.caption(" · ".join(meta_parts))

    if msg.get("transcript"):
        st.info(f"**Voice Transcript (Whisper):** {msg['transcript']}")

    if msg.get("audio_base64") and msg.get("audio_mime_type"):
        audio_bytes = base64.b64decode(msg["audio_base64"])
        st.audio(audio_bytes, format=msg["audio_mime_type"])

    citations = msg.get("citations") or []
    if citations:
        with st.expander(f"📚 Policy Citations ({len(citations)})", expanded=True):
            for idx, c in enumerate(citations, start=1):
                st.markdown(
                    f"**{idx}. {c['document']}** — *Section: {c['section']}* "
                    f"(Relevance: `{c['relevance_score']:.2f}`)"
                )
                st.code(c["snippet"], language="markdown")

    if msg.get("ticket_created"):
        tkt = msg["ticket_created"]
        st.success(
            f"Ticket Created: `{tkt.get('ticket_id')}` "
            f"({tkt.get('category')} · {tkt.get('priority')} · {tkt.get('status')})"
        )


health, health_err = _fetch_health()

# Top status bar showing backend, database backend, and connection transparency
if health:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Backend API", "Connected")
    db_name = health.get("db_backend", "unknown")
    c2.metric("Database Backend", db_name)
    c3.metric("LLM Mode", health.get("llm_provider", "unknown"))
    c4.metric(
        "RAG & Voice",
        f"{health.get('rag_chunks_indexed', 0)} chunks · {'Whisper OK' if health.get('whisper_available') else 'No Whisper'}",
    )
    if db_name == "postgresql":
        st.success("**PostgreSQL Connected:** MCP employee tools are querying live read-only PostgreSQL (`postgresql`).")
    elif db_name == "sqlite-fallback":
        st.warning(
            "**Database Notice:** PostgreSQL is currently unreachable, so the read-only SQLite fallback "
            f"(`sqlite-fallback`) is active. Connection detail: `{health.get('db_error') or 'connection failed'}`"
        )
    elif db_name == "unavailable":
        st.error(
            "**Database Error:** PostgreSQL is unreachable and SQLite fallback is disabled. "
            f"Detail: `{health.get('db_error') or 'connection failed'}`"
        )
else:
    st.error(f"**Backend Unreachable** at `{BACKEND_URL}` ({health_err})")


with st.sidebar:
    st.header("🔐 Employee Identity")
    employee_id = st.text_input(
        "Employee ID",
        value="E102",
        placeholder="e.g., E101, E102 (leave blank for anonymous)",
        help="Required for personal database lookups and ticket creation. Leave blank to test authorization blocks.",
    ).strip()

    include_audio_for_text = st.checkbox("Synthesize TTS audio for text replies", value=False)

    st.divider()
    st.header("🎙️ Voice Input (Whisper STT)")
    recorded_audio = st.audio_input("Click microphone to record question")
    uploaded_audio = st.file_uploader("Or upload a WAV/MP3 audio question", type=["wav", "mp3", "ogg", "webm"])

    if st.button("Send Voice Question", use_container_width=True):
        audio_source = recorded_audio or uploaded_audio
        if audio_source is None:
            st.warning("Please record or upload an audio clip first.")
        else:
            with st.spinner("Transcribing with Whisper and running Helpdesk Agent..."):
                try:
                    raw_bytes = audio_source.getvalue()
                    filename = getattr(audio_source, "name", "voice.wav") or "voice.wav"
                    mime_type = getattr(audio_source, "type", None) or "audio/wav"
                    files = {"audio": (filename, raw_bytes, mime_type)}
                    recent_history = [
                        {
                            "role": m["role"],
                            "content": m["content"],
                            "route": m.get("route"),
                            "intent": m.get("intent"),
                        }
                        for m in st.session_state.messages[-6:]
                    ]
                    data = {
                        "employee_id": employee_id,
                        "include_audio": "true",
                        "history": json.dumps(recent_history),
                    }
                    resp = httpx.post(f"{BACKEND_URL}/voice", files=files, data=data, timeout=90.0)
                    if resp.status_code == 200:
                        payload = resp.json()
                        st.session_state.messages.append(
                            {
                                "role": "user",
                                "content": f"🎙️ *(Voice)* {payload.get('transcript', '')}",
                            }
                        )
                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": payload["answer"],
                                "intent": payload.get("intent"),
                                "route": payload["route"],
                                "citations": payload.get("citations", []),
                                "security": payload.get("security", {}),
                                "tool_used": payload.get("tool_used"),
                                "ticket_created": payload.get("ticket_created"),
                                "transcript": payload.get("transcript"),
                                "audio_base64": payload.get("audio_base64"),
                                "audio_mime_type": payload.get("audio_mime_type"),
                                "llm_mode": payload.get("llm_mode"),
                                "db_backend": payload.get("db_backend"),
                            }
                        )
                        st.rerun()
                    else:
                        st.error(f"Voice error ({resp.status_code}): {_extract_error_detail(resp)}")
                except Exception as exc:
                    st.error(f"Failed to contact backend /voice: {exc}")

    st.divider()
    st.header("🎫 Quick Support Ticket")
    with st.form("quick_ticket_form"):
        t_cat = st.selectbox("Category", ["IT", "HR"])
        t_prio = st.selectbox("Priority", ["P2", "P3", "P1"])
        t_subj = st.text_input("Subject", placeholder="VPN keeps disconnecting")
        t_desc = st.text_area("Description", placeholder="Describe your unresolved issue...")
        submitted = st.form_submit_button("Create Mock Ticket")
        if submitted:
            if not employee_id:
                st.error("Please enter your Employee ID above to create a ticket.")
            elif len(t_subj.strip()) < 3 or len(t_desc.strip()) < 5:
                st.error("Subject (min 3 chars) and description (min 5 chars) are required.")
            else:
                with st.spinner("Creating support ticket via MCP..."):
                    try:
                        r = httpx.post(
                            f"{BACKEND_URL}/tickets",
                            json={
                                "employee_id": employee_id,
                                "category": t_cat,
                                "priority": t_prio,
                                "subject": t_subj.strip(),
                                "description": t_desc.strip(),
                            },
                            timeout=20.0,
                        )
                        if r.status_code == 200:
                            tkt = r.json().get("ticket", {})
                            st.session_state.last_created_ticket = tkt
                        else:
                            st.error(f"Ticket creation rejected: {_extract_error_detail(r)}")
                    except Exception as exc:
                        st.error(f"Ticket creation failed: {exc}")

    if st.session_state.last_created_ticket:
        tkt = st.session_state.last_created_ticket
        st.success(
            f"Ticket Confirmed: `{tkt.get('ticket_id')}`\n\n"
            f"- Employee: `{tkt.get('employee_id')}`\n"
            f"- Category / Priority: `{tkt.get('category')}` / `{tkt.get('priority')}`\n"
            f"- Status: `{tkt.get('status')}`"
        )

    if employee_id:
        with st.expander("📋 Stored Tickets for Employee", expanded=False):
            try:
                t_resp = httpx.get(
                    f"{BACKEND_URL}/tickets",
                    params={"employee_id": employee_id},
                    timeout=5.0,
                )
                if t_resp.status_code == 200:
                    tickets = t_resp.json().get("tickets", [])
                    if not tickets:
                        st.caption(f"No mock tickets recorded for {employee_id}.")
                    else:
                        for item in reversed(tickets[-5:]):
                            st.markdown(
                                f"- **`{item.get('ticket_id')}`** [{item.get('category')} | {item.get('priority')} | {item.get('status')}] — {item.get('subject')}"
                            )
                else:
                    st.error(_extract_error_detail(t_resp))
            except Exception as exc:
                st.caption(f"Unable to fetch tickets: {exc}")

    st.divider()
    st.header("🩺 System Status")
    if health:
        st.success("Backend Connected")
        if st.button("Reindex Policy Docs", use_container_width=True):
            with st.spinner("Re-indexing ChromaDB policy documents..."):
                try:
                    rx = httpx.post(f"{BACKEND_URL}/policies/reindex", timeout=30.0)
                    if rx.status_code == 200:
                        rx_body = rx.json()
                        st.success(f"Re-indexed {rx_body.get('reindexed_chunks')} chunks.")
                    else:
                        st.error(_extract_error_detail(rx))
                except Exception as exc:
                    st.error(f"Re-index failed: {exc}")
        st.json(health)
    else:
        st.error(f"Backend unreachable at {BACKEND_URL}")

# Render existing chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(message["content"])
        else:
            _render_assistant_message(message)

# Text chat input
if prompt := st.chat_input("Ask an HR policy, IT support, or personal leave balance question..."):
    prior_history = [
        {
            "role": m["role"],
            "content": m["content"],
            "route": m.get("route"),
            "intent": m.get("intent"),
        }
        for m in st.session_state.messages[-6:]
    ]
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Running security guardrails and LangGraph agent..."):
            try:
                resp = httpx.post(
                    f"{BACKEND_URL}/chat",
                    json={
                        "question": prompt,
                        "employee_id": employee_id or None,
                        "include_audio": include_audio_for_text,
                        "history": prior_history,
                    },
                    timeout=60.0,
                )
                if resp.status_code == 200:
                    payload = resp.json()
                    msg_obj = {
                        "role": "assistant",
                        "content": payload["answer"],
                        "intent": payload.get("intent"),
                        "route": payload["route"],
                        "citations": payload.get("citations", []),
                        "security": payload.get("security", {}),
                        "tool_used": payload.get("tool_used"),
                        "ticket_created": payload.get("ticket_created"),
                        "audio_base64": payload.get("audio_base64"),
                        "audio_mime_type": payload.get("audio_mime_type"),
                        "llm_mode": payload.get("llm_mode"),
                        "db_backend": payload.get("db_backend"),
                    }
                    _render_assistant_message(msg_obj)
                    st.session_state.messages.append(msg_obj)
                else:
                    st.error(f"Backend error ({resp.status_code}): {_extract_error_detail(resp)}")
            except Exception as exc:
                st.error(f"Could not connect to backend API at {BACKEND_URL}: {exc}")
