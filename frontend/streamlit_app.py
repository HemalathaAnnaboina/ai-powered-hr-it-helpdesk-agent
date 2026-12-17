"""Streamlit UI for the AI-Powered HR & IT Helpdesk Agent."""

from __future__ import annotations

import base64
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
    "Powered by LangGraph · Gemini API · ChromaDB RAG · PostgreSQL MCP Server · Security Guardrails · Whisper & TTS"
)

if "messages" not in st.session_state:
    st.session_state.messages = []


def _fetch_health() -> dict | None:
    try:
        resp = httpx.get(f"{BACKEND_URL}/health", timeout=5.0)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        return None
    return None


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
        st.success(f"Ticket Created: `{msg['ticket_created'].get('ticket_id')}`")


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
                    files = {"audio": (filename, raw_bytes, "audio/wav")}
                    data = {"employee_id": employee_id, "include_audio": "true"}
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
                        st.error(f"Voice endpoint error ({resp.status_code}): {resp.text}")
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
            elif not t_subj or not t_desc:
                st.error("Subject and description are required.")
            else:
                try:
                    r = httpx.post(
                        f"{BACKEND_URL}/tickets",
                        json={
                            "employee_id": employee_id,
                            "category": t_cat,
                            "priority": t_prio,
                            "subject": t_subj,
                            "description": t_desc,
                        },
                        timeout=20.0,
                    )
                    if r.status_code == 200:
                        tkt = r.json().get("ticket", {})
                        st.success(f"Created ticket `{tkt.get('ticket_id')}`")
                    else:
                        st.error(r.text)
                except Exception as exc:
                    st.error(f"Ticket creation failed: {exc}")

    st.divider()
    st.header("🩺 System Status")
    health = _fetch_health()
    if health:
        st.success("Backend Connected")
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
                    },
                    timeout=60.0,
                )
                if resp.status_code == 200:
                    payload = resp.json()
                    msg_obj = {
                        "role": "assistant",
                        "content": payload["answer"],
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
                    st.error(f"Backend error ({resp.status_code}): {resp.text}")
            except Exception as exc:
                st.error(f"Could not connect to backend API at {BACKEND_URL}: {exc}")
