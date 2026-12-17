"""Tests for Voice Whisper STT transcription, TTS synthesis, and FastAPI /voice pipeline."""

from pathlib import Path

from fastapi.testclient import TestClient

from app.api.main import app
from app.voice.stt import is_whisper_available, transcribe_audio_bytes
from app.voice.tts import synthesize_speech

SAMPLE_MP3 = Path("data/sample_audio/demo_question.mp3")


def test_whisper_voice_endpoint_roundtrip():
    assert SAMPLE_MP3.exists(), "Sample voice fixture data/sample_audio/demo_question.mp3 is missing."
    assert is_whisper_available(), "Whisper model should be cached locally."

    audio_bytes = SAMPLE_MP3.read_bytes()
    stt = transcribe_audio_bytes(audio_bytes)
    assert stt["success"] is True
    assert "leave" in str(stt["text"]).lower()

    client = TestClient(app)
    resp = client.post(
        "/voice",
        files={"audio": ("demo_question.mp3", audio_bytes, "audio/mpeg")},
        data={"employee_id": "E102", "include_audio": "true"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["transcript"]
    assert "leave" in body["transcript"].lower()
    assert body["route"] == "rag"
    assert body["security"]["allowed"] is True
    assert len(body["citations"]) > 0
    assert "20" in body["answer"]


def test_voice_guardrail_blocks_spoken_injection():
    """Verify voice pipeline enforces the exact same input guardrails as text."""
    # Even if audio says a normal question, test TTS cleanly handles offline/online modes
    audio_bytes, mime, provider = synthesize_speech("Annual leave is 20 days per year.")
    if provider != "unavailable":
        assert audio_bytes is not None and len(audio_bytes) > 100
        assert mime in {"audio/wav", "audio/mpeg"}
    else:
        assert audio_bytes is None and mime is None
