"""Text-to-Speech synthesis supporting offline pyttsx3 and online gTTS."""

from __future__ import annotations

import io
import logging
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from app.config import get_settings

logger = logging.getLogger(__name__)


def _clean_text_for_speech(text: str) -> str:
    """Strip markdown formatting so TTS reads cleanly."""
    cleaned = re.sub(r"\*{1,3}([^*]+)\*{1,3}", r"\1", text)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned[:1200]


def _synthesize_pyttsx3(text: str) -> tuple[bytes, str]:
    """Generate WAV bytes using offline pyttsx3 (Windows SAPI5 / Linux espeak)."""
    coinit_done = False
    try:
        import pythoncom  # type: ignore

        pythoncom.CoInitialize()
        coinit_done = True
    except Exception:
        pass

    tmp_path = None
    try:
        import pyttsx3

        engine = pyttsx3.init()
        engine.setProperty("rate", 175)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name

        engine.save_to_file(text, tmp_path)
        engine.runAndWait()
        engine.stop()

        data = Path(tmp_path).read_bytes()
        if len(data) <= 44:
            raise RuntimeError("pyttsx3 generated an empty WAV file.")
        return data, "audio/wav"
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        if coinit_done:
            try:
                import pythoncom  # type: ignore

                pythoncom.CoUninitialize()
            except Exception:
                pass


def _synthesize_gtts(text: str) -> tuple[bytes, str]:
    """Generate MP3 bytes using gTTS."""
    from gtts import gTTS

    buf = io.BytesIO()
    tts = gTTS(text=text, lang="en")
    tts.write_to_fp(buf)
    return buf.getvalue(), "audio/mpeg"


def _synthesize_windows_sapi(text: str) -> tuple[bytes, str]:
    """Generate WAV bytes using Windows .NET System.Speech.Synthesis as a SAPI fallback."""
    if sys.platform != "win32":
        raise RuntimeError("Windows System.Speech is only available on Windows.")

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name

        escaped_text = text.replace("'", "''")
        escaped_path = tmp_path.replace("'", "''")
        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$synth.SetOutputToWaveFile('{escaped_path}'); "
            f"$synth.Speak('{escaped_text}'); "
            "$synth.Dispose()"
        )
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.strip() or f"PowerShell exited {proc.returncode}")

        data = Path(tmp_path).read_bytes()
        if len(data) <= 44:
            raise RuntimeError("System.Speech produced an empty WAV file.")
        return data, "audio/wav"
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def synthesize_speech(text: str, provider_override: str | None = None) -> tuple[bytes | None, str | None, str]:
    """Synthesize speech audio bytes for `text`.

    Returns (audio_bytes, mime_type, provider_used).
    """
    speech_text = _clean_text_for_speech(text)
    if not speech_text:
        return None, None, "none"

    settings = get_settings()
    preferred = (provider_override or settings.tts_provider or "pyttsx3").lower()

    if preferred in {"pyttsx3", "auto"}:
        providers = ["pyttsx3", "windows_sapi", "gtts"]
    elif preferred == "windows_sapi":
        providers = ["windows_sapi", "pyttsx3", "gtts"]
    else:
        providers = ["gtts", "pyttsx3", "windows_sapi"]

    for provider in providers:
        try:
            if provider == "pyttsx3":
                audio_bytes, mime = _synthesize_pyttsx3(speech_text)
                return audio_bytes, mime, "pyttsx3"
            if provider == "windows_sapi":
                audio_bytes, mime = _synthesize_windows_sapi(speech_text)
                return audio_bytes, mime, "windows_sapi"
            if provider == "gtts":
                audio_bytes, mime = _synthesize_gtts(speech_text)
                return audio_bytes, mime, "gtts"
        except Exception as exc:
            logger.warning("TTS provider '%s' failed: %s", provider, exc)

    return None, None, "unavailable"
