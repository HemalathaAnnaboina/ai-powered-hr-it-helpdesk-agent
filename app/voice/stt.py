"""Whisper Speech-to-Text service using faster-whisper with zero external ffmpeg dependency."""

from __future__ import annotations

import io
import logging
from functools import lru_cache

import numpy as np
import soundfile as sf

from app.config import get_settings

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _load_whisper_model():
    """Load and cache the faster-whisper model."""
    from faster_whisper import WhisperModel

    settings = get_settings()
    try:
        model = WhisperModel(
            settings.whisper_model_size,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
            local_files_only=True,
        )
    except Exception:
        model = WhisperModel(
            settings.whisper_model_size,
            device=settings.whisper_device,
            compute_type=settings.whisper_compute_type,
        )
    logger.info(
        "Loaded faster-whisper model '%s' (%s/%s).",
        settings.whisper_model_size,
        settings.whisper_device,
        settings.whisper_compute_type,
    )
    return model


def is_whisper_available() -> bool:
    """Return True if faster-whisper library and model can be loaded."""
    try:
        _load_whisper_model()
        return True
    except Exception as exc:
        logger.warning("Whisper model unavailable: %s", exc)
        return False


def _decode_audio_to_16k_mono(audio_bytes: bytes) -> np.ndarray:
    """Decode WAV/FLAC/OGG/WebM bytes into a 16kHz mono float32 numpy array."""
    # First try soundfile (fast, handles WAV/FLAC/OGG without ffmpeg)
    try:
        data, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
    except Exception:
        # Fallback to PyAV (bundled with faster-whisper) for WebM/MP3/M4A browser recordings
        import av

        with av.open(io.BytesIO(audio_bytes)) as container:
            audio_stream = next((s for s in container.streams if s.type == "audio"), None)
            if audio_stream is None:
                raise ValueError("No audio stream found in uploaded file.")
            resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=16000)
            frames: list[np.ndarray] = []
            for frame in container.decode(audio_stream):
                resampled = resampler.resample(frame)
                for r_frame in resampled:
                    arr = r_frame.to_ndarray().reshape(-1).astype(np.float32)
                    frames.append(arr)
            if not frames:
                raise ValueError("Decoded audio stream contained zero frames.")
            return np.concatenate(frames)

    if sample_rate != 16000:
        # Linear resampling to 16kHz expected by Whisper
        duration = len(mono) / float(sample_rate)
        target_len = max(1, int(round(duration * 16000)))
        old_idx = np.linspace(0.0, len(mono) - 1, num=len(mono))
        new_idx = np.linspace(0.0, len(mono) - 1, num=target_len)
        mono = np.interp(new_idx, old_idx, mono).astype(np.float32)

    return mono.astype(np.float32)


def transcribe_audio_bytes(audio_bytes: bytes) -> dict[str, str | float | bool]:
    """Transcribe audio bytes to text using Whisper.

    Returns dict with keys: success, text, language, error.
    """
    if not audio_bytes:
        return {"success": False, "text": "", "language": "", "error": "Empty audio payload."}

    try:
        audio_array = _decode_audio_to_16k_mono(audio_bytes)
    except Exception as exc:
        return {"success": False, "text": "", "language": "", "error": f"Audio decode error: {exc}"}

    try:
        model = _load_whisper_model()
        segments, info = model.transcribe(audio_array, beam_size=5, vad_filter=False)
        transcript = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        return {
            "success": True,
            "text": transcript,
            "language": getattr(info, "language", "en"),
            "error": "",
        }
    except Exception as exc:
        logger.warning("Whisper transcription failed: %s", exc)
        return {"success": False, "text": "", "language": "", "error": str(exc)}
