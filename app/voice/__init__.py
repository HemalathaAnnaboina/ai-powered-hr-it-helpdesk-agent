"""Voice input/output package: Whisper STT and TTS synthesis."""

from app.voice.stt import is_whisper_available, transcribe_audio_bytes
from app.voice.tts import synthesize_speech

__all__ = ["is_whisper_available", "synthesize_speech", "transcribe_audio_bytes"]
