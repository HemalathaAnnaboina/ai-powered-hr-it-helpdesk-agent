"""LLM client package integrating Google Gemini API with deterministic grounded fallback."""

from app.llm.gemini_client import HelpdeskLLM, get_llm_client

__all__ = ["HelpdeskLLM", "get_llm_client"]
