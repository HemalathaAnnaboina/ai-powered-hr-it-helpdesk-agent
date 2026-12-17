"""Tests for RAG chunking, ChromaDB retrieval, citations, and anti-hallucination."""

from app.agent.graph import run_helpdesk_agent
from app.rag.retriever import get_policy_retriever


def test_rag_retrieves_citations_for_leave_policy():
    retriever = get_policy_retriever()
    citations = retriever.retrieve("How many days of annual paid leave and carryover are allowed?")
    assert len(citations) > 0
    top = citations[0]
    assert "Leave" in top.document or "leave" in top.document.lower()
    assert top.section
    assert top.relevance_score > 0


def test_rag_never_invents_policy_for_unanswerable_topic():
    res = run_helpdesk_agent("What is the company policy on bringing pet iguanas to the Mars office?")
    assert res.route == "no_source"
    assert res.citations == []
    assert "could not find" in res.answer.lower()
