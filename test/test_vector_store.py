from pathlib import Path
from src.notebook.vector_store import build_vectorstore
from src.notebook.retriever import retriever

if not Path("chroma_db").exists():
    build_vectorstore()


def test_charlie_blocked_from_q1_q2_finance():
    charlie = {"user_id": "charlie@nexascale.in", "department": "Engineering"}
    docs = retriever("What was Q2 net profit?", charlie)
    doc_ids = [d.metadata["doc_id"] for d in docs]

    assert "FIN-2026-Q1" not in doc_ids
    assert "FIN-2026-Q2" not in doc_ids


def test_charlie_allowed_explicit_grant():
    charlie = {"user_id": "charlie@nexascale.in", "department": "Engineering"}
    docs = retriever("What is the Q3 AWS spend cap?", charlie)
    doc_ids = [d.metadata["doc_id"] for d in docs]

    assert "FIN-2026-Q3-CONF" in doc_ids
