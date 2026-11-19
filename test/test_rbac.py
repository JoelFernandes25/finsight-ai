from src.notebook.rbac import get_allowed_docs

def test_charlie_engineering():
    charlie = {"user_id": "charlie@nexascale.in", "department": "Engineering"}
    allowed = get_allowed_docs(charlie)

    assert "FIN-2026-Q1" not in allowed
    assert "FIN-2026-Q2" not in allowed
    assert "FIN-2026-Q3-CONF" in allowed
    assert "ENG-SEC-011" in allowed
    
def test_alice_finance():
    alice = {"user_id": "alice@nexascale.in", "department": "Finance"}
    allowed = get_allowed_docs(alice)

    assert "FIN-2026-Q1" in allowed
    assert "FIN-2026-Q2" in allowed
    assert "ENG-SEC-011" not in allowed
    