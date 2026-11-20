from src.notebook.calculator import difference, margin_pct, pct_change


def test_difference():
    assert difference.invoke({"old": 3, "new": 4}) == 1


def test_pct_change():
    assert pct_change.invoke({"old": 31.20, "new": 38.40}) == 23.08


def test_margin_pct():
    assert margin_pct.invoke({"part": 14.40, "total": 51.00}) == 28.24
