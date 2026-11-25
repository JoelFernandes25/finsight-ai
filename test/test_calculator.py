from src.notebook.calculator import difference, margin_pct, pct_change, sum_values, create_chart


def test_difference():
    assert difference.invoke({"old": 3, "new": 4}) == 1


def test_pct_change():
    assert pct_change.invoke({"old": 31.20, "new": 38.40}) == 23.08


def test_margin_pct():
    assert margin_pct.invoke({"part": 14.40, "total": 51.00}) == 28.24

def test_sum_values():
    assert sum_values.invoke({"values": [16.80, 8.10, 8.60, 4.90]}) == 38.40


def test_create_chart():
    chart = create_chart.invoke({
        "title": "Tesst Chart",
        "labels": ["Q1", "Q2"],
        "values": [31.20, 38.40],
    })
    assert chart["chart_type"] == "bar"
    assert chart["values"] == [31.20, 38.40]

