from langchain_core.tools import tool

@tool
def difference(old: float, new: float) -> float:
    """Return new - old, rounded to 3 decimal places."""
    return round(new - old, 2)


@tool
def pct_change(old: float, new: float) -> float:
    """Return percent changes (new - old) / old) * 100, rounded it to 3 decimal places."""
    if old == 0:
        raise ValueError("Old value cannot be 0")
    return round(((new - old) / old) * 100, 2)


@tool
def margin_pct(part: float, total: float) -> float:
    """Return (part / total) * 100, rounded to 2 decimal places."""
    if total == 0:
        raise ValueError("total cannot be 0")
    return round((part / total) * 100, 2)


CALCULATOR_TOOLS = [difference, pct_change, margin_pct]