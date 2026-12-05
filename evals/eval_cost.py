"""Operational Cost & Token Evaluation (EvalOps) for FinSight AI.

considerations:
1. Cost per query 
2. Input vs. output token & rupee breakdown
3. Cost distribution (P50, P95, P99)
4. Segmented cost (easy_lookup vs. hard_tool_call)
5. Monthly budget check (₹15,000/month at 1,000 queries/day)
"""

import json
import math
import time
from pathlib import Path
from groq import RateLimitError
from src.notebook.generator import llm, prompt, tools_by_name
from src.notebook.harness import load_goldens
from src.notebook.retriever import retriever

INPUT_USD_PER_1M = 0.33
OUTPUT_USD_PER_1M = 0.71
USD_TO_INR = 94.1
QUERIES_PER_DAY = 1000
MONTHLY_BUDGET_INR = 15000.0
SLEEP_SECONDS = 12
TOOL_IDS = {"COR-04", "COR-07"}


def pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, math.ceil((p / 100) * len(s)) - 1)
    return s[idx]


def measure_tokens(query: str, user: dict) -> tuple[int, int]:
    docs = retriever(query, user)
    ctx = "\n\n".join(
        f"[doc_id={d.metadata.get('doc_id')} | page={d.metadata.get('page')}]\n{d.page_content}"
        for d in docs
    )
    messages = prompt.format_messages(question=query, context=ctx)

    in_tok, out_tok = 0, 0
    resp = llm.invoke(messages)
    usage = resp.usage_metadata or {}
    in_tok += usage.get("input_tokens", 0)
    out_tok += usage.get("output_tokens", 0)

    steps = 0
    while resp.tool_calls and steps < 5:
        steps += 1
        messages.append(resp)
        for tc in resp.tool_calls:
            result = tools_by_name[tc["name"]].invoke(tc["args"])
            messages.append({"role": "tool", "content": str(result), "tool_call_id": tc["id"]})
        resp = llm.invoke(messages)
        usage = resp.usage_metadata or {}
        in_tok += usage.get("input_tokens", 0)
        out_tok += usage.get("output_tokens", 0)

    return in_tok, out_tok


def _in_inr(in_tok: float) -> float:
    return (in_tok / 1_000_000) * INPUT_USD_PER_1M * USD_TO_INR


def _out_inr(out_tok: float) -> float:
    return (out_tok / 1_000_000) * OUTPUT_USD_PER_1M * USD_TO_INR


def run_cost() -> dict:
    goldens = load_goldens("golden/golden_correctness.json")
    rows = []

    for i, g in enumerate(goldens):
        if i > 0:
            time.sleep(SLEEP_SECONDS)
        seg = "hard_tool_call" if g["id"] in TOOL_IDS else "easy_lookup"
        while True:
            try:
                inp, out = measure_tokens(g["question"], g["user"])
                in_rs, out_rs = _in_inr(inp), _out_inr(out)
                rows.append({"id": g["id"], "seg": seg, "in": inp, "out": out, "in_rs": in_rs, "out_rs": out_rs, "total_rs": in_rs + out_rs})
                print(f"  {g['id']} [{seg:<14}]: in={inp:4d} (₹{in_rs:.4f}) | out={out:3d} (₹{out_rs:.4f}) | total=₹{in_rs + out_rs:.4f}")
                break
            except RateLimitError:
                print("Rate limit hit — waiting 15s...")
                time.sleep(15)

    costs = [r["total_rs"] for r in rows]
    avg_in = sum(r["in"] for r in rows) / len(rows)
    avg_out = sum(r["out"] for r in rows) / len(rows)
    avg_in_rs = _in_inr(avg_in)
    avg_out_rs = _out_inr(avg_out)
    avg_total_rs = avg_in_rs + avg_out_rs
    monthly_inr = avg_total_rs * QUERIES_PER_DAY * 30

    easy = [r["total_rs"] for r in rows if r["seg"] == "easy_lookup"]
    hard = [r["total_rs"] for r in rows if r["seg"] == "hard_tool_call"]

    summary = {
        "avg_input_tokens": round(avg_in, 1),
        "avg_output_tokens": round(avg_out, 1),
        "avg_input_cost_inr": round(avg_in_rs, 4),
        "avg_output_cost_inr": round(avg_out_rs, 4),
        "cost_p50_inr": round(pct(costs, 50), 4),
        "cost_p95_inr": round(pct(costs, 95), 4),
        "cost_p99_inr": round(pct(costs, 99), 4),
        "easy_lookup_avg_inr": round(sum(easy) / len(easy), 4),
        "hard_tool_call_avg_inr": round(sum(hard) / len(hard), 4),
        "projected_monthly_inr": round(monthly_inr, 2),
        "budget_inr": MONTHLY_BUDGET_INR,
        "within_budget": monthly_inr <= MONTHLY_BUDGET_INR,
    }

    print("\n" + "=" * 68)
    print("COST DISTRIBUTION & PROJECTION (1,000 queries/day, 30 days)")
    print("=" * 68)
    print(f"  Input vs Output Avg : ₹{summary['avg_input_cost_inr']:.4f} in + ₹{summary['avg_output_cost_inr']:.4f} out")
    print(f"  Cost / Query (Dist) : P50=₹{summary['cost_p50_inr']:.4f} | P95=₹{summary['cost_p95_inr']:.4f} | P99=₹{summary['cost_p99_inr']:.4f}")
    print(f"  Segments            : easy=₹{summary['easy_lookup_avg_inr']:.4f} | hard_tool=₹{summary['hard_tool_call_avg_inr']:.4f}")
    print(f"  Projected Monthly   : ₹{summary['projected_monthly_inr']:,.2f} / ₹{MONTHLY_BUDGET_INR:,.2f} -> [{'PASS' if summary['within_budget'] else 'FAIL'}]")

    out_dir = Path("evals/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "cost.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    run_cost()