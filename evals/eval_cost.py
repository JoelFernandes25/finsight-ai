"""Operational Cost & Token Evaluation (EvalOps) for FinSight AI.

Measures exact input/output tokens per query across golden_correctness.json,
breaks down easy_lookup vs hard_tool_call segments, and projects monthly INR spend
at 1,000 queries/day against the ₹15,000/month budget of the company
""" 

import json
import time
from pathlib import Path
from groq import RateLimitError
from src.notebook.generator import llm, prompt, tools_by_name
from src.notebook.harness import load_goldens
from src.notebook.retriever import retriever

# Groq openai/gpt-oss-120b pricing (Dec 2026) & FX rate
INPUT_USD_PER_1M = 0.33
OUTPUT_USD_PER_1M = 0.71
USD_TO_INR = 94.1
QUERIES_PER_DAY = 1000
MONTHLY_BUDGET_INR = 15000.0
SLEEP_SECONDS = 12
TOOL_IDS = {"COR-04", "COR-07"}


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


def _cost_inr(in_tok: float, out_tok: float) -> float:
    usd = (in_tok / 1_000_000) * INPUT_USD_PER_1M + (out_tok / 1_000_000) * OUTPUT_USD_PER_1M
    return usd * USD_TO_INR


def run_cost() -> dict[str, float]:
    goldens = load_goldens("golden/golden_correctness.json")
    rows = []

    for i, g in enumerate(goldens):
        if i > 0:
            time.sleep(SLEEP_SECONDS)
        seg = "hard_tool_call" if g["id"] in TOOL_IDS else "easy_lookup"
        while True:
            try:
                inp, out = measure_tokens(g["question"], g["user"])
                rows.append({"id": g["id"], "seg": seg, "in": inp, "out": out})
                print(f"  {g['id']} [{seg:<14}]: in={inp:4d} | out={out:3d} | ₹{_cost_inr(inp, out):.4f}")
                break
            except RateLimitError:
                print("Rate limit hit — waiting 15s...")
                time.sleep(15)

    avg_in = sum(r["in"] for r in rows) / len(rows)
    avg_out = sum(r["out"] for r in rows) / len(rows)
    cost_per_req_inr = _cost_inr(avg_in, avg_out)
    monthly_inr = cost_per_req_inr * QUERIES_PER_DAY * 30

    print("\n" + "=" * 68)
    print("COST & TOKEN PROJECTION (1,000 queries/day, 30 days)")
    print("=" * 68)
    for label, sub in [
        ("OVERALL", rows),
        ("easy_lookup", [r for r in rows if r["seg"] == "easy_lookup"]),
        ("hard_tool_call", [r for r in rows if r["seg"] == "hard_tool_call"]),
    ]:
        si = sum(r["in"] for r in sub) / len(sub)
        so = sum(r["out"] for r in sub) / len(sub)
        print(f"  {label:<15} (n={len(sub)}) | avg_in={si:6.1f} | avg_out={so:5.1f} | ₹{_cost_inr(si, so):.4f}/req")

    print("-" * 68)
    print(f"  Projected Monthly Cost   : ₹{monthly_inr:,.2f} (${monthly_inr / USD_TO_INR:.2f})")
    print(f"  Monthly Budget           : ₹{MONTHLY_BUDGET_INR:,.2f} -> [{'PASS' if monthly_inr <= MONTHLY_BUDGET_INR else 'FAIL'}]")

    summary = {
        "avg_input_tokens": round(avg_in, 1),
        "avg_output_tokens": round(avg_out, 1),
        "cost_per_request_inr": round(cost_per_req_inr, 4),
        "projected_monthly_inr": round(monthly_inr, 2),
        "budget_inr": MONTHLY_BUDGET_INR,
        "within_budget": monthly_inr <= MONTHLY_BUDGET_INR,
    }
    out_dir = Path("evals/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "cost.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    run_cost()