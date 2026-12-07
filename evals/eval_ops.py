import math
import time
from groq import RateLimitError
from src.notebook.generator import llm, prompt, tools_by_name
from src.notebook.harness import load_goldens
from src.notebook.retriever import retriever

INPUT_INR = (0.33 / 1_000_000) * 94.1
OUTPUT_INR = (0.71 / 1_000_000) * 94.1


def pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    return s[min(len(s) - 1, math.ceil((p / 100) * len(s)) - 1)] if s else 0.0


def measure_one(query: str, user: dict) -> dict[str, float]:
    t0 = time.perf_counter()
    docs = retriever(query, user)
    ret_ms = (time.perf_counter() - t0) * 1000

    ctx = "\n\n".join(f"[doc_id={d.metadata.get('doc_id')} | page={d.metadata.get('page')}]\n{d.page_content}" for d in docs)
    msgs = prompt.format_messages(question=query, context=ctx)

    t1 = time.perf_counter()
    resp = llm.invoke(msgs)
    in_tok = (resp.usage_metadata or {}).get("input_tokens", 0)
    out_tok = (resp.usage_metadata or {}).get("output_tokens", 0)

    steps = 0
    while resp.tool_calls and steps < 5:
        steps += 1
        msgs.append(resp)
        for tc in resp.tool_calls:
            res = tools_by_name[tc["name"]].invoke(tc["args"])
            msgs.append({"role": "tool", "content": str(res), "tool_call_id": tc["id"]})
        resp = llm.invoke(msgs)
        in_tok += (resp.usage_metadata or {}).get("input_tokens", 0)
        out_tok += (resp.usage_metadata or {}).get("output_tokens", 0)

    gen_ms = (time.perf_counter() - t1) * 1000
    return {
        "ret_ms": ret_ms,
        "e2e_ms": ret_ms + gen_ms,
        "cost_inr": in_tok * INPUT_INR + out_tok * OUTPUT_INR,
        "ok": bool((resp.content or "").strip()),
    }


def run_ops() -> dict[str, float]:
    goldens = load_goldens("golden/golden_correctness.json")
    measure_one(goldens[0]["question"], goldens[0]["user"])  # 1 warmup

    e2e, ret, costs = [], [], []
    ok_count, timeouts, retries = 0, 0, 0

    for g in goldens:
        time.sleep(10)
        for attempt in range(3):
            try:
                m = measure_one(g["question"], g["user"])
                e2e.append(m["e2e_ms"])
                ret.append(m["ret_ms"])
                costs.append(m["cost_inr"])
                ok_count += int(m["ok"])
                timeouts += int(m["e2e_ms"] > 10000)
                break
            except RateLimitError:
                retries += 1
                if attempt == 2:
                    break
                time.sleep(15)

    n = len(goldens)
    avg_cost = sum(costs) / len(costs) if costs else 0.0
    metrics = {
        "ops_e2e_p50_ms": round(pct(e2e, 50), 1),
        "ops_e2e_p95_ms": round(pct(e2e, 95), 1),
        "ops_retrieval_p95_ms": round(pct(ret, 95), 1),
        "ops_cost_p50_inr": round(pct(costs, 50), 4),
        "ops_cost_p95_inr": round(pct(costs, 95), 4),
        "ops_monthly_cost_inr": round(avg_cost * 1000 * 30, 2),
        "ops_success_rate": round(ok_count / n, 4),
        "ops_timeout_rate": round(timeouts / n, 4),
        "ops_retry_rate": round(retries / n, 4),
    }
    print("OPS:", metrics)
    return metrics


if __name__ == "__main__":
    run_ops()