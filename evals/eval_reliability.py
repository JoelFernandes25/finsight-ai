"""Operational Reliability Evaluation (EvalOps) for FinSight AI.

Measures:
- success rate, error rate, timeout rate (> 10,000 ms), retry rate
- Categorized failures (rate_limit, timeout, llm_api, empty_output, internal)
- Representative workload: 7 golden_correctness queries x 2 + RBAC-denied + Unknown-dept edge case (16 runs)
Saves snapshot to evals/results/reliability.json.
"""

import json
import time
from pathlib import Path
from groq import RateLimitError
from src.notebook.harness import load_goldens
from src.notebook.rag_pipeline import run_pipeline

N_REPEATS = 2
SLEEP_SECONDS = 6
MAX_RETRIES = 2
TIMEOUT_MS = 10000.0


def run_reliability() -> dict[str, float]:
    goldens = load_goldens("golden/golden_correctness.json")
    workload = goldens * N_REPEATS + [
        {
            "id": "RBAC-DENY",
            "user": {"user_id": "rohan@nexascale.in", "department": "Sales"},
            "question": "What is the Q3 Cloud & Infrastructure (AWS) spend cap?",
        },
        {
            "id": "RBAC-EMPTY",
            "user": {"user_id": "guest@nexascale.in", "department": "Unknown"},
            "question": "What was Q1 Total Revenue?",
        },
    ]

    total = len(workload)
    successful = 0
    failed = 0
    timed_out = 0
    retried = 0

    failures_by_type = {
        "rate_limit_errors": 0,
        "timeouts": 0,
        "llm_api_errors": 0,
        "empty_outputs": 0,
        "internal_exceptions": 0,
    }

    for i, item in enumerate(workload):
        if i > 0:
            time.sleep(SLEEP_SECONDS)
        used_retry = False
        try:
            t0 = time.perf_counter()
            res = None
            for attempt in range(MAX_RETRIES + 1):
                try:
                    res = run_pipeline(item["question"], item["user"])
                    break
                except RateLimitError:
                    used_retry = True
                    if attempt == MAX_RETRIES:
                        raise
                    print(f"  [429] {item['id']} retry {attempt + 1}/{MAX_RETRIES} (waiting 15s)...")
                    time.sleep(15)

            elapsed_ms = (time.perf_counter() - t0) * 1000
            if used_retry:
                retried += 1

            ans = (res.get("answer") or "").strip()
            if elapsed_ms > TIMEOUT_MS:
                timed_out += 1
                failures_by_type["timeouts"] += 1
            if not ans:
                failed += 1
                failures_by_type["empty_outputs"] += 1
            else:
                successful += 1
            print(f"  [{i + 1}/{total}] {item['id']} OK ({elapsed_ms:.0f} ms)")
        except RateLimitError as e:
            failed += 1
            retried += 1
            failures_by_type["rate_limit_errors"] += 1
            print(f"  [{i + 1}/{total}] {item['id']} FAIL (rate_limit): {e}")
        except Exception as e:
            failed += 1
            msg = str(e).lower()
            if "api" in msg or "groq" in msg or "connection" in msg:
                failures_by_type["llm_api_errors"] += 1
            else:
                failures_by_type["internal_exceptions"] += 1
            print(f"  [{i + 1}/{total}] {item['id']} FAIL: {e}")

    success_rate = round((successful / total) * 100, 2)
    error_rate = round((failed / total) * 100, 2)
    timeout_rate = round((timed_out / total) * 100, 2)
    retry_rate = round((retried / total) * 100, 2)

    print("\n" + "=" * 68)
    print("RELIABILITY")
    print("=" * 68)
    print(f"total requests : {total}")
    print(f"successful     : {successful}")
    print(f"failed         : {failed}")
    print("-" * 68)
    print(f"success rate   : {success_rate:.2f}%")
    print(f"error rate     : {error_rate:.2f}%")
    print(f"timeout rate   : {timeout_rate:.2f}%")
    print(f"retry rate     : {retry_rate:.2f}%")
    print("-" * 68)
    print(f"failure breakdown: {failures_by_type}")
    print("=" * 68)

    summary = {
        "total_requests": total,
        "successful": successful,
        "failed": failed,
        "success_rate_pct": success_rate,
        "error_rate_pct": error_rate,
        "timeout_rate_pct": timeout_rate,
        "retry_rate_pct": retry_rate,
        "failure_breakdown": failures_by_type,
    }
    out_dir = Path("evals/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "reliability.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    run_reliability()-