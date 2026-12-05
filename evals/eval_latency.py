import json
import math
import time
from pathlib import Path
from groq import RateLimitError
from src.notebook.generator import generate_stream
from src.notebook.harness import load_goldens
from src.notebook.retriever import retriever

N_REPEATS = 2
SLEEP_SECONDS = 12
SLO_E2E_P95 = 3000.0
SLO_TTFT_P95 = 1200.0


def pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, math.ceil((p / 100) * len(s)) - 1)
    return s[idx]


def measure_one(query: str, user: dict) -> dict[str, float]:
    t0 = time.perf_counter()
    docs = retriever(query, user)
    retrieval = (time.perf_counter() - t0) * 1000

    ctx = [f"[doc_id={d.metadata.get('doc_id')} | page={d.metadata.get('page')}]\n{d.page_content}" for d in docs]
    t1 = time.perf_counter()
    ttft = None
    chunks = []
    for chunk in generate_stream(query, ctx):
        if ttft is None:
            ttft = (time.perf_counter() - t1) * 1000
        chunks.append(chunk)
    generation = (time.perf_counter() - t1) * 1000

    return {
        "end-to-end": retrieval + generation,
        "ttft": ttft or generation,
        "retrieval": retrieval,
        "generation": generation,
        "ans_len": len("".join(chunks)),
    }


def measure_with_retry(query: str, user: dict) -> dict[str, float]:
    while True:
        try:
            return measure_one(query, user)
        except RateLimitError:
            print("Rate limit hit — waiting 15s...")
            time.sleep(15)


def run_latency() -> dict[str, float]:
    goldens = load_goldens("golden/golden_correctness.json")

    cold_ms = round(measure_with_retry(goldens[0]["question"], goldens[0]["user"])["end-to-end"], 1)

    stages = {"end-to-end": [], "ttft": [], "retrieval": [], "generation": []}
    ans_lens, failures = [], 0
    for _ in range(N_REPEATS):
        for g in goldens:
            time.sleep(SLEEP_SECONDS)
            try:
                m = measure_with_retry(g["question"], g["user"])
                for k in stages:
                    stages[k].append(m[k])
                ans_lens.append(m["ans_len"])
            except Exception as e:
                failures += 1
                print(f"[FAIL] {g['id']}: {e}")

    print("=" * 84)
    print(f"LATENCY (milliseconds)  |  cold_start={cold_ms} ms  |  failures={failures}")
    print("=" * 84)
    print(f"{'stage':<11} | {'samples':<7} {'mean':>8} {'p50':>8} {'p95':>8} {'p99':>8} {'min':>8} {'max':>8}")
    print("-" * 84)

    summary = {"cold_start_ms": cold_ms, "failures": failures}
    for stage, vals in stages.items():
        n = len(vals)
        mean = sum(vals) / n
        p50, p95, p99 = pct(vals, 50), pct(vals, 95), pct(vals, 99)
        print(
            f"{stage:<11} | n={n:<4} "
            f"mean={mean:7.1f} p50={p50:7.1f} p95={p95:7.1f} p99={p99:7.1f} "
            f"min={min(vals):7.1f} max={max(vals):7.1f}"
        )
        summary[f"{stage}_p50"] = round(p50, 1)
        summary[f"{stage}_p95"] = round(p95, 1)

    avg_len = int(sum(ans_lens) / len(ans_lens)) if ans_lens else 0
    print("-" * 84)
    print(f"avg answer length: {avg_len} chars (latency scales with output length -- keep in mind when comparing configs)")
    print("=" * 84)

    e2e_p95 = summary["end-to-end_p95"]
    ttft_p95 = summary["ttft_p95"]
    print(f"SLO: full answer              p95 <= {int(SLO_E2E_P95)} ms  ->  p95 = {e2e_p95:6.0f} ms  [{'PASS' if e2e_p95 <= SLO_E2E_P95 else 'FAIL'}]")
    print(f"SLO: first token (perceived)  p95 <= {int(SLO_TTFT_P95)} ms  ->  p95 = {ttft_p95:6.0f} ms  [{'PASS' if ttft_p95 <= SLO_TTFT_P95 else 'FAIL'}]")

    out_dir = Path("evals/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "latency.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    run_latency()