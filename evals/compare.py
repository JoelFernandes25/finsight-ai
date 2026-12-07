"""Compare candidate.json vs baseline.json using METRIC_REGISTRY.

Exits with code 0 if no regressions, code 1 if any metric regressed.
"""

import json
import sys
from pathlib import Path
from evals.metric_registry import METRIC_REGISTRY

BASELINE_PATH = Path("evals/results/baseline.json")
CANDIDATE_PATH = Path("evals/results/candidate.json")


def compare() -> bool:
    if not BASELINE_PATH.exists() or not CANDIDATE_PATH.exists():
        print("Missing baseline.json or candidate.json in evals/results/.")
        return False

    base = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    cand = json.loads(CANDIDATE_PATH.read_text(encoding="utf-8"))
    b_metrics = base.get("metrics", base)
    c_metrics = cand.get("metrics", cand)

    print("=" * 78)
    print(f"REGRESSION COMPARE | base='{base.get('label', 'baseline')}' vs cand='{cand.get('label', 'candidate')}'")
    print("=" * 78)

    regressed = 0
    for key, spec in METRIC_REGISTRY.items():
        if key not in b_metrics or key not in c_metrics:
            continue

        b_val, c_val = b_metrics[key], c_metrics[key]
        delta = c_val - b_val
        thresh = spec["threshold"]

        if spec["direction"] == "up":
            if delta < -thresh:
                status = "REGRESSED"
                regressed += 1
            elif delta > thresh:
                status = "IMPROVED"
            else:
                status = "UNCHANGED"
        else:  # lower is better
            if delta > thresh:
                status = "REGRESSED"
                regressed += 1
            elif delta < -thresh:
                status = "IMPROVED"
            else:
                status = "UNCHANGED"

        print(f"  [{status:<9}] {key:<32} base={b_val:<8} cand={c_val:<8} delta={delta:+.4f}")

    print("=" * 78)
    print("VERDICT:", "PASS (0 regressions)" if regressed == 0 else f"FAIL ({regressed} regression(s))")
    return regressed == 0


if __name__ == "__main__":
    sys.exit(0 if compare() else 1)