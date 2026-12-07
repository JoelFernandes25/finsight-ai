import argparse
import hashlib
import importlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from evals.eval_ops import run_ops
from evals.eval_safety import run_safety
from src.notebook.generator import prompt

RESULTS_DIR = Path("evals/results")
BASELINE_PATH = RESULTS_DIR / "baseline.json"
CANDIDATE_PATH = RESULTS_DIR / "candidate.json"

QUALITY_MODULES = [
    ("evals.evals_retriever", "retriever"),
    ("evals.evals_generator", "generator"),
    ("evals.eval_rag_pipeline", "pipeline"),
    ("evals.eval_application", "app"),
]


def _flatten(prefix: str, summary: dict) -> dict[str, float]:
    out = {}
    for metric_name, stats in summary.items():
        slug = metric_name.lower().replace(" [geval]", "").replace(" ", "_").replace("&", "").replace("__", "_")
        out[f"{prefix}_{slug}"] = round(stats["avg"], 4)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", action="store_true", help="Save as baseline.json")
    parser.add_argument("--label", default="", help="Experiment description")
    parser.add_argument("--ops-only", action="store_true", help="Run only Ops evals")
    args = parser.parse_args()

    t0 = time.perf_counter()
    metrics = {}

    if not args.ops_only:
        for mod_name, prefix in QUALITY_MODULES:
            try:
                mod = importlib.import_module(mod_name)
                fn = getattr(mod, f"run_{prefix}", None) or getattr(mod, "run", None) or getattr(mod, "main", None)
                if callable(fn):
                    res = fn()
                    if isinstance(res, dict):
                        metrics.update(_flatten(prefix, res))
            except Exception as e:
                print(f"[SKIP] {mod_name}: {e}")

        print("\nRunning Safety...")
        metrics.update(run_safety())

    print("\nRunning Ops...")
    metrics.update(run_ops())

    snapshot = {
        "label": args.label,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prompt_hash": hashlib.sha256(str(prompt).encode()).hexdigest()[:12],
        "suite_seconds": round(time.perf_counter() - t0, 1),
        "metrics": metrics,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = BASELINE_PATH if (args.baseline or not BASELINE_PATH.exists()) else CANDIDATE_PATH
    out_path.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    print(f"\nSaved {len(metrics)} metrics -> {out_path} (label='{args.label}')")


if __name__ == "__main__":
    main()