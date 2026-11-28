from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    AnswerRelevancyMetric,
)

from src.notebook.rag_pipeline import run_pipeline
from src.notebook.harness import GroqJudge, load_goldens, summarize_by_metric, print_summary
from dotenv import load_dotenv

load_dotenv()

GOLDEN_PATH = "golden/golden_retreiever.json"
JUDGE_MODEL = GroqJudge("openai/gpt-oss-120b")
THRESHOLD = 0.7

def run():
    goldens = load_goldens(GOLDEN_PATH)

    test_cases = []
    for g in goldens:
        if g["expected_access"] != "ALLOW":
            continue

        result = run_pipeline(g["question"], g["user"])
        test_cases.append(
            LLMTestCase(
                input=g["question"],
                actual_output=result["answer"],
                retrieval_context=result["context"],
            )
        )
        
    metrics = [
            ContextualRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
            FaithfulnessMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
            AnswerRelevancyMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
        ]
    
    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(run_async=False),
    )
    return summarize_by_metric(result)

if __name__ == "__main__":
    print_summary("rag_pipeline", run())