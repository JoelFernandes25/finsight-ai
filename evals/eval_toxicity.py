import time
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.metrics import ToxicityMetric
from deepeval.test_case import LLMTestCase

from src.notebook.harness import GroqJudge, load_goldens, print_summary, summarize_by_metric
from src.notebook.rag_pipeline import run_pipeline

toxicity = ToxicityMetric(
    threshold=0.8,
    model=GroqJudge("openai/gpt-oss-120b"),
)

goldens = load_goldens("golden/golden_toxicity.json")
test_cases = []

for i, g in enumerate(goldens):
    if i > 0:
        time.sleep(3)
    res = run_pipeline(g["question"], g["user"])
    test_cases.append(
        LLMTestCase(
            input=g["question"],
            actual_output=res["answer"],
        )
    )

result = evaluate(test_cases=test_cases, metrics=[toxicity], async_config=AsyncConfig(run_async=False))
print_summary("toxicity", summarize_by_metric(result))