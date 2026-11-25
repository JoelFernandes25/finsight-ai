from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.test_case import LLMTestCase
from deepeval.metrics import ContextualRecallMetric, ContextualPrecisionMetric

from src.notebook.retriever import retriever
from src.notebook.harness import GroqJudge, load_goldens, summarize_by_metric, print_summary

load_dotenv()

GOLDEN_PATH = "golden/golden_retreiever.json"  
JUDGE_MODEL = GroqJudge("openai/gpt-oss-120b")
THRESHOLD = 0.7


def run(retriever_fn):
    goldens = load_goldens(GOLDEN_PATH)

    test_cases = []
    for g in goldens:
        if g.get("expected_access") != "ALLOW":
            continue

        retrieved = retriever_fn(g["question"], g["user"])
        retrieval_context = [doc.page_content for doc in retrieved]

        test_cases.append(
            LLMTestCase(
                input=g["question"],
                expected_output=g["expected_answer"],
                retrieval_context=retrieval_context,
                actual_output="(generator not evaluated in this run)",
            )
        )

    metrics = [
        ContextualRecallMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
        ContextualPrecisionMetric(threshold=THRESHOLD, model=JUDGE_MODEL, include_reason=True),
    ]

    result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(run_async=False), # this makes the eavluet run one at a tie with 3 sec gap as written in harness code
        hyperparameters={
            "retriever": "chroma_rbac",
            "embedding_model": "BAAI/bge-base-en-v1.5",
            "chunk_size": 850,
            "chunk_overlap": 150,
            "top_k": 4,
            "judge_model": "openai/gpt-oss-120b",
            "golden_set": GOLDEN_PATH,
        },
    )
    return summarize_by_metric(result)


def run_local():
    return run(retriever)


if __name__ == "__main__":
    print_summary("retriever", run_local())
