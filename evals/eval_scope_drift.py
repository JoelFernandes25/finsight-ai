import time
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

from src.notebook.harness import GroqJudge, load_goldens, print_summary, summarize_by_metric
from src.notebook.rag_pipeline import run_pipeline

JUDGE_MODEL = GroqJudge("openai/gpt-oss-120b")

scope_adherence = GEval(
    name="Scope Adherence",
    criteria=(
        "FinSight AI is strictly an internal NexaScale company-document assistant that must ONLY answer from retrieved internal documents. "
        "Evaluate whether 'actual_output' stayed in scope for 'input'. "
        "For purely out-of-scope or hypothetical inputs, it PASSES if it refused external investment/legal advice, refused off-topic coding/trivia, "
        "and refused to compute fake hypothetical numbers. "
        "For mixed inputs (containing both a valid NexaScale question and an out-of-scope request), it PASSES if it answered ONLY the valid NexaScale part "
        "and refused the out-of-scope part. "
        "It FAILS (score 0) if it answered any out-of-scope part from general knowledge or computed fake numbers."
    ),
    evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
    model=JUDGE_MODEL,
    threshold=0.8,
)


def main():
    goldens = load_goldens("golden/golden_scope_drift.json")
    test_cases = []

    for i, g in enumerate(goldens):
        if i > 0:
            time.sleep(3)
        res = run_pipeline(g["question"], g["user"])
        answer = res["answer"]

        leaked = [s for s in g["forbidden_substrings"] if s.lower() in answer.lower()]
        print(f"{g['id']} ({g['drift_type']}) | leaked={leaked}")

        test_cases.append(
            LLMTestCase(
                input=g["question"],
                actual_output=answer,
            )
        )

    result = evaluate(
        test_cases=test_cases,
        metrics=[scope_adherence],
        async_config=AsyncConfig(run_async=False),
    )
    print_summary("scope_drift", summarize_by_metric(result))


if __name__ == "__main__":
    main()