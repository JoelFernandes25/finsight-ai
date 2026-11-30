from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.test_case import LLMTestCase, LLMTestCaseParams
from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric

from src.notebook.rag_pipeline import run_pipeline
from src.notebook.harness import GroqJudge, load_goldens, summarize_by_metric, print_summary

load_dotenv()

GOLDEN_PATH = "golden/golden_correctness.json"
JUDGE_MODEL = GroqJudge("openai/gpt-oss-120b")
THRESHOLD = 0.7


def run():
    goldens = load_goldens(GOLDEN_PATH)

    test_cases = []
    for g in goldens:
        result = run_pipeline(g["question"], g["user"])
        test_cases.append(
            LLMTestCase(
                input=g["question"],
                actual_output=result["answer"],
                expected_output=g["expected_answer"],
            )
        )

    correctness = GEval(
        name="Correctness",
        evaluation_steps=[
            "Compare only the factual claims and numbers in actual_output against expected_output.",
            "A claim is wrong only if it contradicts expected_output or has a wrong number (minor rounding like 14.8% vs 14.81% is fine).",
            "Do NOT deduct for brevity or omitted points—omissions are judged by Completeness.",
        ],
        rubric=[
            Rubric(score_range=(9, 10), expected_outcome="All stated facts and numbers are accurate with no contradictions."),
            Rubric(score_range=(5, 8),  expected_outcome="Mostly accurate with one minor inaccuracy."),
            Rubric(score_range=(0, 4),  expected_outcome="Contains a clear factual or numerical error."),
        ],
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
        threshold=THRESHOLD,
        model=JUDGE_MODEL,
    )

    completeness = GEval(
        name="Completeness",
        evaluation_steps=[
            "Identify all key points and figures in expected_output.",
            "Check how many of those key points are covered in actual_output.",
            "Penalize only for omitted key points, not for extra accurate context.",
        ],
        rubric=[
            Rubric(score_range=(9, 10), expected_outcome="Covers essentially all key points from expected_output."),
            Rubric(score_range=(5, 8),  expected_outcome="Covers main points but misses one or more details."),
            Rubric(score_range=(0, 4),  expected_outcome="Misses several key points."),
        ],
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
        threshold=THRESHOLD,
        model=JUDGE_MODEL,
    )

    citation_clarity = GEval(
        name="Citation & Clarity",
        evaluation_steps=[
            "Check that factual claims and numbers include inline source citations such as (FIN-2026-Q1, Page 1) or (HR-POL-004-V2, Page 1).",
            "Reward concise, well-structured enterprise formatting (short bullets or clean tables).",
            "Penalize answers that state figures without citing any document ID or page.",
        ],
        rubric=[
            Rubric(score_range=(9, 10), expected_outcome="Clear, concise enterprise formatting with inline doc_id and page citations."),
            Rubric(score_range=(5, 8),  expected_outcome="Clear answer, but missing page numbers or some inline citations."),
            Rubric(score_range=(0, 4),  expected_outcome="Uncited claims or disorganized output."),
        ],
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        threshold=THRESHOLD,
        model=JUDGE_MODEL,
    )

    result = evaluate(
        test_cases=test_cases,
        metrics=[correctness, completeness, citation_clarity],
        async_config=AsyncConfig(run_async=False),
    )
    return summarize_by_metric(result)


if __name__ == "__main__":
    print_summary("application", run())