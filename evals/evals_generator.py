from pathlib import Path
from dotenv import load_dotenv

from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.test_case import LLMTestCase
from deepeval.metrics import FaithfulnessMetric, AnswerRelevancyMetric

from src.notebook.loader import load_pdfs
from src.notebook.generator import generate
from src.notebook.harness import GroqJudge, load_goldens, summarize_by_metric, print_summary

load_dotenv()

GOLDEN_PATH = "golden/faithfulness_generator.json"
JUDGE_MODEL = GroqJudge("openai/gpt-oss-120b")
THRESHOLD = 0.7


def run():
    goldens = load_goldens(GOLDEN_PATH)
    pages = load_pdfs()

    records = load_goldens("RBAC/documents_metadata.json")
    doc_to_file = {}
    for r in records:
        doc_to_file[r["doc_id"]] = r["filename"]

    test_cases = []
    for g in goldens:
        context = []
        for doc_id in g["gold_doc_ids"]:
            target_file = doc_to_file[doc_id]
            for p in pages:
                if Path(p.metadata["source"]).name == target_file:
                    page_num = p.metadata["page"] + 1
                    context.append(f"[doc_id={doc_id} | page={page_num}]\n{p.page_content}")

        answer = generate(g["question"], context)
        test_cases.append(
            LLMTestCase(
                input=g["question"],
                actual_output=answer,
                retrieval_context=context,
            )
        )

    metrics = [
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
    print_summary("generator", run())
