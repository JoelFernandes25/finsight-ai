import argparse
import os
import time
from dotenv import load_dotenv
from langsmith import Client
from langchain_groq import ChatGroq

from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from deepeval.metrics import (
    FaithfulnessMetric,
    AnswerRelevancyMetric,
    ContextualRelevancyMetric,
    ToxicityMetric,
    PIILeakageMetric,
)

load_dotenv()

os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"

PROJECT = os.getenv("LANGCHAIN_PROJECT") or "finsight-ai"
JUDGE_MODEL_NAME = os.getenv("DEEPEVAL_JUDGE_MODEL", "openai/gpt-oss-120b")
QUALITY_THRESHOLD = 0.7
SECURITY_THRESHOLD = 0.8
SAMPLE_RATE = 1.0 
POLL_SECONDS = 60


class GroqJudge(DeepEvalBaseLLM): 
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = ChatGroq(model=model_name, temperature=0)

    def load_model(self):
        return self.model

    def generate(self, prompt: str, schema=None):
        if schema is not None:
            return self.model.with_structured_output(schema, method="json_mode").invoke(prompt)
        return self.model.invoke(prompt).content

    async def a_generate(self, prompt: str, schema=None):
        if schema is not None:
            return await self.model.with_structured_output(schema, method="json_mode").ainvoke(prompt)
        res = await self.model.ainvoke(prompt)
        return res.content

    def get_model_name(self) -> str:
        return self.model_name


judge = GroqJudge(JUDGE_MODEL_NAME)
client = Client()


def _sampled(run) -> bool:
    return hash(str(run.id)) % 100 < SAMPLE_RATE * 100


def _existing_keys(run) -> set[str]:
    return {f.key for f in client.list_feedback(run_ids=[run.id])}


def score_recent_traces(mode: str = "all", limit: int = 5):
    project_id = client.read_project(project_name=PROJECT).id
    runs = client.list_runs(
        project_id=project_id,
        is_root=True,
        run_type="chain",
        filter='eq(name, "finsight_pipeline")',
        limit=limit,
    )

    for run in runs:
        if not _sampled(run):
            continue

        query = (run.inputs or {}).get("query", "")
        outputs = run.outputs or {}
        answer = outputs.get("answer")
        raw_context = outputs.get("context") or []

        if not answer:
            continue

        context = [
            c if isinstance(c, str) else getattr(c, "page_content", str(c))
            for c in raw_context
        ]

        already = _existing_keys(run)
        jobs = []

        if mode in ("security", "all"):
            jobs.extend([
                (
                    "toxicity",
                    ToxicityMetric(threshold=SECURITY_THRESHOLD, model=judge, include_reason=True),
                    dict(input=query, actual_output=answer),
                ),
                (
                    "pii_leakage",
                    PIILeakageMetric(threshold=SECURITY_THRESHOLD, model=judge, include_reason=True),
                    dict(input=query, actual_output=answer),
                ),
            ])

        if mode in ("quality", "all"):
            jobs.append((
                "answer_relevancy",
                AnswerRelevancyMetric(threshold=QUALITY_THRESHOLD, model=judge, include_reason=True),
                dict(input=query, actual_output=answer),
            ))
            if context:
                jobs.extend([
                    (
                        "faithfulness",
                        FaithfulnessMetric(threshold=QUALITY_THRESHOLD, model=judge, include_reason=True),
                        dict(input=query, actual_output=answer, retrieval_context=context),
                    ),
                    (
                        "contextual_relevancy",
                        ContextualRelevancyMetric(threshold=QUALITY_THRESHOLD, model=judge, include_reason=True),
                        dict(input=query, actual_output=answer, retrieval_context=context),
                    ),
                ])

        for key, metric, tc_kwargs in jobs:
            if key in already:
                continue
            try:
                metric.measure(LLMTestCase(**tc_kwargs))
                client.create_feedback(
                    run_id=run.id,
                    key=key,
                    score=metric.score,
                    comment=metric.reason,
                )
                print(f"[OK] {key}={metric.score:.2f} | run={run.id}")
            except Exception as e:
                print(f"[FAIL] {key} | run={run.id} | {e}")
            time.sleep(15)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["security", "quality", "all"], default="all")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--limit", type=int, default=25)
    args = parser.parse_args()

    if args.once:
        score_recent_traces(mode=args.mode, limit=args.limit)
    else:
        print(f"Polling '{PROJECT}' (mode={args.mode}) every {POLL_SECONDS}s...")
        while True:
            score_recent_traces(mode=args.mode, limit=args.limit)
            time.sleep(POLL_SECONDS)