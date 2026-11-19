import csv
import json
import os
import time
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from src.notebook.loader import load_pdfs
from evals.model_evals.evals_openrouter_slug import MODELS
from evals.model_evals.evals_evaluator import evaluate_answer

load_dotenv()

DOC_ID_TO_FILE = {
    "FIN-2026-Q1": "FIN_Q1_FY26_Financial_Report.pdf",
    "FIN-2026-Q2": "FIN_Q2_FY26_Financial_Report.pdf",
    "FIN-2026-Q3-CONF": "FIN_Q3_Budget_Forecast_Confidential.pdf",
    "HR-POL-004-V1": "HR_Leave_Remote_Policy_v1_Archived.pdf",
    "HR-POL-004-V2": "HR_Leave_Remote_Policy_v2_Approved.pdf",
    "CORP-ETH-002": "CORP_Code_of_Conduct_Ethics_v2.pdf",
    "ENG-SEC-011": "ENG_InfoSec_Access_Rules_v1.pdf",
}

SYSTEM_PROMPT = """You are FinSight AI, an Enterprise Document Intelligence Assistant.
- Answer ONLY using the facts in <context>. Never use outside knowledge or invent numbers.
- If <context> lacks the answer (e.g., only has budget targets when actuals are asked), reply "Insufficient evidence" and state what is missing.
- Prefer status="Approved" over "Archived" unless asked to compare versions.
- Cite every claim inline as (doc_id, Page X)."""


def build_context(source_doc_ids: list[str], pages: list) -> str:
    target_files = {DOC_ID_TO_FILE[d]: d for d in source_doc_ids if d in DOC_ID_TO_FILE}
    chunks = []
    for p in pages:
        fname = Path(p.metadata["source"]).name
        if fname in target_files:
            doc_id = target_files[fname]
            page_num = p.metadata.get("page", 0) + 1
            chunks.append(f"[doc_id={doc_id} | page={page_num}]\n{p.page_content}")
    return "\n\n".join(chunks)


def run_eval(smoke_test: bool = False) -> None:
    dataset = json.loads(Path("golden/model_eval_dataset.json").read_text(encoding="utf-8"))
    pages = load_pdfs()

    models_to_run = MODELS[:1] if smoke_test else MODELS
    rows_to_run = dataset[:1] if smoke_test else dataset

    results = []
    for model_name, slug in models_to_run:
        llm = ChatOpenAI(
            model=slug,
            api_key=os.getenv("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1",
            temperature=0,
            max_tokens=700,
        )
        for item in rows_to_run:
            context = build_context(item["source_doc_ids"], pages)
            user_msg = f"<context>\n{context}\n</context>\n\nQuestion: {item['question']}"

            answer = ""
            start = time.time()
            try:
                resp = llm.invoke([("system", SYSTEM_PROMPT), ("user", user_msg)])
                answer = resp.content or ""
                correct, reason = evaluate_answer(
                    answer, item["ground_truth_answer"], item["key_facts"]
                )
            except Exception as exc:
                correct, reason = False, f"error: {exc}"
            latency = round(time.time() - start, 2)

            print(f"\n{model_name} | {item['eval_id']} ({item['difficulty']}) -> {correct} | {reason} ({latency}s)")
            print(f"  Q: {item['question']}")
            print(f"  A: {answer[:250]}{'...' if len(answer) > 250 else ''}")

            results.append({
                "model": model_name,
                "id": item["eval_id"],
                "difficulty": item["difficulty"],
                "correct": str(correct).upper(),
                "reason": reason,
                "latency_s": latency,
                "question": item["question"],
                "ground_truth": item["ground_truth_answer"],
                "model_answer": answer,
            })
            time.sleep(2)

    out_path = Path("evals/results.csv")
    fieldnames = ["model", "id", "difficulty", "correct", "reason", "latency_s", "question", "ground_truth", "model_answer"]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f"\nSaved {len(results)} rows to {out_path}")

    print("\n--- Final Model Scorecard ---")
    for model_name, _ in models_to_run:
        m_rows = [r for r in results if r["model"] == model_name]
        passed = sum(1 for r in m_rows if r["correct"] == "TRUE")
        pct = round((passed / len(m_rows)) * 100, 1) if m_rows else 0.0
        avg_lat = round(sum(r["latency_s"] for r in m_rows) / len(m_rows), 2) if m_rows else 0.0
        print(f"{model_name:20s} | {passed}/{len(m_rows)} ({pct:5.1f}%) | avg {avg_lat}s")


if __name__ == "__main__":
    run_eval(smoke_test=False)
