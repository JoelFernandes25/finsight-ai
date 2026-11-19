import csv
import json
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from src.notebook.loader import load_pdfs
from src.notebook.chunker import chunk_documents
from evals.embedding_model_evals.embed_hf_slug import EMBEDDING_MODELS
from evals.embedding_model_evals.retriever_evaluator import evaluate_retrieval

dataset = json.loads(Path("golden/model_eval_dataset.json").read_text(encoding="utf-8"))
records = json.loads(Path("RBAC/documents_metadata.json").read_text(encoding="utf-8"))
file_to_doc_id = {doc["filename"]: doc["doc_id"] for doc in records}

chunks = chunk_documents(load_pdfs())
for chunk in chunks:
    chunk.metadata["doc_id"] = file_to_doc_id[Path(chunk.metadata["source"]).name]

rows = [["model", "id", "difficulty", "correct", "reason"]]

for model_name, slug in EMBEDDING_MODELS:
    emb = HuggingFaceEmbeddings(model_name=slug)
    vs = FAISS.from_documents(chunks, emb)

    passed = 0
    for item in dataset:
        retrieved = vs.similarity_search(item["question"], k=4)
        correct, reason = evaluate_retrieval(retrieved, item["source_doc_ids"])
        if correct:
            passed += 1
        rows.append([model_name, item["eval_id"], item["difficulty"], correct, reason])
        print(f"{model_name:10s} | {item['eval_id']} | {correct} | {reason}")

    pct = round((passed / len(dataset)) * 100, 1)
    print(f"---> {model_name}: {passed}/{len(dataset)} ({pct}%)\n")

with open("evals/retriever_evals/results_retriever.csv", "w", newline="", encoding="utf-8") as f:
    csv.writer(f).writerows(rows)