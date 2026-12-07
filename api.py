from fastapi import FastAPI
from src.notebook.retriever import retriever

app = FastAPI(title="FinSight AI API", version="1.0.0")

@app.get("/health")
def health():
    return {"status": "ok", "service": "finsight-ai"}
