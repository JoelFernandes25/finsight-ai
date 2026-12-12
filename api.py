import json, os
from fastapi import Depends, FastAPI, HTTPException
from fastapi.security import OAuth2PasswordRequestForm
from src.api.auth import create_token, get_current_user, verify_user
from src.api.schemas import AskRequest, FeedbackRequest
from src.notebook.rag_pipeline import run_pipeline

app = FastAPI(title="FinSight AI")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/login")
def login(form: OAuth2PasswordRequestForm = Depends()):
    dept = verify_user(form.username, form.password)
    if not dept:
        raise HTTPException(status_code=401, detail="Invalid email or password")
    token = create_token(form.username, dept)
    return {"access_token": token, "token_type": "bearer", "department": dept}

@app.post("/ask")
def ask(body: AskRequest, user=Depends(get_current_user)):
    q = body.query.strip()
    if not q or len(q) > 2000:
        raise HTTPException(status_code=400, detail="Query must be 1 to 2,000 characters.")
    res = run_pipeline(q, user)
    return {"answer": res["answer"], "doc_ids": res["doc_ids"], "context": res["context"]}

@app.post("/feedback")
def feedback(body: FeedbackRequest, user=Depends(get_current_user)):
    os.makedirs("evals/results", exist_ok=True)
    record = {
        "user_id": user["user_id"],
        "question": body.question,
        "answer": body.answer,
        "rating": body.rating,
    }
    with open("evals/results/feedback.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return {"status": "saved"}