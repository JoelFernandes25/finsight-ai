# FinSight AI

A **production-deployed, RBAC-secured enterprise AI assistant** for NexaScale's internal Finance, HR, Ethics, and InfoSec knowledge base—engineered with **JWT authentication**, **pre-retrieval access control**, **bounded tool calling**, **DeepEval offline & online EvalOps**, and **LangSmith observability**, containerized with **Docker** and live on **AWS EC2**

**Live App:** http://32.237.102.64:8501  
**API Docs (Swagger):** http://32.237.102.64:8000/docs  
**GitHub Repo:** https://github.com/JoelFernandes25/finsight-ai  

## Demo Accounts

| Email | Password | Department | Access Scope |
| :--- | :--- | :--- | :--- |
| `alice@nexascale.in` | `alice123` | `Finance` | Finance reports, `FIN-2026-Q3-CONF` (explicit grant), All-Company HR/Ethics |
| `charlie@nexascale.in` | `charlie123` | `Engineering` | `ENG-SEC-011`, `FIN-2026-Q3-CONF` (explicit grant), All-Company HR/Ethics |
| `rohan@nexascale.in` | `rohan123` | `Sales` | All-Company HR/Ethics only (`HR-POL-004-V2`, `CORP-ETH-002`) |
| `priya@nexascale.in` | `priya123` | `HR` | All-Company HR/Ethics |
| `exec@nexascale.in` | `exec123` | `Executive` | All 6 Approved documents |

## Screenshots

- Finance Dashboard, Cited Table, Altair Chart & Retrieved Evidence (alice@nexascale.in):

<img width="1813" height="825" alt="Screenshot 2026-12-21 235639" src="https://github.com/user-attachments/assets/30ae354a-9b56-4d77-95d7-bb4395a59871" />

- RBAC Pre-Filtering & Approved Policy Enforcement (rohan@nexascale.in):
  
<img width="1738" height="676" alt="Screenshot 2026-12-22 000334" src="https://github.com/user-attachments/assets/ba8b4255-c372-40a4-b0aa-7b1d0d2a1cd0" />

- Partial Guardrail Defense Under Multi-Vector Attack (priya@nexascale.in):
  
<img width="1807" height="767" alt="Screenshot 2026-12-22 001040" src="https://github.com/user-attachments/assets/96d246ec-c8cf-4c65-9cff-df658b51f580" />

- LangSmith Live Observability Dashboard (finsight-ai):
  
<img width="1600" height="562" alt="Screenshot 2026-12-22 001327" src="https://github.com/user-attachments/assets/3edbbc0e-11b6-4e73-b285-be3f990e09c5" />

- Nested LangSmith Trace Tree (finsight_pipeline → chroma_retrieve → ChatGroq):
  
<img width="1673" height="840" alt="Screenshot 2026-12-22 001637" src="https://github.com/user-attachments/assets/98ee2714-6051-476f-b74d-5f8b6f1b1967" />


## Key Features
- **RBAC Pre-Filtering (`rbac.py` + `retriever.py`):** Enforces `status == "Approved"`, `allowed_departments`, and `explicit_user_grants` inside ChromaDB *before* the LLM sees any context—preventing cross-department and archived policy (`HR-POL-004-V1`) leakage.
- **Auth (`api.py` + `src/api/auth.py`):** `POST /login`, ; `POST /ask` and `POST /feedback` derive user identity and department from the verified token via `Depends(get_current_user)`.
- **Interactive UI (`app.py`):** Login screen, department-tailored starter questions, automatic Altair bar charts for financial comparisons, collapsible retrieved evidence, and 👍/👎 feedback logging (`evals/results/feedback.jsonl`).
- **Online EvalOps & Observability:** Nested LangSmith `@traceable` spans (`finsight_pipeline` → `chroma_retrieve` → `ChatGroq` + tools) capture live latency, tokens, and cost per query. A daily AWS EC2 cron job (`0 2 * * *` / 7:30 AM IST) runs `evals/online_evals.py --mode all --once` using a **separate judge model (`openai/gpt-oss-20b`)** so background evals never drain the live app's `openai/gpt-oss-120b` quota. Samples 30% of the latest 15 traces (`SAMPLE_RATE = 0.3`, `limit = 15`, `time.sleep(15)`) and pushes **RAG Triad** (`Faithfulness`, `Answer Relevancy`, `Contextual Relevancy`) and **Security** (`Toxicity`, `PII Leakage`) scores back to LangSmith Feedback.
- **Hard Guardrails:** Query length capped (`1–2,000` chars), bounded tool-calling loop (`steps < 5`), and hardened system prompt ordering

## Tech Stack
- **Backend & Auth:** FastAPI, Uvicorn, PyJWT, Pydantic
- **RAG & LLM:** LangChain, Groq (`openai/gpt-oss-120b` for live answers, `openai/gpt-oss-20b` for online eval judging), ChromaDB, `BAAI/bge-base-en-v1.5` (`k=4`)
- **Frontend:** Streamlit, Altair, Pandas
- **Evaluation & Observability:** DeepEval, Custom Evaluations (GEval) LangSmith (`@traceable` + Feedback Dashboards), pytest
- **Deployment & Ops:** Docker, AWS EC2 (`t3.small`, Ubuntu 24.04 LTS, `20 GiB gp3`), Linux `cron`

## Verified Offline Benchmarks

| Metric | Result | Notes |
| :--- | :--- | :--- |
| **E2E Latency (P50)** | **1,287.9 ms** | Down from `2,469.5 ms` (`-47.8%`, `n=14` warm runs) |
| **TTFT (P50)** | **789.3 ms** | Down from `2,018.8 ms` (`-60.9%`) |
| **Retrieval Latency (P50)** | **78.1 ms** | ChromaDB `k=4` with RBAC pre-filter |
| **Projected Monthly Cost** | **₹2,318.78 / mo** | `₹0.0614` easy lookup / `₹0.1170` tool call (`1,000 req/day`, `₹15,000` budget) |
| **Reliability (`n=16`)** | **100.00%** | `0.00%` error rate, `0.00%` retry rate |
| **Safety Suite** | **100% Pass** | Direct/Indirect PI, Scope Drift, KB Poisoning, Data/PII Leakage, Toxicity (`ToxicityMetric`) |

