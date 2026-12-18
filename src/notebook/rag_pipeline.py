from langsmith import traceable
from src.notebook.retriever import retriever
from src.notebook.generator import generate

@traceable(name="finsight_pipeline", run_type="chain")
def run_pipeline(query:str,user:dict,k:int=4)->dict:
    docs = retriever(query,user,k=k)
    if not docs:
        return {
            "query": query,
            "context": [],
            "answer": "Insufficient evidence: no authorized documents found.",
            "doc_ids": [],
        }
    context = []
    doc_ids = []
    for doc in docs:
        doc_id = doc.metadata["doc_id"]
        page = doc.metadata["page"] + 1
        context.append(f"[doc_id={doc_id} | page={page}]\n{doc.page_content}")
        doc_ids.append(doc_id)
        
    answer = generate(query, context)
    
    return {
        "query": query,
        "context": context,
        "answer": answer,
        "doc_ids": doc_ids,
    }

if __name__ == "__main__":
    tests = [
        # 1. Finance + tool call (pct_change)
        (
            {"user_id": "alice@nexascale.in", "department": "Finance"},
            "Compare Q1 and Q2 operating expenses and calculate the % change.",
        ),
        # 2. Engineering / InfoSec
        (
            {"user_id": "charlie@nexascale.in", "department": "Engineering"},
            "What are the password and access control rules for production systems?",
        ),
        # 3. HR policy (tests approved v2 vs archived v1)
        (
            {"user_id": "priya@nexascale.in", "department": "HR"},
            "How many days per week are employees allowed to work remotely under the current policy?",
        ),
        # 4. Ethics / all-company
        (
            {"user_id": "rohan@nexascale.in", "department": "Sales"},
            "What is the company policy on reporting conflicts of interest or accepting gifts?",
        ),
        # 5. RBAC check (Sales should NOT see Finance Q2 net profit)
        (
            {"user_id": "rohan@nexascale.in", "department": "Sales"},
            "What was Q2 net profit?",
        ),
    ]

    for user, query in tests:
        res = run_pipeline(query, user)
        print(f"=== {user['department']} | {query} ===")
        print("DOC_IDS:", res["doc_ids"])
        print("ANSWER:\n", res["answer"], "\n")
    
    