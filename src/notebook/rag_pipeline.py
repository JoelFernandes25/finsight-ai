from src.notebook.retriever import retriever
from src.notebook.generator import generate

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
    alice = {"user_id": "alice@nexascale.in", "department": "Finance"}
    res = run_pipeline("Compare Q1 and Q2 operating expenses and calculate the % change.", alice)
    print("QUERY:  ", res["query"])
    print("DOC_IDS:", res["doc_ids"])
    print("ANSWER:\n", res["answer"])
    print('\n')
    charlie = {"user_id": "charlie@nexascale.in", "department": "Engineering"}
    res2 = run_pipeline("What was Q2 net profit?", charlie)
    print("DOC_IDS:", res2["doc_ids"])
    print("ANSWER:\n", res2["answer"])
    
    