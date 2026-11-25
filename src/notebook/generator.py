from dotenv import load_dotenv
from langchain_groq import ChatGroq

from src.notebook.retriever import retriever
from src.notebook.calculator import TOOLS

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-120b", temperature=0).bind_tools(TOOLS)
tools_by_name = {t.name: t for t in TOOLS}

SYSTEM_PROMPT = r"""You are FinSight AI, an Enterprise Document Intelligence Assistant helping employees find, compare, and analyze company financial reports, HR policies, ethics rules, and technical documents.

Rules:
1. Grounding: Answer ONLY using the facts in <context>. Never use outside knowledge, extrapolate, or invent numbers.
2. Insufficient Evidence: If <context> lacks enough information (for example, only contains budget targets when actuals are asked), state "Insufficient evidence" and specify what is missing.
3. Deterministic Math: Never calculate arithmetic in your head. Always use the calculator tools (difference, pct_change, margin_pct) whenever a question asks for changes, differences, or margins.
4. Version Awareness: Rely on Approved documents over Archived or Draft versions unless the user explicitly asks to compare versions.
5. Citations: Cite every factual claim and number inline using the exact format (doc_id, Page X).
6. Formatting: Write clean, concise Markdown. Never use LaTeX math blocks like \[...\] or \frac. When you call create_chart, do not paste the JSON into your text answer."""


def generate_answer(question, user):
    docs = retriever(question, user)
    if not docs:
        return {"answer": "Insufficient evidence: no authorized documents found.", "docs": [], "chart": None}

    context = ""
    for d in docs:
        doc_id = d.metadata["doc_id"]
        page = d.metadata["page"] + 1
        context += f"[doc_id={doc_id} | page={page}]\n{d.page_content}\n\n"

    messages = [
        ("system", SYSTEM_PROMPT),
        ("user", f"<context>\n{context}</context>\n\nQuestion: {question}"),
    ]

    chart = None
    resp = model.invoke(messages)
    while resp.tool_calls:
        messages.append(resp)
        for tc in resp.tool_calls:
            result = tools_by_name[tc["name"]].invoke(tc["args"])
            if tc["name"] == "create_chart":
                chart = result
            messages.append({"role": "tool", "content": str(result), "tool_call_id": tc["id"]})
        resp = model.invoke(messages)

    return {"answer": resp.content, "docs": docs, "chart": chart}


if __name__ == "__main__":
    alice = {"user_id": "alice@nexascale.in", "department": "Finance"}
    out = generate_answer("Compare Q1 and Q2 operating expenses and calculate the % change.", alice)
    print(out["answer"])
    print("\n")
    out1 = generate_answer("What are the P1 and P2 security incident SLAs?", alice)
    print(out1["answer"])
    print("\n")
    out2 = generate_answer(
        "Compare Q1 and Q2 operating expenses, calculate the % change, and show a bar chart.",
        alice,
    )
    print(out2["answer"])
    print("\nCHART DATA:", out2["chart"])