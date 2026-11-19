import json
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from src.notebook.loader import load_pdfs
from src.notebook.chunker import chunk_documents
from src.notebook.rbac import get_allowed_docs

EMBED_MODEL = "BAAI/bge-base-en-v1.5"
INDEX_DIR = "faiss_index"


def build_vectorstore():
    records = json.loads(Path("RBAC/documents_metadata.json").read_text(encoding="utf-8"))
    file_to_doc_id = {doc["filename"]: doc["doc_id"] for doc in records}

    chunks = chunk_documents(load_pdfs())
    for chunk in chunks:
        fname = Path(chunk.metadata["source"]).name
        chunk.metadata["doc_id"] = file_to_doc_id[fname]

    emb = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vs = FAISS.from_documents(chunks, emb)
    vs.save_local(INDEX_DIR)
    return vs


def load_vectorstore():
    emb = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    return FAISS.load_local(
        INDEX_DIR,
        emb,
        allow_dangerous_deserialization=True,
    )


def search_docs(query: str, user: dict, k: int = 4):
    allowed = get_allowed_docs(user)
    if not allowed:
        return []

    vs = load_vectorstore()
    return vs.similarity_search(
        query,
        k=k,
        fetch_k=25,
        filter=lambda meta: meta["doc_id"] in allowed,
    )
