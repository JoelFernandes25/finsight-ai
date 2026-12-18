import json
import shutil
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langsmith import traceable

from src.notebook.loader import load_pdfs
from src.notebook.chunker import chunk_documents
from src.notebook.rbac import get_allowed_docs

EMBED_MODEL = "BAAI/bge-base-en-v1.5"
CHROMA_DIR = "chroma_db"
emb = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

@traceable(name="chroma_retrieve", run_type="retriever")
def retriever(query: str, user: dict, k: int = 4):
    allowed = get_allowed_docs(user)
    if not allowed:
        return []

    vs = Chroma(persist_directory=CHROMA_DIR, embedding_function=emb)
    return vs.similarity_search(
        query,
        k=k,
        filter={"doc_id": {"$in": allowed}},
    )