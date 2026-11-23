import json
import shutil
from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from src.notebook.loader import load_pdfs
from src.notebook.chunker import chunk_documents
from src.notebook.rbac import get_allowed_docs

EMBED_MODEL = "BAAI/bge-base-en-v1.5"
CHROMA_DIR = "chroma_db"
emb = HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def build_vectorstore():
    shutil.rmtree(CHROMA_DIR, ignore_errors=True)  # Prevents duplicate chunks on rebuild
    records = json.loads(Path("RBAC/documents_metadata.json").read_text(encoding="utf-8"))
    file_to_doc_id = {doc["filename"]: doc["doc_id"] for doc in records}

    chunks = chunk_documents(load_pdfs())
    for chunk in chunks:
        fname = Path(chunk.metadata["source"]).name
        chunk.metadata["doc_id"] = file_to_doc_id[fname]

    return Chroma.from_documents(chunks, emb, persist_directory=CHROMA_DIR)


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