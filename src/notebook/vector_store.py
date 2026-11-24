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
    shutil.rmtree(CHROMA_DIR, ignore_errors=True) 
    records = json.loads(Path("RBAC/documents_metadata.json").read_text(encoding="utf-8"))
    file_to_doc_id = {}
    for doc in records:
        file_to_doc_id[doc["filename"]] = doc["doc_id"]

    chunks = chunk_documents(load_pdfs())
    for chunk in chunks:
        fname = Path(chunk.metadata["source"]).name # this is to strip the extra path in the filename and save only name
        chunk.metadata["doc_id"] = file_to_doc_id[fname] # and then we save its name to doc id in metdata

    return Chroma.from_documents(chunks, emb, persist_directory=CHROMA_DIR)
