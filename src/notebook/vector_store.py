import json                                               # Reads RBAC/documents_metadata.json
from pathlib import Path                                  # Handles Windows/Mac/Linux file paths cleanly
from langchain_huggingface import HuggingFaceEmbeddings   # Loads BGE Base embedding model locally
from langchain_community.vectorstores import FAISS        # Local vector index

from src.notebook.loader import load_pdfs                 # Extracts text + tables from PDFs
from src.notebook.chunker import chunk_documents          # Splits pages into chunks
from src.notebook.rbac import get_allowed_docs            # Returns doc_ids the current user can access

EMBED_MODEL = "BAAI/bge-base-en-v1.5"                     # Winning model from your retriever eval (100% Hit@4)
INDEX_DIR = "faiss_index"                                 # Folder where the FAISS index is saved


def build_vectorstore():
    # Read document permissions/metadata from JSON
    records = json.loads(Path("RBAC/documents_metadata.json").read_text(encoding="utf-8"))
    # Build a lookup dict: {"FIN_Q1_FY26_Financial_Report.pdf": "FIN-2026-Q1", ...}
    file_to_doc_id = {doc["filename"]: doc["doc_id"] for doc in records}

    # Load and split all PDFs into chunks
    chunks = chunk_documents(load_pdfs())
    for chunk in chunks:
        # Extract just the filename from "data\\pdfs\\FIN_Q1_..."
        fname = Path(chunk.metadata["source"]).name
        # Stamp the matching doc_id onto each chunk so FAISS can filter by it later
        chunk.metadata["doc_id"] = file_to_doc_id[fname]

    emb = HuggingFaceEmbeddings(model_name=EMBED_MODEL)   # Initialize embedding model on CPU
    vs = FAISS.from_documents(chunks, emb)                # Embed all tagged chunks into FAISS
    vs.save_local(INDEX_DIR)                              # Save index to disk for reuse
    return vs


def load_vectorstore():
    emb = HuggingFaceEmbeddings(model_name=EMBED_MODEL)   # Must use the exact same model used to build!
    return FAISS.load_local(
        INDEX_DIR,
        emb,
        allow_dangerous_deserialization=True,             # Allows loading our own local index file
    )


def search_docs(query: str, user: dict, k: int = 4):
    allowed = get_allowed_docs(user)                      # Step 1: Ask RBAC which Approved doc_ids user can see
    if not allowed:                                       # If user has access to zero docs, return empty immediately
        return []

    vs = load_vectorstore()                               # Step 2: Load the saved FAISS index
    return vs.similarity_search(
        query,                                            # User's natural-language question
        k=k,                                              # Return at most 4 authorized chunks
        fetch_k=25,                                       # Pull 25 raw candidates first before filtering
        filter=lambda meta: meta["doc_id"] in allowed,    # Keep ONLY chunks whose doc_id is in allowed
    )


