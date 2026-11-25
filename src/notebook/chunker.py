from langchain_text_splitters import RecursiveCharacterTextSplitter
from pprint import pp
from src.notebook.loader import load_pdfs

def chunk_documents(docs: list, chunk_size: int = 1000, chunk_overlap: int = 150) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(docs)

if __name__ == "__main__":
    docs = load_pdfs()
    chunks = chunk_documents(docs)
    print(f"Split {len(docs)} pages into {len(chunks)} chunks.")
    pp(chunks[10])