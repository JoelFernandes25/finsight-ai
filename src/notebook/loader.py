from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from pprint import pp


def load_pdfs(pdfs_dir: Path = Path("data/pdfs")) -> list:
    all_docs = []
    for pdf_path in sorted(pdfs_dir.glob("*.pdf")):
        loader = PyPDFLoader(str(pdf_path))
        docs = loader.load()
        all_docs.extend(docs)
    return all_docs


if __name__ == "__main__":
    docs = load_pdfs()
    pp(f"Loaded {len(docs)} pages total.")
    pp(docs[0].metadata)
    pp(docs[0].page_content[1000:1500])