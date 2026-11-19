import logging
from pathlib import Path
import pdfplumber
from langchain_core.documents import Document

logging.getLogger("pdfminer").setLevel(logging.ERROR)


def _format_table(table: list[list]) -> str:
    rows = []
    for row in table:
        cells = [str(c or "").replace("\n", " ").strip() for c in row]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def load_pdfs(pdfs_dir: Path = Path("data/pdfs")) -> list[Document]:
    all_docs: list[Document] = []
    for pdf_path in sorted(pdfs_dir.glob("*.pdf")):
        with pdfplumber.open(pdf_path) as pdf:
            for page_idx, page in enumerate(pdf.pages):
                text = page.extract_text() or ""
                tables = [_format_table(t) for t in (page.extract_tables() or []) if t]
                content = text.strip()
                if tables:
                    content += "\n\n[TABLES]\n" + "\n\n".join(tables)
                all_docs.append(
                    Document(
                        page_content=content,
                        metadata={"source": str(pdf_path), "page": page_idx},
                    )
                )
    return all_docs
docs = load_pdfs()
print(docs[0])
