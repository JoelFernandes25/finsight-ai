import logging
from pathlib import Path
import pdfplumber
from langchain_core.documents import Document

logging.getLogger("pdfminer").setLevel(logging.ERROR)

_PUA_TABLE = str.maketrans({
    "\ue071": "0", "\ue072": "1", "\ue073": "2", "\ue074": "3", "\ue075": "4",
    "\ue076": "5", "\ue077": "6", "\ue078": "7", "\ue079": "8", "\ue07a": "9",
    "\ue094": ".",
})


def _format_table(table):
    rows = []
    for row in table:
        cells = [str(c or "").replace("\n", " ").strip() for c in row]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)


def load_pdfs(pdfs_dir=Path("data/pdfs")):
    all_docs = []
    for pdf_path in sorted(pdfs_dir.glob("*.pdf")):
        with pdfplumber.open(pdf_path) as pdf:
            for page_idx, page in enumerate(pdf.pages):
                content = (page.extract_text() or "").strip()
                tables = [_format_table(t) for t in (page.extract_tables() or []) if t]
                if tables:
                    content += "\n\n[TABLES]\n" + "\n\n".join(tables)

                content = content.translate(_PUA_TABLE)
                all_docs.append(Document(page_content=content, metadata={"source": str(pdf_path), "page": page_idx}))
    return all_docs


if __name__ == "__main__":
    docs = load_pdfs()
    print(docs[0])
