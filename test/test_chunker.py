from src.notebook.loader import load_pdfs
from src.notebook.chunker import chunk_documents


def test_chunk_documents_splits_and_keeps_metadata():
    docs = load_pdfs()
    chunks = chunk_documents(docs)

    assert len(chunks) > len(docs)
    for chunk in chunks:
        assert len(chunk.page_content.strip()) > 0
        assert "source" in chunk.metadata
        assert "page" in chunk.metadata