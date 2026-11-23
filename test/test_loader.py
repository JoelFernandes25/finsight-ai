from src.notebook.loader import load_pdfs


def test_load_pdfs_returns_all_pages():
    docs = load_pdfs()
    assert len(docs) == 9
    assert all(len(doc.page_content.strip()) > 0 for doc in docs)


def test_load_pdfs_includes_metadata():
    docs = load_pdfs()
    for doc in docs:
        assert "source" in doc.metadata
        assert "page" in doc.metadata
        
def test_load_pdfs_extracts_table_numbers():
    docs = load_pdfs()
    q1_page = next(d for d in docs if "FIN_Q1" in d.metadata["source"] and d.metadata["page"] == 0)
    assert "42.50" in q1_page.page_content
