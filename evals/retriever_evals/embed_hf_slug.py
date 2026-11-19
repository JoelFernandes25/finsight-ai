EMBEDDING_MODELS = [
    ("MiniLM L6", "sentence-transformers/all-MiniLM-L6-v2"),  # ~90 MB, fast baseline
    ("BGE Small", "BAAI/bge-small-en-v1.5"),                  # ~130 MB, strong small retriever
    ("BGE Base",  "BAAI/bge-base-en-v1.5"),                   # ~440 MB, higher accuracy
    ("E5 Small",  "intfloat/e5-small-v2"),                    # ~130 MB, alternative family
]

if __name__ == "__main__":
    print(f"{len(EMBEDDING_MODELS)} models under test:")
    for name, slug in EMBEDDING_MODELS:
        print(f"  {name:18s} -> {slug}")