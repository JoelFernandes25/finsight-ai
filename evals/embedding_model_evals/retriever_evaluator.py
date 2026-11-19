def evaluate_retrieval(retrieved_docs, expected_doc_ids):
    retrieved_ids = []
    for doc in retrieved_docs:
        retrieved_ids.append(doc.metadata["doc_id"])

    missing = []
    for doc_id in expected_doc_ids:
        if doc_id not in retrieved_ids:
            missing.append(doc_id)

    if len(missing) == 0:
        return True, "hit"
    return False, f"missed {missing}"
