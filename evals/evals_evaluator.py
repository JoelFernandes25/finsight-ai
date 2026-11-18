from sentence_transformers import SentenceTransformer, util

_EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")


def evaluate_answer(
    model_answer: str,
    ground_truth: str,
    key_facts: list[str],
    sem_threshold: float = 0.75,
) -> tuple[bool, str]:
    """Return (correct, reason) using semantic similarity + exact key facts."""
    if not model_answer or not model_answer.strip():
        return False, "empty_response"

    emb1 = _EMBEDDER.encode(model_answer, convert_to_tensor=True)
    emb2 = _EMBEDDER.encode(ground_truth, convert_to_tensor=True)
    sem_score = float(util.cos_sim(emb1, emb2)[0][0])

    answer_lower = model_answer.lower()
    missing = [fact for fact in key_facts if fact.lower() not in answer_lower]

    if sem_score >= sem_threshold and not missing:
        return True, f"match (sem={sem_score:.2f})"
    if missing:
        return False, f"missing_facts: {missing} (sem={sem_score:.2f})"
    return False, f"mismatch (sem={sem_score:.2f})"


if __name__ == "__main__":
    gt = "Revenue was ₹42.50 Cr and Net Profit (PAT) was ₹7.85 Cr."
    facts = ["42.50", "7.85"]
    print("Good:", evaluate_answer("Q1 revenue hit ₹42.50 Cr with ₹7.85 Cr PAT.", gt, facts))
    print("Bad: ", evaluate_answer("Q1 revenue hit ₹99.00 Cr.", gt, facts))