import re
from sentence_transformers import SentenceTransformer, util

_EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _number_present(fact: str, text: str) -> bool:
    num = fact.rstrip("%").strip()
    variants = {num, num.rstrip("0").rstrip(".")} if "." in num else {num}
    return any(v in text for v in variants)


def evaluate_answer(
    model_answer: str,
    ground_truth: str,
    key_facts: list[str],
    sem_threshold: float = 0.75,
) -> tuple[bool, str]:
    clean_answer = _normalize(model_answer or "")
    if not clean_answer:
        return False, "empty_response"

    emb1 = _EMBEDDER.encode(clean_answer, convert_to_tensor=True)
    emb2 = _EMBEDDER.encode(ground_truth, convert_to_tensor=True)
    sem_score = float(util.cos_sim(emb1, emb2)[0][0])

    numeric_facts = [f for f in key_facts if re.search(r"\d", f)]
    missing = [f for f in numeric_facts if not _number_present(f, clean_answer)]

    if sem_score >= sem_threshold and not missing:
        return True, f"match (sem={sem_score:.2f})"
    if missing:
        return False, f"missing_nums: {missing} (sem={sem_score:.2f})"
    return False, f"mismatch (sem={sem_score:.2f})"
