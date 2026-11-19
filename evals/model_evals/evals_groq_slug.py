"""
Shortlisting the models for evaluations.
Model with higher score -> Selected 

"""
MODELS = [
    ("OpenAI GPT OSS 120B", "openai/gpt-oss-120b"),
    ("OpenAI GPT OSS 20B",  "openai/gpt-oss-20b"),
    ("Meta Llama 3.3 70B",  "llama-3.3-70b-versatile"),
    ("Meta Llama 3.1 8B",   "llama-3.1-8b-instant"),
    ("Qwen 3.8 27B",        "qwen/qwen3.8-27b"),
]


if __name__ == "__main__":
    print(f"{len(MODELS)} models under test:")
    for name, slug in MODELS:
        print(f"  {name:18s} -> {slug}")