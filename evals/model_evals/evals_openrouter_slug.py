"""
Shortlisting the models for evaluations.
Model with higher score -> Selected 

"""
MODELS = [
    ("Meta Llama 3.1 8B",   "meta-llama/llama-3.1-8b-instruct"),
    ("Meta Llama 3.3 70B",  "meta-llama/llama-3.3-70b-instruct"),
    ("OpenAI GPT OSS 120B", "openai/gpt-oss-120b"),
    ("OpenAI GPT OSS 20B",  "openai/gpt-oss-20b"),
]

if __name__ == "__main__":
    print(f"{len(MODELS)} models under test:")
    for name, slug in MODELS:
        print(f"  {name:18s} -> {slug}")