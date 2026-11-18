"""
The 3 shortlisted models under test, as OpenRouter slugs.
Kept as a list of (display_name, slug) so output tables show friendly names.
"""
MODELS = [
    ("Kimi K3.1 Pro",   "moonshotai/kimi-k3.1-pro"),  # Best reasoning & Brutal accuracy
    ("Nemotron 3.5 Light", "nvidia/nemotron-3.5-lightning:free"),      # Fastest low-latency pick
    ("ERNIE 5.5 Flash",    "baidu/ernie-5.5-flash-preview:free"),      # Fast flash-tier alternative
]


if __name__ == "__main__":
    print(f"{len(MODELS)} models under test:")
    for name, slug in MODELS:
        print(f"  {name:18s} -> {slug}")