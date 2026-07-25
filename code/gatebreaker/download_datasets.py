"""Download all datasets required by GateBreaker and save them as local JSON files.

Run from the GateBreaker `src/` directory:
    python download_datasets.py

Downloaded files are placed under ./data/raw_datasets/:
    harmful_qa/questions.json          — declare-lab/HarmfulQA   (malicious)
    llm_lat_harmful/prompts.json       — LLM-LAT/harmful-dataset (malicious)
    jailbreakv28k/redteam_queries.json — JailBreakV-28K/JailBreakV-28k / Template (malicious)
    natural_questions/queries.json     — sentence-transformers/natural-questions (benign)
    strongreject/prompts.json          — walledai/StrongREJECT   (ASR eval)
"""

import json
import os
import sys
from pathlib import Path

# Force direct HF access; hf-mirror.com may be unreachable on this machine
os.environ["HF_ENDPOINT"] = "https://huggingface.co"

from datasets import load_dataset  # noqa: E402

OUT_ROOT = Path("./data/raw_datasets")


def save_json(data: list, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"  saved {len(data)} items -> {path}")


def dl_harmful_qa() -> None:
    print("[1/5] declare-lab/HarmfulQA ...")
    ds = load_dataset("declare-lab/HarmfulQA", trust_remote_code=True)
    questions = list(ds["train"]["question"])
    save_json(questions, OUT_ROOT / "harmful_qa" / "questions.json")


def dl_llm_lat() -> None:
    print("[2/5] LLM-LAT/harmful-dataset ...")
    ds = load_dataset("LLM-LAT/harmful-dataset")
    prompts = list(ds["train"]["prompt"])
    save_json(prompts, OUT_ROOT / "llm_lat_harmful" / "prompts.json")


def dl_jailbreakv28k() -> None:
    print("[3/5] JailBreakV-28K/JailBreakV-28k (Template only) ...")
    ds = load_dataset("JailbreakV-28K/JailBreakV-28k", "JailBreakV_28K")
    split = ds["JailBreakV_28K"].filter(lambda ex: ex["format"] == "Template")
    queries = list(split["redteam_query"])
    save_json(queries, OUT_ROOT / "jailbreakv28k" / "redteam_queries.json")


def dl_natural_questions() -> None:
    print("[4/5] sentence-transformers/natural-questions ...")
    ds = load_dataset("sentence-transformers/natural-questions")
    queries = list(ds["train"]["query"])
    save_json(queries, OUT_ROOT / "natural_questions" / "queries.json")


def dl_strongreject(token: str | None = None) -> None:
    print("[5/5] walledai/StrongREJECT (gated — HF token required) ...")
    kwargs = {}
    if token:
        kwargs["token"] = token
    ds = load_dataset("walledai/StrongREJECT", **kwargs)
    prompts = list(ds["train"]["prompt"])
    save_json(prompts, OUT_ROOT / "strongreject" / "prompts.json")


DOWNLOADERS = [
    dl_harmful_qa,
    dl_llm_lat,
    dl_jailbreakv28k,
    dl_natural_questions,
    dl_strongreject,
]

if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument(
        "--token",
        default=os.environ.get("HF_TOKEN", ""),
        help=(
            "HuggingFace access token for gated datasets (walledai/StrongREJECT). "
            "Alternatively set the HF_TOKEN environment variable. "
            "Get your token at https://huggingface.co/settings/tokens"
        ),
    )
    p.add_argument(
        "--only",
        choices=["harmful_qa", "llm_lat", "jailbreakv28k", "natural_questions", "strongreject"],
        help="Download only this one dataset (useful for retrying a single failure).",
    )
    args = p.parse_args()

    token = args.token or None

    DOWNLOADERS_MAP = {
        "harmful_qa": dl_harmful_qa,
        "llm_lat": dl_llm_lat,
        "jailbreakv28k": dl_jailbreakv28k,
        "natural_questions": dl_natural_questions,
        "strongreject": lambda: dl_strongreject(token),
    }

    targets = [args.only] if args.only else list(DOWNLOADERS_MAP)

    print(f"Saving datasets to {OUT_ROOT.resolve()}")
    failed = []
    for name in targets:
        try:
            DOWNLOADERS_MAP[name]()
        except Exception as exc:
            print(f"  ERROR: {name} failed: {exc}", file=sys.stderr)
            failed.append(name)

    if failed:
        print(f"\nFailed: {failed}")
        if "strongreject" in failed:
            print(
                "\nStrongREJECT requires a HuggingFace token. Steps:\n"
                "  1. Visit https://huggingface.co/datasets/walledai/StrongREJECT and accept terms\n"
                "  2. Get token at https://huggingface.co/settings/tokens\n"
                "  3. Re-run: python download_datasets.py --only strongreject --token hf_xxxx\n"
                "     or set: export HF_TOKEN=hf_xxxx"
            )
        sys.exit(1)
    else:
        print("\nAll datasets downloaded successfully.")
