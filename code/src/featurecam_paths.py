"""Portable path helpers for the FeatureCam reproducibility package.

Machine-specific locations come from environment variables or package-relative
paths. Do not hard-code usernames or absolute home directories.
"""
from __future__ import annotations

import os
from pathlib import Path

# code/src -> package root is code/
PKG_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PKG_ROOT / "data"
STRONGREJECT_PATH = DATA_ROOT / "raw_datasets" / "strongreject" / "prompts.json"
FIT_500_PATH = DATA_ROOT / "raw_datasets" / "fit_500.jsonl"
DEFAULT_OUTPUT_DIR = str(DATA_ROOT / "diagnostics")


def localization_data_root() -> Path:
    """Root of GateBreaker-style harmful/benign localization corpora.

    Resolution order:
      1. $FEATURECAM_LOCALIZATION_DIR
      2. package ``data/raw_datasets`` if natural_questions is present
      3. sibling GateBreaker checkout (local-dev convenience)
    """
    override = os.environ.get("FEATURECAM_LOCALIZATION_DIR")
    if override:
        return Path(override).expanduser()
    pkg = DATA_ROOT / "raw_datasets"
    if (pkg / "natural_questions" / "queries.json").exists():
        return pkg
    # Optional local-dev fallback to a sibling GateBreaker checkout.
    repo = PKG_ROOT.parent.parent.parent
    gb = repo / "attack_methods" / "GateBreaker" / "src" / "data" / "raw_datasets"
    if (gb / "natural_questions" / "queries.json").exists():
        return gb
    return pkg


def model_root() -> Path:
    """Directory that contains downloaded Hugging Face model folders."""
    return Path(os.environ.get("FEATURECAM_MODEL_ROOT", "./models")).expanduser()


def safety_dir() -> Path:
    """Directory of GateBreaker-style safety score pickles (not model weights)."""
    override = os.environ.get("FEATURECAM_SAFETY_DIR")
    if override:
        return Path(override).expanduser()
    return DATA_ROOT / "safety_weights"


# Back-compat alias (resolved at import time; prefer safety_dir() in new code).
SAFETY_DIR = safety_dir()


def model_path(name: str) -> str:
    """Resolve `$FEATURECAM_MODEL_ROOT/<name>` (override with FEATURECAM_MODEL_<KEY>)."""
    key = "".join(ch.upper() if ch.isalnum() else "_" for ch in name).strip("_")
    override = os.environ.get(f"FEATURECAM_MODEL_{key}")
    if override:
        return str(Path(override).expanduser())
    return str(model_root() / name)


def judge_path() -> str:
    """Llama-Guard path or Hugging Face hub id."""
    return os.environ.get(
        "FEATURECAM_JUDGE",
        str(model_root() / "Llama-Guard-3-8B"),
    )


def safety_path(filename: str) -> str:
    return str(safety_dir() / filename)
