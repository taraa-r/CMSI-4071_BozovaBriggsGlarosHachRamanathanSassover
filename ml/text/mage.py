"""Shared loading and cleaning for the MAGE dataset (see DATASETS.md)."""

import re

import pandas as pd
from datasets import load_dataset

MIN_CHARS = 200  # SRS 5.5.3, same limits as the extension
MAX_CHARS = 5000
SPLITS = ["train", "validation", "test"]
# Exact dataset version (Hugging Face commit), so every run uses the same data.
# Main branch of yaful/MAGE; unchanged since May 22, 2024.
MAGE_REVISION = "342663f0a2b775455c023f5d36a1341ff0ec5402"

# Labels used everywhere in RealEye (MAGE itself uses the opposite: 1 = human).
HUMAN_LABEL = 0
AI_LABEL = 1
LABELS = (HUMAN_LABEL, AI_LABEL)


def domain(src: str) -> str:
    """Get the writing type from a MAGE source name.

    Args:
        src: A MAGE "src" value, such as "yelp_human" or "sci_gen_machine_continuation_gpt2".

    Returns:
        The part before "_human" or "_machine", such as "yelp" or "sci_gen".
    """
    return re.split(r"_(?:human|machine)", src, maxsplit=1)[0]


def normalize(text: str) -> str:
    """Collapse each run of whitespace into one space and trim the ends.

    Args:
        text: The raw text.

    Returns:
        The normalized text.
    """
    return re.sub(r"\s+", " ", text).strip()


def load_raw() -> dict[str, pd.DataFrame]:
    """Load all MAGE splits, whitespace-normalized, with labels flipped to 0 = human, 1 = AI.

    Downloads MAGE from Hugging Face on the first run, then uses the local cache.

    Returns:
        A dict from split name ("train", "validation", "test") to a DataFrame with the MAGE
        columns plus "chars" (the normalized text length).
    """
    mage = load_dataset("yaful/MAGE", revision=MAGE_REVISION)
    splits = {}
    # Normalize each split the same way.
    for name in SPLITS:
        df = mage[name].to_pandas()
        df["text"] = df["text"].map(normalize)
        df["label"] = AI_LABEL - df["label"]  # MAGE uses 1 = human
        df["chars"] = df["text"].str.len()
        splits[name] = df
    return splits


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Keep 200-5000 character texts and drop exact duplicates.

    Args:
        df: A split from load_raw().

    Returns:
        The rows that are in range, with only the first copy of each text.
    """
    in_range = df[(df["chars"] >= MIN_CHARS) & (df["chars"] <= MAX_CHARS)]
    return in_range.drop_duplicates(subset="text")
