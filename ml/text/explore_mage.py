"""Look at the MAGE dataset before training: size, label balance, text lengths, duplicates.

Run from the ml folder:
    .venv\\Scripts\\python text\\explore_mage.py      (Windows)
    .venv/bin/python text/explore_mage.py             (Mac)

The first run downloads MAGE from Hugging Face (a few hundred MB) and caches it.
"""

import pandas as pd
from mage import AI_LABEL, HUMAN_LABEL, MAX_CHARS, MIN_CHARS, SPLITS, clean, load_raw

# Characters of each example text to print.
EXAMPLE_CHARS = 300


def describe(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Print one split's size, length limits, duplicates and label balance.

    Args:
        name: The split name, for the heading.
        df: The split from load_raw().

    Returns:
        The cleaned split (in range, no duplicates).
    """
    in_range = df[(df["chars"] >= MIN_CHARS) & (df["chars"] <= MAX_CHARS)]
    kept = clean(df)

    print(f"\n=== {name} ===")
    print(f"Rows:                     {len(df):>8,}")
    print(f"200-5000 characters:      {len(in_range):>8,}  ({len(in_range) / len(df):.0%})")
    print(f"  too short (<{MIN_CHARS}):       {(df['chars'] < MIN_CHARS).sum():>8,}")
    print(f"  too long (>{MAX_CHARS}):       {(df['chars'] > MAX_CHARS).sum():>8,}")
    print(f"Duplicates removed:       {len(in_range) - len(kept):>8,}")
    print(f"Kept:                     {len(kept):>8,}")

    counts = kept["label"].value_counts()
    human, ai = counts.get(HUMAN_LABEL, 0), counts.get(AI_LABEL, 0)
    print(f"  human (0):              {human:>8,}  ({human / len(kept):.0%})")
    print(f"  AI (1):                 {ai:>8,}  ({ai / len(kept):.0%})")
    print(
        f"Median length (chars):    human {kept[kept.label == HUMAN_LABEL].chars.median():,.0f}"
        f" | AI {kept[kept.label == AI_LABEL].chars.median():,.0f}"
    )
    return kept


def main():
    """Print a summary of each MAGE split, the overlap between splits, and two examples."""
    raw = load_raw()
    splits = {name: describe(name, raw[name]) for name in SPLITS}

    # The same text in two splits would leak test answers into training.
    train_texts = set(splits["train"]["text"])
    print("\n=== Overlap between splits (should be 0) ===")
    # Compare each later split with train.
    for name in ["validation", "test"]:
        overlap = splits[name]["text"].isin(train_texts).sum()
        print(f"train & {name}: {overlap:,}")
    overlap = splits["validation"]["text"].isin(set(splits["test"]["text"])).sum()
    print(f"validation & test: {overlap:,}")

    print("\n=== One example of each (train) ===")
    # Print the first human and the first AI text.
    for label, word in [(HUMAN_LABEL, "HUMAN"), (AI_LABEL, "AI")]:
        row = splits["train"][splits["train"]["label"] == label].iloc[0]
        print(f"[{word}, source: {row['src']}] {row['text'][:EXAMPLE_CHARS]}...\n")


if __name__ == "__main__":
    main()
