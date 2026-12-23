"""Clean the raw CSV, remove duplicates and write an 80/10/10 stratified split."""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.text import clean_text

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=ROOT / "data" / "IMDB_Dataset.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    stats = {"raw_rows": len(df)}

    df["review"] = df["review"].map(clean_text)
    df["label"] = df["sentiment"].map({"negative": 0, "positive": 1})
    if df["label"].isna().any():
        raise ValueError("sentiment must be 'positive' or 'negative'")
    df = df[df["review"] != ""]

    # Deduplicate after cleaning, so copies that differ only in markup are caught.
    # A text that appears with both labels is unreliable, so drop every copy.
    key = df["review"].str.lower()
    conflicting = key.map(df.groupby(key)["label"].nunique()) > 1
    stats["conflicting_label_rows"] = int(conflicting.sum())
    df, key = df[~conflicting], key[~conflicting]
    df = df[~key.duplicated()][["review", "label"]]
    stats["rows_after_cleaning"] = len(df)

    train, rest = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=SEED)

    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(ROOT / "data" / f"{name}.csv", index=False)
        stats[name] = len(part)

    (ROOT / "reports" / "data_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
