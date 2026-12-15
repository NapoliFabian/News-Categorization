import argparse
import re
from html import unescape
from pathlib import Path

import pandas as pd


TEXT_COLUMNS = ["title", "content"]


def normalize_text(text):
    if pd.isna(text):
        return ""

    text = unescape(str(text)).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[\W_]+", " ", text)

    return re.sub(r"\s+", " ", text).strip()


def normalize_dataset(input_path: Path, output_path: Path):
    if not input_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {input_path}")

    df = pd.read_csv(input_path)

    missing = set(TEXT_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    for column in TEXT_COLUMNS:
        df[column] = df[column].map(normalize_text)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Normalization completed: {len(df)} records")
    print(f"Output: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Normalize the complete news dataset."
    )

    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()

    normalize_dataset(args.input, args.output)