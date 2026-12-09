import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def get_default_repo_root() -> Path:
    """Resolve repository root assuming this script lives in <root>/news-categorization/data."""
    return Path(__file__).resolve().parents[2]


def merge_title_into_content(df: pd.DataFrame) -> pd.DataFrame:
    """Merge 'title' and 'content' into the 'content' column while preserving original rows."""
    df = df.copy()
    has_title = "title" in df.columns
    has_content = "content" in df.columns

    if has_title and has_content:
        titles = df["title"].fillna("").astype(str).str.strip()
        contents = df["content"].fillna("").astype(str).str.strip()
        # Join non-empty title and content cleanly without leading/trailing extra spaces
        df["content"] = [
            f"{t} {c}".strip() if (t and c) else (t or c)
            for t, c in zip(titles, contents)
        ]
    elif has_title and not has_content:
        print("Warning: 'content' column not found; copying 'title' into 'content'.")
        df["content"] = df["title"].fillna("").astype(str).str.strip()
    elif not has_content:
        raise ValueError(
            "Dataset must contain 'content' (and optionally 'title') column."
        )

    return df


def split_dataset(
    input_csv: Path,
    output_dir: Path,
    train_size: float = 0.8,
    test_size: float | None = None,
    stratify_col: str = "category_level_2",
    random_state: int = 42,
) -> tuple[Path, Path]:
    """Merge title into content, stratify by target column, and save train/test CSVs."""
    if not input_csv.exists():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    df = pd.read_csv(input_csv)
    if stratify_col not in df.columns:
        raise ValueError(
            f"Stratification column '{stratify_col}' not found in dataset."
        )

    df = merge_title_into_content(df)

    # Drop rows with missing stratification labels so train_test_split can stratify cleanly
    null_targets = int(df[stratify_col].isna().sum())
    if null_targets > 0:
        print(
            f"Warning: dropping {null_targets} rows with missing '{stratify_col}' before stratified split."
        )
        df = df.dropna(subset=[stratify_col]).copy()

    # Check minimum class count required for stratified splitting
    class_counts = df[stratify_col].value_counts()
    rare_classes = class_counts[class_counts < 2]
    if not rare_classes.empty:
        raise ValueError(
            f"Stratification requires at least 2 samples per '{stratify_col}', "
            f"but found {len(rare_classes)} classes with <2 samples: {rare_classes.to_dict()}"
        )

    effective_test_size = (
        test_size if test_size is not None else round(1.0 - train_size, 10)
    )
    if (
        train_size <= 0
        or effective_test_size <= 0
        or (train_size + effective_test_size) > 1.000001
    ):
        raise ValueError(
            f"Invalid split sizes: train_size={train_size}, test_size={effective_test_size}. "
            "Values must be positive and sum to at most 1.0."
        )

    train_df, test_df = train_test_split(
        df,
        train_size=train_size,
        test_size=test_size,
        stratify=df[stratify_col],
        random_state=random_state,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print("Merged 'title' and 'content' into 'content' column.")
    print(f"Total rows after filtering: {len(df)}")
    print(f"Train rows: {len(train_df)} -> {train_path}")
    print(f"Test rows:  {len(test_df)} -> {test_path}")
    print(f"Unique '{stratify_col}' classes: {df[stratify_col].nunique()}")

    return train_path, test_path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for dataset splitting."""
    default_root = get_default_repo_root()
    parser = argparse.ArgumentParser(
        description="Merge title into content and perform stratified train/test split by category_level_2."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=default_root / "data" / "raw" / "MN-DS-news-classification.csv",
        help="Path to the input dataset CSV file.",
    )
    parser.add_argument(
        "--train-size",
        type=float,
        default=0.8,
        help="Proportion of samples in the training set (e.g., 0.8).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proportion of samples in the test set (e.g., 0.2).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_root / "data" / "interim",
        help="Destination directory where train.csv and test.csv will be saved.",
    )
    parser.add_argument(
        "--stratify-col",
        type=str,
        default="category_level_2",
        help="Column used for stratified splitting (default: category_level_2).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    split_dataset(
        input_csv=args.input_csv,
        output_dir=args.output_dir,
        train_size=args.train_size,
        test_size=args.test_size,
        stratify_col=args.stratify_col,
        random_state=args.random_state,
    )
