import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    ROOT / "data/interim/normalization/MS-DS_dataset_normalized.csv"
)

OUTPUT_DIR = ROOT / "data/interim"

RANDOM_STATE = 42
TRAIN_SIZE = 0.8
STRATIFY_COL = "category_level_2"


# --------------------------------------------------
# SPLITTING
# --------------------------------------------------

def split_dataset(
    input_csv: Path = INPUT_PATH,
    output_dir: Path = OUTPUT_DIR,
    train_size: float = TRAIN_SIZE,
    stratify_col: str = STRATIFY_COL,
    random_state: int = RANDOM_STATE,
):

    if not input_csv.is_file():
        raise FileNotFoundError(f"Dataset not found: {input_csv}")

    df = pd.read_csv(input_csv)

    required_columns = {
        "title",
        "content",
        stratify_col,
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    # Remove rows without target labels.
    df = df.dropna(subset=[stratify_col]).copy()

    # Check minimum samples per class.
    counts = df[stratify_col].value_counts()

    if (counts < 2).any():
        raise ValueError(
            f"Stratification requires at least 2 samples per class: "
            f"{counts[counts < 2].to_dict()}"
        )

    # Stratified train/test split.
    train_df, test_df = train_test_split(
        df,
        train_size=train_size,
        stratify=df[stratify_col],
        random_state=random_state,
    )

    # Save datasets.
    output_dir.mkdir(parents=True, exist_ok=True)

    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    print("\nSplit completed successfully.")
    print(f"Total samples: {len(df)}")
    print(f"Training samples: {len(train_df)}")
    print(f"Test samples: {len(test_df)}")
    print(f"Classes: {df[stratify_col].nunique()}")

    print(f"\nTrain: {train_path}")
    print(f"Test:  {test_path}")

    return train_path, test_path


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Perform stratified train/test splitting."
    )

    parser.add_argument("--input-csv", type=Path, default=INPUT_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--train-size", type=float, default=TRAIN_SIZE)
    parser.add_argument("--stratify-col", default=STRATIFY_COL)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)

    args = parser.parse_args()

    split_dataset(
        input_csv=args.input_csv,
        output_dir=args.output_dir,
        train_size=args.train_size,
        stratify_col=args.stratify_col,
        random_state=args.random_state,
    )