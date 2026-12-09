import argparse
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder


def get_default_repo_root() -> Path:
    """Resolve repository root assuming this script lives two levels below root."""
    return Path(__file__).resolve().parents[2]


def fit_and_transform_labels(
    train_series: pd.Series,
    test_series: pd.Series,
    level_name: str,
) -> tuple[np.ndarray, np.ndarray, LabelEncoder]:
    """Fit LabelEncoder on training labels only and transform both train and test labels."""
    train_labels = train_series.fillna("UNKNOWN").astype(str).tolist()
    test_labels = test_series.fillna("UNKNOWN").astype(str).tolist()

    encoder = LabelEncoder()
    y_train = encoder.fit_transform(train_labels).astype(np.int64)

    known_classes = set(encoder.classes_)
    unseen_labels = sorted(set(test_labels) - known_classes)
    if unseen_labels:
        raise ValueError(
            f"Found unseen labels in test set for '{level_name}' not present in train set: {unseen_labels}"
        )

    y_test = encoder.transform(test_labels).astype(np.int64)
    return y_train, y_test, encoder


def run_featurization(
    train_input: Path,
    test_input: Path,
    output_root: Path,
    max_features: int = 5000,
    text_col: str = "content",
    level_1_col: str = "category_level_1",
    level_2_col: str = "category_level_2",
) -> Path:
    """Fit TF-IDF and label encoders on train set only, transform train/test, and save artifacts."""
    if not train_input.exists():
        raise FileNotFoundError(f"Train input file not found: {train_input}")
    if not test_input.exists():
        raise FileNotFoundError(f"Test input file not found: {test_input}")
    if max_features <= 0:
        raise ValueError(
            f"max_features must be a positive integer, got {max_features}."
        )

    print(f"Loading normalized train set from: {train_input}")
    print(f"Loading normalized test set from:  {test_input}")
    train_df = pd.read_csv(train_input)
    test_df = pd.read_csv(test_input)

    required_cols = [text_col, level_1_col, level_2_col]
    for col in required_cols:
        if col not in train_df.columns or col not in test_df.columns:
            raise ValueError(
                f"Required column '{col}' must be present in both train and test datasets."
            )

    train_texts = train_df[text_col].fillna("").astype(str).tolist()
    test_texts = test_df[text_col].fillna("").astype(str).tolist()

    # Fit TF-IDF exclusively on training texts to prevent any data leakage
    vectorizer = TfidfVectorizer(max_features=max_features)
    print(f"Fitting TfidfVectorizer (max_features={max_features}) on train set only...")
    x_train = vectorizer.fit_transform(train_texts)

    # Transform test set using the already-fitted vectorizer
    print("Transforming test set with fitted TfidfVectorizer...")
    x_test = vectorizer.transform(test_texts)

    # Fit label encoders on train labels only and transform both splits
    print(f"Encoding target labels '{level_1_col}' and '{level_2_col}'...")
    y_train_l1, y_test_l1, encoder_l1 = fit_and_transform_labels(
        train_df[level_1_col], test_df[level_1_col], level_1_col
    )
    y_train_l2, y_test_l2, encoder_l2 = fit_and_transform_labels(
        train_df[level_2_col], test_df[level_2_col], level_2_col
    )

    out_dir = output_root / f"TFIDF_{max_features}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save sparse feature matrices
    train_matrix_path = out_dir / "x_train.npz"
    test_matrix_path = out_dir / "x_test.npz"
    sparse.save_npz(train_matrix_path, x_train)
    sparse.save_npz(test_matrix_path, x_test)

    # Save encoded target arrays
    np.save(out_dir / "y_train_l1.npy", y_train_l1)
    np.save(out_dir / "y_test_l1.npy", y_test_l1)
    np.save(out_dir / "y_train_l2.npy", y_train_l2)
    np.save(out_dir / "y_test_l2.npy", y_test_l2)

    # Save fitted TF-IDF vectorizer and label encoders
    vectorizer_path = out_dir / "tfidf_vectorizer.pkl"
    with open(vectorizer_path, "wb") as f:
        pickle.dump(vectorizer, f)

    with open(out_dir / "label_encoder_level_1.pkl", "wb") as f:
        pickle.dump(encoder_l1, f)

    with open(out_dir / "label_encoder_level_2.pkl", "wb") as f:
        pickle.dump(encoder_l2, f)

    # Cast numpy indices to native Python int for JSON serialization
    serializable_vocab = {
        str(term): int(idx) for term, idx in vectorizer.vocabulary_.items()
    }
    vocab_path = out_dir / "vocabulary.json"
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(serializable_vocab, f, indent=2, sort_keys=True)

    # Save label mappings for quick inspection
    label_mappings = {
        level_1_col: {str(cls): int(i) for i, cls in enumerate(encoder_l1.classes_)},
        level_2_col: {str(cls): int(i) for i, cls in enumerate(encoder_l2.classes_)},
    }
    with open(out_dir / "label_mappings.json", "w", encoding="utf-8") as f:
        json.dump(label_mappings, f, indent=2)

    print(f"Saved train TF-IDF matrix {x_train.shape} to: {train_matrix_path}")
    print(f"Saved test TF-IDF matrix  {x_test.shape} to: {test_matrix_path}")
    print(f"Saved fitted vectorizer to: {vectorizer_path}")
    print(
        f"Saved vocabulary mapping ({len(serializable_vocab)} terms) to: {vocab_path}"
    )
    print(
        f"Encoded '{level_1_col}' ({len(encoder_l1.classes_)} classes) and "
        f"'{level_2_col}' ({len(encoder_l2.classes_)} classes) to: {out_dir}"
    )

    return out_dir


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for TF-IDF featurization and label encoding."""
    default_root = get_default_repo_root()
    default_norm = default_root / "data" / "interim" / "normalization"
    default_processed = default_root / "data" / "processed"

    parser = argparse.ArgumentParser(
        description="Compute TF-IDF features and encode level 1/2 labels fit on train set only."
    )
    parser.add_argument(
        "--train-input",
        type=Path,
        default=default_norm / "train.csv",
        help="Path to normalized train CSV.",
    )
    parser.add_argument(
        "--test-input",
        type=Path,
        default=default_norm / "test.csv",
        help="Path to normalized test CSV.",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=5000,
        help="Maximum number of TF-IDF features (default: 5000).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_processed,
        help="Base output directory where TFIDF_<max_features> folder will be created.",
    )
    parser.add_argument(
        "--text-col",
        type=str,
        default="content",
        help="Name of the text column to vectorize (default: 'content').",
    )
    parser.add_argument(
        "--level-1-col",
        type=str,
        default="category_level_1",
        help="Name of the level-1 category column (default: 'category_level_1').",
    )
    parser.add_argument(
        "--level-2-col",
        type=str,
        default="category_level_2",
        help="Name of the level-2 category column (default: 'category_level_2').",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_featurization(
        train_input=args.train_input,
        test_input=args.test_input,
        output_root=args.output_dir,
        max_features=args.max_features,
        text_col=args.text_col,
        level_1_col=args.level_1_col,
        level_2_col=args.level_2_col,
    )
