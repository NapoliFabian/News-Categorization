import argparse
from pathlib import Path
import re

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
import pandas as pd


def get_default_repo_root() -> Path:
    """Resolve repository root assuming this script lives two levels below root."""
    return Path(__file__).resolve().parents[2]


def ensure_nltk_resources(lemmatizer_type: str) -> None:
    """Download required NLTK datasets if they are not already available."""
    nltk.download("stopwords", quiet=True)
    if lemmatizer_type == "wordnet":
        for resource in [
            "averaged_perceptron_tagger",
            "averaged_perceptron_tagger_eng",
            "wordnet",
            "omw-1.4",
        ]:
            nltk.download(resource, quiet=True)


def get_wordnet_pos(treebank_tag: str) -> str:
    """Map Penn Treebank POS tags to WordNet POS tags."""
    if treebank_tag.startswith("J"):
        return wordnet.ADJ
    if treebank_tag.startswith("V"):
        return wordnet.VERB
    if treebank_tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def normalize_text(
    text: str,
    stop_words: set[str],
    lemmatizer_type: str = "wordnet",
    lemmatizer: WordNetLemmatizer | None = None,
) -> str:
    """Clean special characters, collapse whitespace, remove stopwords, and optionally lemmatize."""
    if not isinstance(text, str):
        text = "" if pd.isna(text) else str(text)

    # Remove special characters/digits and normalize whitespace
    cleaned = re.sub(r"[^a-zA-Z\s]", " ", text.lower())
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    tokens = [tok for tok in cleaned.split() if len(tok) >= 2 and tok not in stop_words]

    if lemmatizer_type == "none":
        return " ".join(tokens)

    if lemmatizer_type == "wordnet":
        if lemmatizer is None:
            raise ValueError(
                "WordNetLemmatizer instance is required when lemmatizer_type='wordnet'."
            )
        pos_tags = nltk.pos_tag(tokens)
        lemmas = [
            lemmatizer.lemmatize(tok, get_wordnet_pos(tag)) for tok, tag in pos_tags
        ]
        return " ".join(lemmas)

    raise ValueError(
        f"Unsupported lemmatizer type: '{lemmatizer_type}'. Choose from 'none', 'wordnet'."
    )


def normalize_dataset(
    df: pd.DataFrame,
    text_col: str,
    stop_words: set[str],
    lemmatizer_type: str,
    lemmatizer: WordNetLemmatizer | None,
) -> pd.DataFrame:
    """Normalize the target text column on a dataset DataFrame."""
    if text_col not in df.columns:
        raise ValueError(
            f"Column '{text_col}' not found in dataset. Available columns: {list(df.columns)}"
        )

    out_df = df.copy()
    out_df[text_col] = out_df[text_col].apply(
        lambda val: normalize_text(
            text=val,
            stop_words=stop_words,
            lemmatizer_type=lemmatizer_type,
            lemmatizer=lemmatizer,
        )
    )
    return out_df


def run_normalization(
    train_input: Path,
    test_input: Path,
    output_dir: Path,
    lemmatizer_type: str = "wordnet",
    text_col: str = "content",
) -> tuple[Path, Path]:
    """Load train and test CSVs, normalize text, and save outputs to output_dir."""
    if not train_input.exists():
        raise FileNotFoundError(f"Train input CSV not found: {train_input}")
    if not test_input.exists():
        raise FileNotFoundError(f"Test input CSV not found: {test_input}")

    ensure_nltk_resources(lemmatizer_type)
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer() if lemmatizer_type == "wordnet" else None

    print(f"Loading train set from: {train_input}")
    print(f"Loading test set from:  {test_input}")
    train_df = pd.read_csv(train_input)
    test_df = pd.read_csv(test_input)

    print(
        f"Normalizing text with lemmatizer='{lemmatizer_type}' on column '{text_col}'..."
    )
    norm_train_df = normalize_dataset(
        train_df, text_col, stop_words, lemmatizer_type, lemmatizer
    )
    norm_test_df = normalize_dataset(
        test_df, text_col, stop_words, lemmatizer_type, lemmatizer
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    train_out = output_dir / "train.csv"
    test_out = output_dir / "test.csv"

    norm_train_df.to_csv(train_out, index=False)
    norm_test_df.to_csv(test_out, index=False)

    print(f"Saved normalized train set ({len(norm_train_df)} rows) to: {train_out}")
    print(f"Saved normalized test set  ({len(norm_test_df)} rows) to: {test_out}")
    return train_out, test_out


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for text normalization."""
    default_root = get_default_repo_root()
    default_interim = default_root / "data" / "interim"

    parser = argparse.ArgumentParser(
        description="Normalize train and test news datasets (cleaning, stopwords, optional lemmatization)."
    )
    parser.add_argument(
        "--train-input",
        type=Path,
        default=default_interim / "train.csv",
        help="Path to input train.csv from split.py.",
    )
    parser.add_argument(
        "--test-input",
        type=Path,
        default=default_interim / "test.csv",
        help="Path to input test.csv from split.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_interim / "normalization",
        help="Directory where normalized train.csv and test.csv will be saved.",
    )
    parser.add_argument(
        "--lemmatizer",
        type=str,
        choices=["none", "wordnet"],
        default="wordnet",
        help="Lemmatization mode: 'none' (no lemmatization) or 'wordnet' (NLTK WordNet with POS tagging).",
    )
    parser.add_argument(
        "--text-col",
        type=str,
        default="content",
        help="Name of the text column to normalize (default: 'content').",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_normalization(
        train_input=args.train_input,
        test_input=args.test_input,
        output_dir=args.output_dir,
        lemmatizer_type=args.lemmatizer,
        text_col=args.text_col,
    )
