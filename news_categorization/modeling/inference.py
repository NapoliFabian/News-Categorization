import argparse
import html
import json
import pickle
import re
from pathlib import Path

import numpy as np
import yaml
from scipy.sparse import hstack


ROOT = Path(__file__).resolve().parents[2]

SUPPORTED_MODELS = {
    "logistic_regression",
    "random_forest",
    "knn",
}


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

def load_params() -> dict:
    params_path = ROOT / "params.yaml"

    with params_path.open(encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def resolve_path(path: str) -> Path:
    path = Path(path)

    if not path.is_absolute():
        path = ROOT / path

    return path


# --------------------------------------------------
# NORMALIZATION
# --------------------------------------------------

def normalize_text(text: str) -> str:
    """
    Apply the same normalization used during training.

    - Lowercase
    - HTML unescape
    - HTML tag removal
    - URL removal
    - Special character removal
    - Whitespace normalization

    Numbers are preserved.
    No stopword removal.
    No lemmatization.
    """

    text = html.unescape(str(text or ""))

    # Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # Remove URLs
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    # Lowercase
    text = text.lower()

    # Remove punctuation and special characters
    text = re.sub(r"[^a-z0-9\s]", " ", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


# --------------------------------------------------
# ARTIFACT LOADING
# --------------------------------------------------

def load_model(model_type: str, params: dict):
    models_dir = resolve_path(
        params.get("paths", {}).get("models", "models")
    )

    model_path = models_dir / f"{model_type}.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    with model_path.open("rb") as file:
        return pickle.load(file)


def load_vectorizers(params: dict):
    paths = params.get("paths", {})

    title_path = resolve_path(
        paths["title_vectorizer"]
    )

    content_path = resolve_path(
        paths["content_vectorizer"]
    )

    with title_path.open("rb") as file:
        title_vectorizer = pickle.load(file)

    with content_path.open("rb") as file:
        content_vectorizer = pickle.load(file)

    return title_vectorizer, content_vectorizer


def load_label_mappings(params: dict) -> dict:
    mapping_path = resolve_path(
        params["paths"]["label_mappings"]
    )

    with mapping_path.open(encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# LABEL DECODING
# --------------------------------------------------

def decode_prediction(prediction, mappings: dict):
    """
    Convert encoded predictions into original category labels.
    """

    level_1_id = int(prediction[0])
    level_2_id = int(prediction[1])

    mapping_l1 = mappings["category_level_1"]
    mapping_l2 = mappings["category_level_2"]

    id_to_label_l1 = {
        int(value): label
        for label, value in mapping_l1.items()
    }

    id_to_label_l2 = {
        int(value): label
        for label, value in mapping_l2.items()
    }

    try:
        label_l1 = id_to_label_l1[level_1_id]
        label_l2 = id_to_label_l2[level_2_id]

    except KeyError as error:
        raise ValueError(
            f"Unknown encoded class: {error}"
        ) from error

    return label_l1, label_l2


# --------------------------------------------------
# INFERENCE
# --------------------------------------------------

def predict_text(
    title: str,
    content: str,
    model_type: str
) -> tuple[str, str]:

    if model_type not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model: {model_type}. "
            f"Choose one of: {sorted(SUPPORTED_MODELS)}"
        )

    params = load_params()

    # Load artifacts
    model = load_model(model_type, params)

    title_vectorizer, content_vectorizer = load_vectorizers(
        params
    )

    mappings = load_label_mappings(params)

    # Normalize input fields
    title = normalize_text(title)
    content = normalize_text(content)

    # Transform title and content independently
    title_features = title_vectorizer.transform([title])
    content_features = content_vectorizer.transform([content])

    # Concatenate features in the same order used during training
    model_input = hstack(
        [title_features, content_features],
        format="csr"
    )

    # Predict both hierarchical levels
    prediction = np.asarray(
        model.predict(model_input)
    )[0]

    # Decode original category labels
    return decode_prediction(
        prediction,
        mappings
    )


# --------------------------------------------------
# CLI
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="News hierarchical classification inference"
    )

    parser.add_argument(
        "--model-type",
        required=True,
        choices=sorted(SUPPORTED_MODELS)
    )

    parser.add_argument(
        "--title",
        default="",
        help="News article title"
    )

    parser.add_argument(
        "--content",
        default=None,
        help="News article content"
    )

    # Backward compatibility: --text is interpreted as content.
    parser.add_argument(
        "--text",
        default=None,
        help=argparse.SUPPRESS
    )

    args = parser.parse_args()

    content = args.content if args.content is not None else args.text

    if content is None:
        parser.error("Provide either --content or --text.")

    level_1, level_2 = predict_text(
        title=args.title,
        content=content,
        model_type=args.model_type
    )

    print("\n" + "=" * 50)
    print("NEWS CLASSIFICATION")
    print("=" * 50)

    print(f"Title: {args.title}")
    print(f"\nCategory level 1: {level_1}")
    print(f"Category level 2: {level_2}")

    print("=" * 50)


if __name__ == "__main__":
    main()