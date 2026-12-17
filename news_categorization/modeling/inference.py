import argparse
import html
import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.sparse import hstack


ROOT = Path(__file__).resolve().parents[2]

SUPPORTED_MODELS = {
    "logistic_regression",
    "random_forest",
    "knn",
    "bert_uncased",
}


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

def load_params(params_file=ROOT / "params.yaml"):
    with Path(params_file).open(encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def resolve_path(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def get_models_dir(params):
    return resolve_path(
        params.get("paths", {}).get("models", "models")
    )


def get_bert_dir(params):
    paths = params.get("paths", {})
    bert_cfg = params.get("training", {}).get("bert", {})

    configured_path = (
        bert_cfg.get("model_dir")
        or bert_cfg.get("artifact_dir")
        or paths.get("bert_model")
    )

    if configured_path:
        return resolve_path(configured_path)

    models_dir = get_models_dir(params)

    candidates = [
        models_dir / "bert_uncased",
        models_dir / "bert-uncased",
    ]

    return next(
        (path for path in candidates if path.is_dir()),
        candidates[0],
    )


# --------------------------------------------------
# NORMALIZATION
# --------------------------------------------------

def normalize_text(text: str) -> str:
    text = html.unescape(str(text or ""))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# --------------------------------------------------
# ARTIFACT LOADING
# --------------------------------------------------

def load_model(model_type: str, params: dict):
    models_dir = get_models_dir(params)
    model_path = models_dir / f"{model_type}.pkl"

    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    with model_path.open("rb") as file:
        model = pickle.load(file)

    bert_dir = None

    if model_type == "bert_uncased":
        bert_dir = get_bert_dir(params)

        # Use the artifact directory defined in params.yaml.
        if hasattr(model, "artifact_dir"):
            model.artifact_dir = bert_dir

    return model, bert_dir


def load_vectorizers(params: dict):
    paths = params.get("paths", {})

    vectorizers_dir = resolve_path(
        paths.get("vectorizers", "models/vectorizers")
    )

    title_path = resolve_path(
        paths.get(
            "title_vectorizer",
            vectorizers_dir / "title_tfidf.pkl",
        )
    )

    content_path = resolve_path(
        paths.get(
            "content_vectorizer",
            vectorizers_dir / "content_tfidf.pkl",
        )
    )

    for path in (title_path, content_path):
        if not path.is_file():
            raise FileNotFoundError(f"Vectorizer not found: {path}")

    with title_path.open("rb") as file:
        title_vectorizer = pickle.load(file)

    with content_path.open("rb") as file:
        content_vectorizer = pickle.load(file)

    return title_vectorizer, content_vectorizer


def load_label_mappings(
    params: dict,
    model_type: str | None = None,
    bert_dir: Path | None = None,
):
    models_dir = get_models_dir(params)

    mapping_path = resolve_path(
        params.get("paths", {}).get(
            "label_mappings",
            models_dir / "label_mappings.json"
        )
    )

    if not mapping_path.is_file():
        raise FileNotFoundError(
            f"Label mappings not found: {mapping_path}"
        )

    with mapping_path.open("r", encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# LABEL DECODING
# --------------------------------------------------

def decode_prediction(prediction, mappings: dict):
    prediction = np.asarray(prediction).reshape(-1)

    if len(prediction) != 2:
        raise ValueError(
            f"Expected two predictions, received: {prediction}"
        )

    level_1_id = int(prediction[0])
    level_2_id = int(prediction[1])

    mapping_l1 = {
        int(value): label
        for label, value in mappings["category_level_1"].items()
    }

    mapping_l2 = {
        int(value): label
        for label, value in mappings["category_level_2"].items()
    }

    try:
        return mapping_l1[level_1_id], mapping_l2[level_2_id]

    except KeyError as error:
        raise ValueError(
            f"Unknown encoded class: {error}"
        ) from error


# --------------------------------------------------
# INFERENCE
# --------------------------------------------------

def predict_text(
    title: str,
    content: str,
    model_type: str,
    params: dict | None = None,
) -> tuple[str, str]:

    if model_type not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model: {model_type}. "
            f"Choose one of: {sorted(SUPPORTED_MODELS)}"
        )

    params = params or load_params()

    model, bert_dir = load_model(model_type, params)

    # Normalize input fields.
    title = normalize_text(title)
    content = normalize_text(content)

    # BERT receives the original text fields as a DataFrame.
    if model_type == "bert_uncased":
        model_input = pd.DataFrame({
            "title": [title],
            "content": [content],
        })

    # Classical models receive TF-IDF features.
    else:
        title_vectorizer, content_vectorizer = load_vectorizers(params)

        title_features = title_vectorizer.transform([title])
        content_features = content_vectorizer.transform([content])

        model_input = hstack(
            [title_features, content_features],
            format="csr",
        )

    prediction = np.asarray(model.predict(model_input))[0]

    mappings = load_label_mappings(
        params,
        model_type,
        bert_dir,
    )

    return decode_prediction(prediction, mappings)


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
        choices=sorted(SUPPORTED_MODELS),
    )

    parser.add_argument(
        "--title",
        default="",
        help="News article title",
    )

    parser.add_argument(
        "--content",
        default=None,
        help="News article content",
    )

    parser.add_argument(
        "--text",
        default=None,
        help=argparse.SUPPRESS,
    )

    parser.add_argument(
        "--params-file",
        default=ROOT / "params.yaml",
        help="Path to params.yaml",
    )

    args = parser.parse_args()

    content = args.content if args.content is not None else args.text

    if content is None:
        parser.error("Provide either --content or --text.")

    params = load_params(args.params_file)

    level_1, level_2 = predict_text(
        title=args.title,
        content=content,
        model_type=args.model_type,
        params=params,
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