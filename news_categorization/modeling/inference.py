import argparse
import json
import pickle
import re
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
import yaml
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"


def _load_params() -> dict:
    """Load pipeline parameters from params.yaml if present."""
    params_path = ROOT / "params.yaml"
    if not params_path.exists():
        return {}
    return yaml.safe_load(params_path.read_text(encoding="utf-8")) or {}


def _infer_expected_features(model) -> int | None:
    """Extract expected input feature count directly from a fitted sklearn model."""
    if hasattr(model, "n_features_in_"):
        return int(model.n_features_in_)
    if hasattr(model, "estimators_") and len(model.estimators_) > 0:
        first_est = model.estimators_[0]
        if hasattr(first_est, "n_features_in_"):
            return int(first_est.n_features_in_)
    return None


def get_features_dir(model=None) -> Path:
    """Resolve the active TF-IDF artifacts directory from params.yaml or the loaded model."""
    params = _load_params()
    max_features = params.get("featurization", {}).get("tfidf_max_features")

    if max_features is None and model is not None:
        max_features = _infer_expected_features(model)

    if max_features is None:
        max_features = 5000

    return ROOT / "data" / "processed" / f"TFIDF_{max_features}"


FEATURES_DIR = get_features_dir()

ALIASES = {
    "lr": "logistic_regression",
    "logreg": "logistic_regression",
    "rf": "random_forest",
    "bert_uncased": "bert",
    "bert_base": "bert",
    "bert-base-uncased": "bert",
}
CLASSICAL = {"logistic_regression", "random_forest", "knn"}
TEXT_MODELS = {"bert"}


def normalize(text: str, lemmatizer_type: str) -> str:
    """Apply the same normalization used by the training pipeline."""
    nltk.download("stopwords", quiet=True)
    words = re.sub(r"[^a-zA-Z\s]", " ", str(text).lower())
    words = re.sub(r"\s+", " ", words).strip()
    stop_words = set(stopwords.words("english"))
    tokens = [w for w in words.split() if len(w) >= 2 and w not in stop_words]

    if lemmatizer_type == "wordnet":
        for resource in ("averaged_perceptron_tagger", "averaged_perceptron_tagger_eng", "wordnet", "omw-1.4"):
            nltk.download(resource, quiet=True)
        lemmatizer = WordNetLemmatizer()
        pos_map = {"J": wordnet.ADJ, "V": wordnet.VERB, "R": wordnet.ADV}
        tokens = [
            lemmatizer.lemmatize(token, pos_map.get(tag[0], wordnet.NOUN))
            for token, tag in nltk.pos_tag(tokens)
        ]
    elif lemmatizer_type != "none":
        raise ValueError("lemmatizer must be 'wordnet' or 'none'")

    return " ".join(tokens)


def predict_text(text: str, model_type: str) -> tuple[str, str]:
    """Predict category level 1 and 2 for a single raw article."""

    model_type = ALIASES.get(model_type.lower(), model_type.lower())

    if model_type not in CLASSICAL | TEXT_MODELS | {"lstm"}:
        raise ValueError(f"Unsupported model: {model_type}")

    # --------------------------------------------------
    # CLASSICAL MODELS
    # --------------------------------------------------
    if model_type in CLASSICAL:

        model_path = MODELS_DIR / f"{model_type}.pkl"

        with model_path.open("rb") as file:
            model = pickle.load(file)

        features_dir = get_features_dir(model)

        with (features_dir / "tfidf_vectorizer.pkl").open("rb") as file:
            vectorizer = pickle.load(file)

        with (features_dir / "label_encoder_level_1.pkl").open("rb") as file:
            encoder_l1 = pickle.load(file)

        with (features_dir / "label_encoder_level_2.pkl").open("rb") as file:
            encoder_l2 = pickle.load(file)

        params = _load_params()
        lemmatizer = params.get("normalization", {}).get(
            "lemmatizer", "wordnet"
        )

        model_input = vectorizer.transform(
            [normalize(text, lemmatizer)]
        )

        prediction = np.asarray(model.predict(model_input))[0].astype(int)

        return (
            str(encoder_l1.inverse_transform([prediction[0]])[0]),
            str(encoder_l2.inverse_transform([prediction[1]])[0]),
        )

    # --------------------------------------------------
    # TEXT MODELS (BERT)
    # --------------------------------------------------

    artifact_dirs = {
        "bert": "bert_uncased",
    }

    artifact_dir = MODELS_DIR / artifact_dirs[model_type]
    model_path = MODELS_DIR / f"{artifact_dirs[model_type]}.pkl"

    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    with model_path.open("rb") as file:
        model = pickle.load(file)

    model_input = pd.DataFrame({"content": [text]})

    prediction = np.asarray(model.predict(model_input))[0].astype(int)

    mapping_path = artifact_dir / "label_mappings.json"

    with mapping_path.open(encoding="utf-8") as file:
        mappings = json.load(file)

    labels = []

    for key, class_id in zip(
        ("category_level_1", "category_level_2"),
        prediction
    ):
        id_to_label = {
            int(value): label
            for label, value in mappings[key].items()
        }

        labels.append(id_to_label[int(class_id)])

    return labels[0], labels[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="News category inference")
    parser.add_argument("--model-type", required=True, help="logistic_regression, random_forest, knn, bert or lstm")
    parser.add_argument("--text", required=True, help="Raw news article to classify")
    args = parser.parse_args()

    level_1, level_2 = predict_text(args.text, args.model_type)
    print(f"Category level 1: {level_1}")
    print(f"Category level 2: {level_2}")


if __name__ == "__main__":
    main()