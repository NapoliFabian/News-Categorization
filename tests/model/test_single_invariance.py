"""Behavioral tests on one news article with controlled text perturbations."""

import importlib.util
import json
import os
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml


# Expected location: <repo>/tests/model/test_single_article_behavior.py
REPO_ROOT = Path(__file__).resolve().parents[2]
INFERENCE_PATHS = (
    REPO_ROOT / "news_categorization/models/inference.py",
    REPO_ROOT / "news_categorization/modeling/inference.py",
    REPO_ROOT / "tests/model/inference.py",
)


def import_inference():
    for path in INFERENCE_PATHS:
        if path.is_file():
            spec = importlib.util.spec_from_file_location("project_inference", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    raise FileNotFoundError("inference.py not found in:\n" + "\n".join(map(str, INFERENCE_PATHS)))


inference = import_inference()
ROOT = inference.ROOT
MODELS_DIR = inference.MODELS_DIR
FEATURES_DIR = inference.FEATURES_DIR

# One or multiple models can be selected from the terminal.
_raw_models = os.getenv("MODEL_TYPES", os.getenv("MODEL_TYPE", "logistic_regression"))
MODEL_TYPES = tuple(
    inference.ALIASES.get(name.strip().lower(), name.strip().lower())
    for name in _raw_models.split(",") if name.strip()
) or ("logistic_regression",)

# English translation of the Italian article supplied in the conversation.
ARTICLE = """Thuram injury: Inter will not issue a statement after the medical tests.
The tests the striker underwent after suffering a muscle problem in the
Champions League revealed nothing concerning. However, the Frenchman will
need to be managed carefully, and the coach will assess his availability
for the upcoming matches. Meanwhile, Pio Esposito is preparing for the
match against Torino."""

# Applied to the normalized tokens, not to the original surface forms.
SYNONYMS = {
    "striker": "forward",
    "reveal": "show",
    "revealed": "show",
    "concern": "worry",
    "concerning": "worrying",
    "assess": "evaluate",
    "upcoming": "forthcoming",
}
SWAPS = (
    (("injury",), ("statement",)),
    (("striker",), ("coach",)),
    (("reveal", "revealed"), ("prepare", "preparing")),
)
TRANSFORMATIONS = ("manual_synonyms", "multiple_word_swaps")
STRICT_WORD_SWAP = os.getenv("STRICT_WORD_SWAP", "0").lower() in {"1", "true", "yes"}


def normalize_article():
    article_file = os.getenv("BEHAVIOR_ARTICLE_FILE")
    text = ARTICLE if not article_file else Path(article_file).read_text(encoding="utf-8")
    params_path = ROOT / "params.yaml"
    params = yaml.safe_load(params_path.read_text(encoding="utf-8")) if params_path.exists() else {}
    lemmatizer = (params or {}).get("normalization", {}).get("lemmatizer", "wordnet")
    normalized = inference.normalize(text, lemmatizer)
    if not normalized:
        pytest.fail("The article is empty after normalization")
    return normalized


def make_synonym_variant(text):
    tokens = text.split()
    changed = 0
    for i, token in enumerate(tokens):
        if token in SYNONYMS:
            tokens[i] = SYNONYMS[token]
            changed += 1
    if not changed:
        pytest.fail("No configured synonym was found in the normalized article")
    return " ".join(tokens), changed


def make_swap_variant(text):
    tokens = text.split()
    used = set()

    def position(options):
        for word in options:
            if word in tokens and tokens.index(word) not in used:
                return tokens.index(word)
        pytest.fail(f"Cannot find an unused word from {options} in the normalized article")

    for left_options, right_options in SWAPS:
        left, right = position(left_options), position(right_options)
        tokens[left], tokens[right] = tokens[right], tokens[left]
        used.update((left, right))
    return " ".join(tokens), len(SWAPS)


@lru_cache(maxsize=None)
def load_predictor(model_type):
    model_path = MODELS_DIR / f"{model_type}.pkl"
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")
    with model_path.open("rb") as f:
        model = pickle.load(f)

    if model_type in inference.CLASSICAL:
        paths = {
            "vectorizer": FEATURES_DIR / "tfidf_vectorizer.pkl",
            "level_1": FEATURES_DIR / "label_encoder_level_1.pkl",
            "level_2": FEATURES_DIR / "label_encoder_level_2.pkl",
        }
        artifacts = {}
        for name, path in paths.items():
            with path.open("rb") as f:
                artifacts[name] = pickle.load(f)

        def predict(text):
            output = np.asarray(model.predict(artifacts["vectorizer"].transform([text])))
            ids = output[0].astype(int)
            return (
                str(artifacts["level_1"].inverse_transform([ids[0]])[0]),
                str(artifacts["level_2"].inverse_transform([ids[1]])[0]),
            )
        return predict

    if model_type in inference.TEXT_MODELS:
        mapping_path = MODELS_DIR / model_type / "label_mappings.json"
        mappings = json.loads(mapping_path.read_text(encoding="utf-8"))
        id_to_label = {
            key: {int(value): label for label, value in mappings[key].items()}
            for key in ("category_level_1", "category_level_2")
        }

        def predict(text):
            output = np.asarray(model.predict(pd.DataFrame({"content": [text]})))
            ids = output[0].astype(int)
            return (
                id_to_label["category_level_1"][int(ids[0])],
                id_to_label["category_level_2"][int(ids[1])],
            )
        return predict

    raise ValueError(f"Unsupported model type: {model_type}")


@pytest.fixture(scope="session")
def article_and_variants():
    original = normalize_article()
    synonym_text, synonym_count = make_synonym_variant(original)
    swap_text, swap_count = make_swap_variant(original)
    return original, {
        "manual_synonyms": (synonym_text, synonym_count),
        "multiple_word_swaps": (swap_text, swap_count),
    }


@pytest.mark.parametrize("model_type", MODEL_TYPES, ids=MODEL_TYPES)
@pytest.mark.parametrize("transformation", TRANSFORMATIONS)
def test_single_article_behavior(model_type, transformation, article_and_variants):
    original_text, variants = article_and_variants
    transformed_text, changes = variants[transformation]
    predict = load_predictor(model_type)

    original_prediction = predict(original_text)
    transformed_prediction = predict(transformed_text)
    same_level_1 = original_prediction[0] == transformed_prediction[0]
    same_level_2 = original_prediction[1] == transformed_prediction[1]

    print(f"\nModel: {model_type} | Transformation: {transformation} | Changes: {changes}")
    print(f"Original prediction:    {original_prediction}")
    print(f"Transformed prediction: {transformed_prediction}")
    print(
        f"Consistency: level_1={same_level_1}, level_2={same_level_2}, "
        f"both={same_level_1 and same_level_2}"
    )

    assert len(original_prediction) == len(transformed_prediction) == 2

    # Synonym replacement is the invariance check: both labels should stay the same.
    if transformation == "manual_synonyms":
        assert same_level_1 and same_level_2, (
            "Prediction changed after manual synonym replacement: "
            f"{original_prediction} -> {transformed_prediction}"
        )

    # Word swaps are a stress test because they can change meaning. Enforce
    # stability only when explicitly requested from the terminal.
    if transformation == "multiple_word_swaps" and STRICT_WORD_SWAP:
        assert same_level_1 and same_level_2, (
            "Prediction changed after word-order swaps: "
            f"{original_prediction} -> {transformed_prediction}"
        )
