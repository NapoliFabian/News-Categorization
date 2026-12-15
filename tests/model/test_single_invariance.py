"""Behavioral tests on one news article with controlled perturbations."""

import importlib.util
import os
import re
from pathlib import Path

import pytest


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]
INFERENCE_PATH = REPO_ROOT / "news_categorization/modeling/inference.py"

spec = importlib.util.spec_from_file_location("project_inference", INFERENCE_PATH)
inference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inference)

SUPPORTED_MODELS = inference.SUPPORTED_MODELS

MODEL_TYPES = tuple(dict.fromkeys(
    x.strip().lower()
    for x in os.getenv(
        "MODEL_TYPES", os.getenv("MODEL_TYPE", "logistic_regression")
    ).split(",")
    if x.strip()
))

if set(MODEL_TYPES) - SUPPORTED_MODELS:
    raise ValueError(f"Unsupported models: {set(MODEL_TYPES) - SUPPORTED_MODELS}")

STRICT_WORD_SWAP = os.getenv("STRICT_WORD_SWAP", "0").lower() in {
    "1", "true", "yes"
}


# --------------------------------------------------
# ARTICLE
# --------------------------------------------------

ARTICLE_TITLE = "Thuram injury"

ARTICLE_CONTENT = (
    "Inter will not issue a statement after the medical tests. "
    "The tests the striker underwent after suffering a muscle problem "
    "in the Champions League revealed nothing concerning. However, "
    "the Frenchman will need to be managed carefully, and the coach "
    "will assess his availability for the upcoming matches. Meanwhile, "
    "Pio Esposito is preparing for the match against Torino."
)

SYNONYMS = {
    "striker": "forward",
    "revealed": "showed",
    "concerning": "worrying",
    "assess": "evaluate",
    "upcoming": "forthcoming",
}

SWAPS = {
    "injury": "statement",
    "statement": "injury",
    "striker": "coach",
    "coach": "striker",
    "revealed": "preparing",
    "preparing": "revealed",
}

TRANSFORMATIONS = ("manual_synonyms", "multiple_word_swaps")


# --------------------------------------------------
# TRANSFORMATIONS
# --------------------------------------------------

def transform(title, content, replacements):
    pattern = re.compile(
        r"\b(" + "|".join(map(re.escape, replacements)) + r")\b",
        re.IGNORECASE,
    )

    def replace(match):
        word = match.group().lower()
        replacement = replacements[word]
        return replacement.capitalize() if match.group()[0].isupper() else replacement

    title, n1 = pattern.subn(replace, title)
    content, n2 = pattern.subn(replace, content)

    return title, content, n1 + n2


@pytest.fixture(scope="session")
def article_and_variants():
    title, content = ARTICLE_TITLE, ARTICLE_CONTENT

    article_file = os.getenv("BEHAVIOR_ARTICLE_FILE")
    if article_file:
        lines = Path(article_file).read_text(encoding="utf-8").strip().splitlines()
        title = lines[0].strip()
        content = " ".join(line.strip() for line in lines[1:])

    return (title, content), {
        "manual_synonyms": transform(title, content, SYNONYMS),
        "multiple_word_swaps": transform(title, content, SWAPS),
    }


# --------------------------------------------------
# TEST
# --------------------------------------------------

@pytest.mark.parametrize("model_type", MODEL_TYPES, ids=MODEL_TYPES)
@pytest.mark.parametrize("transformation", TRANSFORMATIONS)
def test_single_article_behavior(model_type, transformation, article_and_variants):
    (title, content), variants = article_and_variants

    new_title, new_content, changes = variants[transformation]

    assert changes > 0, f"No words changed for {transformation}"

    original = inference.predict_text(
        title=title, content=content, model_type=model_type
    )
    transformed = inference.predict_text(
        title=new_title, content=new_content, model_type=model_type
    )

    same_l1 = original[0] == transformed[0]
    same_l2 = original[1] == transformed[1]

    print(
        f"\nModel: {model_type} | Transformation: {transformation}"
        f" | Changes: {changes}"
    )
    print(f"Original: {original} | Transformed: {transformed}")
    print(f"Consistency: L1={same_l1}, L2={same_l2}")

    if transformation == "manual_synonyms" or STRICT_WORD_SWAP:
        assert same_l1 and same_l2, (
            f"Prediction changed: {original} -> {transformed}"
        )