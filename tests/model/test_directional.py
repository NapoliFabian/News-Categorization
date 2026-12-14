"""Simple directional test: compare predictions for sports, politics and technology articles."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest


# Expected location: <repo>/tests/model/test_directional_expectation.py
REPO_ROOT = Path(__file__).resolve().parents[2]

INFERENCE_PATHS = (
    REPO_ROOT / "news_categorization/models/inference.py",
    REPO_ROOT / "news_categorization/modeling/inference.py",
    REPO_ROOT / "tests/model/inference.py",
)


def load_inference():
    for path in INFERENCE_PATHS:
        if path.is_file():
            spec = importlib.util.spec_from_file_location("project_inference", path)

            if spec is not None and spec.loader is not None:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return module

    raise FileNotFoundError(
        "Could not find inference.py. Checked:\n"
        + "\n".join(map(str, INFERENCE_PATHS))
    )


inference = load_inference()


# By default, use the available classical models.
# Select one with MODEL_TYPE or several with MODEL_TYPES.
requested_models = os.getenv(
    "MODEL_TYPES",
    os.getenv("MODEL_TYPE", "")
).strip()

if requested_models:
    MODEL_TYPES = tuple(
        dict.fromkeys(
            inference.ALIASES.get(name.strip().lower(), name.strip().lower())
            for name in requested_models.split(",")
            if name.strip()
        )
    )
else:
    MODEL_TYPES = tuple(
        model_name
        for model_name in sorted(inference.CLASSICAL)
        if (inference.MODELS_DIR / f"{model_name}.pkl").is_file()
    )


if not MODEL_TYPES:
    raise RuntimeError(
        "No classical model found. Check models/*.pkl or set MODEL_TYPE."
    )


unsupported = set(MODEL_TYPES) - set(inference.CLASSICAL)

if unsupported:
    raise ValueError(
        "This simple test currently supports classical models only: "
        + ", ".join(sorted(unsupported))
    )


# --------------------------------------------------
# ARTICLES
# --------------------------------------------------

# Original sports article.
SPORTS_ARTICLE = """Thuram injury: Inter will not issue a statement after the medical tests.
The tests the striker underwent after suffering a muscle problem in the
Champions League revealed nothing concerning. However, the Frenchman will
need to be managed carefully, and the coach will assess his availability
for the upcoming matches. Meanwhile, Pio Esposito is preparing for the
match against Torino."""


# Political article.
POLITICS_ARTICLE = """Government inquiry: The ministry will not issue a statement
after the parliamentary review. The committee examined concerns about a
public spending measure and found no evidence of wrongdoing. The minister
will be questioned, and the prime minister will present the government's
position before the next parliamentary session. Meanwhile, the opposition
is preparing for the debate on the national budget."""


# Technology article.
TECHNOLOGY_ARTICLE = """Cybersecurity update: A software team has released a security
patch for a widely used operating system after researchers identified a
serious vulnerability. The update fixes a flaw that could allow malicious
programs to access sensitive files and execute unauthorized commands.
Users are advised to install the latest version of the software to protect
their devices and keep their systems secure."""


# The sports article is compared against each different topic.
CHANGED_ARTICLES = {
    "politics": POLITICS_ARTICLE,
    "technology": TECHNOLOGY_ARTICLE,
}


# --------------------------------------------------
# TEST
# --------------------------------------------------

@pytest.mark.parametrize("model_type", MODEL_TYPES, ids=MODEL_TYPES)
def test_directional_expectation(model_type):
    """Check whether changing the article topic also changes its prediction."""

    sports_prediction = inference.predict_text(
        SPORTS_ARTICLE,
        model_type
    )

    predictions_changed = {}

    print(f"\nModel: {model_type}")
    print(
        f"Sports article: "
        f"Level 1={sports_prediction[0]} | Level 2={sports_prediction[1]}"
    )

    for topic, article in CHANGED_ARTICLES.items():

        changed_prediction = inference.predict_text(
            article,
            model_type
        )

        level_1_changed = (
            sports_prediction[0] != changed_prediction[0]
        )

        level_2_changed = (
            sports_prediction[1] != changed_prediction[1]
        )

        prediction_changed = level_1_changed or level_2_changed

        predictions_changed[topic] = prediction_changed

        print(
            f"{topic.capitalize()} article: "
            f"Level 1={changed_prediction[0]} | "
            f"Level 2={changed_prediction[1]}"
        )

        print(
            f"Prediction changed: "
            f"{'YES' if prediction_changed else 'NO'}"
        )

    # Both rewritten articles should produce a different prediction
    # compared with the original sports article.
    failed_topics = [
        topic
        for topic, changed in predictions_changed.items()
        if not changed
    ]

    assert not failed_topics, (
        f"{model_type}: prediction did not change for the following topics: "
        + ", ".join(failed_topics)
    )