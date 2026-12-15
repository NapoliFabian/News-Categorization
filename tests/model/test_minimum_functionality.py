
"""Minimum Functionality Test (MFT) for news category level 1."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest


# --------------------------------------------------
# INFERENCE LOADING
# --------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]

INFERENCE_PATHS = (
    REPO_ROOT / "news_categorization/modeling/inference.py",
    REPO_ROOT / "news_categorization/models/inference.py",
    REPO_ROOT / "tests/model/inference.py",
)


def load_inference():
    for path in INFERENCE_PATHS:
        if path.is_file():
            spec = importlib.util.spec_from_file_location(
                "project_inference", path
            )

            if spec is not None and spec.loader is not None:
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                return module

    raise FileNotFoundError(
        "Could not find inference.py. Checked:\n"
        + "\n".join(map(str, INFERENCE_PATHS))
    )


inference = load_inference()


# --------------------------------------------------
# MODEL CONFIGURATION
# --------------------------------------------------

SUPPORTED_MODELS = inference.SUPPORTED_MODELS

MODEL_TYPE = os.getenv(
    "MODEL_TYPE", "logistic_regression"
).strip().lower()

if MODEL_TYPE not in SUPPORTED_MODELS:
    raise ValueError(
        f"Unsupported model: {MODEL_TYPE}. "
        f"Available models: {sorted(SUPPORTED_MODELS)}"
    )


# --------------------------------------------------
# MFT CASES
# --------------------------------------------------

# One manually labelled title/content pair for each category_level_1 class.

MFT_CASES = [
    (
        "Museum exhibition opens",
        "The museum presents a new exhibition featuring works by famous painters.",
        "arts, culture, entertainment and media",
    ),
    (
        "Ceasefire agreement announced",
        "The government announces a ceasefire agreement after weeks of fighting.",
        "conflict, war and peace",
    ),
    (
        "Man sentenced for bank robbery",
        "A court sentences a man convicted of robbing a local bank.",
        "crime, law and justice",
    ),
    (
        "Earthquake rescue operations continue",
        "Rescue teams search for survivors following a powerful earthquake.",
        "disaster, accident and emergency incident",
    ),
    (
        "Stock markets report gains",
        "Major stock markets rise as companies announce higher profits.",
        "economy, business and finance",
    ),
    (
        "Schools introduce new curriculum",
        "Educational institutions prepare to implement a new curriculum next September.",
        "education",
    ),
    (
        "Deforestation threatens wildlife",
        "Scientists warn that the destruction of forests is putting wildlife habitats at risk.",
        "environment",
    ),
    (
        "New vaccine receives approval",
        "A health agency approves a vaccine designed to prevent an infectious disease.",
        "health",
    ),
    (
        "Volunteer reunites elderly man with family",
        "A local volunteer helps an elderly man find and reunite with his relatives.",
        "human interest",
    ),
    (
        "Factory workers vote to strike",
        "Employees approve industrial action over wages and working conditions.",
        "labour",
    ),
    (
        "Summer holiday destinations revealed",
        "Travel experts identify the most popular destinations for the upcoming summer holidays.",
        "lifestyle and leisure",
    ),
    (
        "Parliament debates election proposal",
        "Lawmakers discuss a government proposal ahead of the national election.",
        "politics",
    ),
    (
        "Religious leaders discuss interfaith dialogue",
        "Representatives of different religious communities meet to discuss faith and mutual understanding.",
        "religion and belief",
    ),
    (
        "Researchers develop quantum computer",
        "Scientists announce progress in developing a new quantum computing technology.",
        "science and technology",
    ),
    (
        "Residents launch community campaign",
        "Local residents organise an initiative to improve services and facilities in their neighbourhood.",
        "society",
    ),
    (
        "National team wins championship",
        "The national team secures the championship title after a dramatic final.",
        "sport",
    ),
    (
        "Heavy rain expected tomorrow",
        "Meteorologists forecast heavy rainfall and strong winds across the region.",
        "weather",
    ),
]


# --------------------------------------------------
# TEST
# --------------------------------------------------

@pytest.mark.parametrize(
    "title, content, expected_l1",
    MFT_CASES,
    ids=[case[0] for case in MFT_CASES],
)
def test_minimum_functionality(
    title: str,
    content: str,
    expected_l1: str,
) -> None:
    """
    Check that clear title/content pairs are assigned
    to their expected top-level category.
    """

    predicted_l1, _ = inference.predict_text(
        title=title,
        content=content,
        model_type=MODEL_TYPE,
    )

    assert predicted_l1 == expected_l1, (
        f"Model: {MODEL_TYPE}\n"
        f"Title: {title}\n"
        f"Content: {content}\n"
        f"Expected category_level_1: {expected_l1}\n"
        f"Predicted category_level_1: {predicted_l1}"
    )