"""Minimum Functionality Test (MFT) for news category level 1."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest


# Expected location: <repo>/tests/model/test_minimum_functionality.py
REPO_ROOT = Path(__file__).resolve().parents[2]
INFERENCE_PATHS = (
    REPO_ROOT / "news_categorization/models/inference.py",
    REPO_ROOT / "news_categorization/modeling/inference.py",
    REPO_ROOT / "tests/model/inference.py",
)

inference_path = next((path for path in INFERENCE_PATHS if path.is_file()), None)
if inference_path is None:
    raise FileNotFoundError(
        "Could not find inference.py. Checked:\n"
        + "\n".join(map(str, INFERENCE_PATHS))
    )

spec = importlib.util.spec_from_file_location("project_inference", inference_path)
if spec is None or spec.loader is None:
    raise ImportError(f"Could not load inference module from: {inference_path}")

inference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inference)

MODEL_TYPE = os.getenv("MODEL_TYPE", "logistic_regression").strip().lower()
MODEL_TYPE = inference.ALIASES.get(MODEL_TYPE, MODEL_TYPE)
SUPPORTED_MODELS = set(inference.CLASSICAL) | {"bert"}

if MODEL_TYPE not in SUPPORTED_MODELS:
    raise ValueError(f"Unsupported model: {MODEL_TYPE}")


# One short, manually labelled title for each category_level_1 class.
MFT_CASES = [
    (
        "Museum opens a new exhibition featuring works by famous painters",
        "arts, culture, entertainment and media",
    ),
    (
        "Government announces a ceasefire agreement after weeks of fighting",
        "conflict, war and peace",
    ),
    (
        "Court sentences a man convicted of robbing a local bank",
        "crime, law and justice",
    ),
    (
        "Rescue teams search for survivors after a powerful earthquake",
        "disaster, accident and emergency incident",
    ),
    (
        "Stock markets rise as major companies report higher profits",
        "economy, business and finance",
    ),
    (
        "Schools introduce a new curriculum for students next September",
        "education",
    ),
    (
        "Scientists warn that deforestation is threatening wildlife habitats",
        "environment",
    ),
    (
        "Health agency approves a new vaccine to prevent infectious disease",
        "health",
    ),
    (
        "Local volunteer helps an elderly man reunite with his family",
        "human interest",
    ),
    (
        "Factory workers vote to strike over wages and working conditions",
        "labour",
    ),
    (
        "Travel experts reveal the most popular destinations for summer holidays",
        "lifestyle and leisure",
    ),
    (
        "Parliament debates a government proposal ahead of the national election",
        "politics",
    ),
    (
        "Religious leaders meet to discuss faith and interfaith dialogue",
        "religion and belief",
    ),
    (
        "Researchers develop a new quantum computer technology",
        "science and technology",
    ),
    (
        "Residents organise a community campaign to improve neighbourhood services",
        "society",
    ),
    (
        "National team wins the championship after a dramatic final",
        "sport",
    ),
    (
        "Heavy rain and strong winds are expected across the region tomorrow",
        "weather",
    ),
]


@pytest.mark.parametrize("title, expected_l1", MFT_CASES, ids=[case[1] for case in MFT_CASES])
def test_minimum_functionality(title: str, expected_l1: str) -> None:
    """Check that clear titles are assigned to their expected top-level class."""
    predicted_l1, _ = inference.predict_text(title, MODEL_TYPE)

    assert predicted_l1 == expected_l1, (
        f"Model: {MODEL_TYPE}\n"
        f"Title: {title}\n"
        f"Expected category_level_1: {expected_l1}\n"
        f"Predicted category_level_1: {predicted_l1}"
    )
