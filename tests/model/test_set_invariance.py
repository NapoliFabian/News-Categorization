"""Typographical robustness test on the normalized news test set."""

from __future__ import annotations

import importlib.util
import json
import os
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[2]
INFERENCE_PATHS = (
    REPO_ROOT / "news_categorization/models/inference.py",
    REPO_ROOT / "news_categorization/modeling/inference.py",
    REPO_ROOT / "tests/model/inference.py",
)

inference_path = next((path for path in INFERENCE_PATHS if path.is_file()), None)
if inference_path is None:
    raise FileNotFoundError("Could not find inference.py in the expected locations.")

spec = importlib.util.spec_from_file_location("project_inference", inference_path)
inference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inference)

ROOT = inference.ROOT
MODELS_DIR = inference.MODELS_DIR
FEATURES_DIR = inference.FEATURES_DIR

TEST_CSV = ROOT / "data/interim/normalization/test.csv"
OUTPUT_DIR = ROOT / "reports/behavioral_testing/typos"

TYPO_RATE = 0.05
MIN_WORD_LENGTH = 5
RANDOM_STATE = 42
SAMPLE_SIZE = 0  # 0 = use the entire test set

requested_models = os.getenv("MODEL_TYPES", os.getenv("MODEL_TYPE", "")).strip()

if requested_models:
    MODEL_TYPES = [
        inference.ALIASES.get(name.strip().lower(), name.strip().lower())
        for name in requested_models.split(",")
        if name.strip()
    ]
else:
    MODEL_TYPES = [
        model for model in sorted(inference.CLASSICAL)
        if (MODELS_DIR / f"{model}.pkl").is_file()
    ]

if not MODEL_TYPES:
    raise RuntimeError("No classical models found. Check models/*.pkl or set MODEL_TYPE.")


# --------------------------------------------------
# TEXT PERTURBATION
# --------------------------------------------------

def perturb_article(text: str, seed: int) -> tuple[str, int]:
    """Swap two randomly selected adjacent characters in about 5% of words."""

    rng = random.Random(seed)
    words = text.split()

    eligible = [
        i for i, word in enumerate(words)
        if len(word) >= MIN_WORD_LENGTH
        and word.isalpha()
        and any(word[j] != word[j + 1] for j in range(len(word) - 1))
    ]

    if not eligible:
        return text, 0

    n_changes = max(1, round(len(eligible) * TYPO_RATE))

    for word_index in rng.sample(eligible, min(n_changes, len(eligible))):
        word = list(words[word_index])
        positions = [j for j in range(len(word) - 1) if word[j] != word[j + 1]]
        position = rng.choice(positions)
        word[position], word[position + 1] = word[position + 1], word[position]
        words[word_index] = "".join(word)

    return " ".join(words), min(n_changes, len(eligible))


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

def load_predictor(model_type: str):
    """Load a classical model and its TF-IDF/label-encoder artifacts."""

    with (MODELS_DIR / f"{model_type}.pkl").open("rb") as file:
        model = pickle.load(file)

    with (FEATURES_DIR / "tfidf_vectorizer.pkl").open("rb") as file:
        vectorizer = pickle.load(file)

    with (FEATURES_DIR / "label_encoder_level_1.pkl").open("rb") as file:
        encoder_l1 = pickle.load(file)

    with (FEATURES_DIR / "label_encoder_level_2.pkl").open("rb") as file:
        encoder_l2 = pickle.load(file)

    def predict(texts):
        features = vectorizer.transform(texts)
        predictions = model.predict(features)

        return np.column_stack((
            encoder_l1.inverse_transform(predictions[:, 0]),
            encoder_l2.inverse_transform(predictions[:, 1]),
        )).astype(str)

    return predict


# --------------------------------------------------
# DATASET
# --------------------------------------------------

@pytest.fixture(scope="session")
def prepared_test_set():
    if not TEST_CSV.is_file():
        pytest.fail(f"Normalized test dataset not found: {TEST_CSV}")

    data = pd.read_csv(TEST_CSV)
    required_columns = ["content", "category_level_1", "category_level_2"]

    missing = set(required_columns) - set(data.columns)
    if missing:
        pytest.fail(f"Missing columns in test dataset: {sorted(missing)}")

    data = data.dropna(subset=required_columns).copy()
    data["content"] = data["content"].astype(str).str.strip()
    data = data[data["content"] != ""]

    if SAMPLE_SIZE:
        data = data.sample(n=min(SAMPLE_SIZE, len(data)), random_state=RANDOM_STATE)

    perturbed_texts = []
    changed_words = []

    for index, text in enumerate(data["content"]):
        perturbed, count = perturb_article(text, RANDOM_STATE + index)
        perturbed_texts.append(perturbed)
        changed_words.append(count)

    data["typo_content"] = perturbed_texts
    data["typo_words_changed"] = changed_words

    if sum(changed_words) == 0:
        pytest.fail("No typographical errors were generated.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUTPUT_DIR / "summary.csv"
    if summary_path.exists():
        summary_path.unlink()

    print(f"\nDataset: {TEST_CSV}")
    print(f"Articles: {len(data)}")
    print(f"Words modified: {sum(changed_words)}")
    print(f"Models: {MODEL_TYPES}")

    return data


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def evaluate_model(model_type: str, data: pd.DataFrame) -> dict:
    predict = load_predictor(model_type)

    original = predict(data["content"].tolist())
    perturbed = predict(data["typo_content"].tolist())

    same_l1 = original[:, 0] == perturbed[:, 0]
    same_l2 = original[:, 1] == perturbed[:, 1]
    same_joint = same_l1 & same_l2

    metrics = {
        "model_type": model_type,
        "n_articles": len(data),
        "n_words_modified": int(data["typo_words_changed"].sum()),
        "level_1_consistency": float(same_l1.mean()),
        "level_2_consistency": float(same_l2.mean()),
        "joint_consistency": float(same_joint.mean()),
    }

    for level, column in enumerate(("category_level_1", "category_level_2")):
        true_labels = data[column].astype(str)

        for version, predictions in (("original", original[:, level]), ("typo", perturbed[:, level])):
            metrics[f"{version}_{column}_accuracy"] = float(
                accuracy_score(true_labels, predictions)
            )
            metrics[f"{version}_{column}_f1_weighted"] = float(
                f1_score(true_labels, predictions, average="weighted", zero_division=0)
            )

    details = pd.DataFrame({
        "true_level_1": data["category_level_1"].values,
        "original_level_1": original[:, 0],
        "typo_level_1": perturbed[:, 0],
        "same_level_1": same_l1,
        "true_level_2": data["category_level_2"].values,
        "original_level_2": original[:, 1],
        "typo_level_2": perturbed[:, 1],
        "same_level_2": same_l2,
        "typo_words_changed": data["typo_words_changed"].values,
    })

    model_dir = OUTPUT_DIR / model_type
    model_dir.mkdir(parents=True, exist_ok=True)
    details.to_csv(model_dir / "details.csv", index=False)

    with (model_dir / "report.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    summary_path = OUTPUT_DIR / "summary.csv"
    pd.DataFrame([metrics]).to_csv(
        summary_path,
        mode="a",
        header=not summary_path.exists(),
        index=False,
    )

    print(f"\nModel: {model_type}")
    print(f"Consistency: L1={metrics['level_1_consistency']:.2%}, "
          f"L2={metrics['level_2_consistency']:.2%}, "
          f"joint={metrics['joint_consistency']:.2%}")
    print(f"Accuracy L1: {metrics['original_category_level_1_accuracy']:.2%} -> "
          f"{metrics['typo_category_level_1_accuracy']:.2%}")
    print(f"Accuracy L2: {metrics['original_category_level_2_accuracy']:.2%} -> "
          f"{metrics['typo_category_level_2_accuracy']:.2%}")

    return metrics


# --------------------------------------------------
# PLOTS
# --------------------------------------------------

def generate_plots():
    summary_path = OUTPUT_DIR / "summary.csv"
    if not summary_path.is_file():
        print("No summary available. Skipping plots.")
        return

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = pd.read_csv(summary_path)
    models = results["model_type"].tolist()
    x = np.arange(len(models))
    width = 0.25

    plots_dir = OUTPUT_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Prediction consistency.
    fig, ax = plt.subplots(figsize=(9, 5))
    for offset, column, label in (
        (-width, "level_1_consistency", "Level 1"),
        (0, "level_2_consistency", "Level 2"),
        (width, "joint_consistency", "Joint"),
    ):
        ax.bar(x + offset, results[column] * 100, width, label=label)

    ax.set_title("Typographical robustness - consistency")
    ax.set_ylabel("Consistency (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 100)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "consistency.png")
    plt.close(fig)

    # Accuracy and weighted F1: original text compared with text containing typos.
    for metric, title in (("accuracy", "Accuracy"), ("f1_weighted", "Weighted F1")):
        fig, axes = plt.subplots(1, 2, figsize=(11, 5))

        for level, ax in enumerate(axes, start=1):
            column = f"category_level_{level}"
            original = results[f"original_{column}_{metric}"]
            typo = results[f"typo_{column}_{metric}"]

            ax.bar(x - width / 2, original * 100, width, label="Original")
            ax.bar(x + width / 2, typo * 100, width, label="With typos")
            ax.set_title(f"Level {level} {title}")
            ax.set_ylabel(f"{title} (%)")
            ax.set_xticks(x)
            ax.set_xticklabels(models)
            ax.set_ylim(0, 100)
            ax.legend()

        fig.suptitle(f"{title} - original vs perturbed text")
        fig.tight_layout()
        fig.savefig(plots_dir / f"{metric}_comparison.png")
        plt.close(fig)

    print(f"\nPlots saved in: {plots_dir}")


# Generate plots once all parametrized model tests have finished.
@pytest.fixture(scope="session", autouse=True)
def create_plots(prepared_test_set):
    yield
    try:
        generate_plots()
    except Exception as exc:
        print(f"Could not generate plots: {exc}")


@pytest.mark.parametrize("model_type", MODEL_TYPES, ids=MODEL_TYPES)
def test_typographical_robustness(model_type, prepared_test_set):
    metrics = evaluate_model(model_type, prepared_test_set)

    assert metrics["n_articles"] > 0
    assert metrics["n_words_modified"] > 0
