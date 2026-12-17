"""Typographical robustness test on the normalized news test set."""

from __future__ import annotations

import importlib.util
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
INFERENCE_PATH = ROOT / "news_categorization/modeling/inference.py"

spec = importlib.util.spec_from_file_location("project_inference", INFERENCE_PATH)
inference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inference)

ROOT = inference.ROOT
TEST_CSV = ROOT / "data/interim/test.csv"
OUTPUT_DIR = ROOT / "reports/behavioral_testing/typos"

TYPO_RATE = 0.05
MIN_WORD_LENGTH = 5
RANDOM_STATE = 42
SAMPLE_SIZE = 100

SUPPORTED_MODELS = inference.SUPPORTED_MODELS

requested_models = os.getenv("MODEL_TYPES", os.getenv("MODEL_TYPE", "")).strip()

if requested_models:
    MODEL_TYPES = tuple(dict.fromkeys(
        name.strip().lower()
        for name in requested_models.split(",")
        if name.strip()
    ))
else:
    params = inference.load_params()
    models_dir = Path(params.get("paths", {}).get("models", "models"))
    if not models_dir.is_absolute():
        models_dir = ROOT / models_dir

    MODEL_TYPES = tuple(
        model for model in sorted(SUPPORTED_MODELS)
        if (models_dir / f"{model}.pkl").is_file()
    )

if not MODEL_TYPES:
    raise RuntimeError("No supported models found. Check models/*.pkl or set MODEL_TYPE.")

unsupported = set(MODEL_TYPES) - SUPPORTED_MODELS
if unsupported:
    raise ValueError(f"Unsupported models: {sorted(unsupported)}")


# --------------------------------------------------
# TEXT PERTURBATION
# --------------------------------------------------

def perturb_article(text: str, seed: int) -> tuple[str, int]:
    """Swap adjacent characters in about 5% of eligible words."""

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
# PREDICTION
# --------------------------------------------------

def predict_articles(model_type: str, titles: list[str], contents: list[str]) -> np.ndarray:
    if model_type == "bert_uncased":
        params = inference.load_params()
        df = pd.DataFrame({
            "title": [inference.normalize_text(t) for t in titles],
            "content": [inference.normalize_text(c) for c in contents],
        })
        model, _ = inference.load_model(model_type, params)
        return np.asarray(model.predict(df), dtype=str)

    return np.asarray(
        [
            inference.predict_text(title, content, model_type)
            for title, content in zip(titles, contents)
        ],
        dtype=str,
    )


# --------------------------------------------------
# DATASET
# --------------------------------------------------

@pytest.fixture(scope="session")
def prepared_test_set():
    if not TEST_CSV.is_file():
        pytest.fail(f"Test dataset not found: {TEST_CSV}")

    data = pd.read_csv(TEST_CSV)
    required = ["title", "content", "category_level_1", "category_level_2"]

    missing = set(required) - set(data.columns)
    if missing:
        pytest.fail(f"Missing columns: {sorted(missing)}")

    data = data.dropna(subset=required).copy()

    for column in ("title", "content"):
        data[column] = data[column].astype(str).str.strip()

    data = data[(data["title"] != "") | (data["content"] != "")]

    if SAMPLE_SIZE:
        data = data.sample(n=min(SAMPLE_SIZE, len(data)), random_state=RANDOM_STATE)

    perturbed = [
        (
            perturb_article(row.title, RANDOM_STATE + i),
            perturb_article(row.content, RANDOM_STATE + i + len(data))
        )
        for i, row in enumerate(data.itertuples(index=False))
    ]

    data["typo_title"] = [item[0][0] for item in perturbed]
    data["typo_content"] = [item[1][0] for item in perturbed]
    data["typo_words_changed"] = [
        item[0][1] + item[1][1] for item in perturbed
    ]

    if data["typo_words_changed"].sum() == 0:
        pytest.fail("No typographical errors were generated.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "summary.csv").unlink(missing_ok=True)

    print(f"\nDataset: {TEST_CSV}")
    print(f"Articles: {len(data)}")
    print(f"Words modified: {data['typo_words_changed'].sum()}")
    print(f"Models: {MODEL_TYPES}")

    return data


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def evaluate_model(model_type: str, data: pd.DataFrame) -> dict:
    original = predict_articles(model_type, data["title"].tolist(), data["content"].tolist())
    perturbed = predict_articles(model_type, data["typo_title"].tolist(), data["typo_content"].tolist())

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

    model_dir = OUTPUT_DIR / model_type
    model_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({
        "true_level_1": data["category_level_1"].values,
        "original_level_1": original[:, 0],
        "typo_level_1": perturbed[:, 0],
        "same_level_1": same_l1,
        "true_level_2": data["category_level_2"].values,
        "original_level_2": original[:, 1],
        "typo_level_2": perturbed[:, 1],
        "same_level_2": same_l2,
        "typo_words_changed": data["typo_words_changed"].values,
    }).to_csv(model_dir / "details.csv", index=False)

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
    if results.empty:
        return

    models = results["model_type"].tolist()
    x = np.arange(len(models))
    width = 0.25
    plots_dir = OUTPUT_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    for offset, column, label in (
        (-width, "level_1_consistency", "Level 1"),
        (0, "level_2_consistency", "Level 2"),
        (width, "joint_consistency", "Joint"),
    ):
        ax.bar(x + offset, results[column] * 100, width, label=label)

    ax.set(title="Typographical robustness - consistency", ylabel="Consistency (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylim(0, 100)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "consistency.png")
    plt.close(fig)

    for metric, title in (("accuracy", "Accuracy"), ("f1_weighted", "Weighted F1")):
        fig, axes = plt.subplots(1, 2, figsize=(11, 5))

        for level, ax in enumerate(axes, start=1):
            column = f"category_level_{level}"
            ax.bar(x - width / 2, results[f"original_{column}_{metric}"] * 100,
                   width, label="Original")
            ax.bar(x + width / 2, results[f"typo_{column}_{metric}"] * 100,
                   width, label="With typos")
            ax.set(title=f"Level {level} {title}", ylabel=f"{title} (%)")
            ax.set_xticks(x)
            ax.set_xticklabels(models)
            ax.set_ylim(0, 100)
            ax.legend()

        fig.suptitle(f"{title} - original vs perturbed text")
        fig.tight_layout()
        fig.savefig(plots_dir / f"{metric}_comparison.png")
        plt.close(fig)

    print(f"\nPlots saved in: {plots_dir}")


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
