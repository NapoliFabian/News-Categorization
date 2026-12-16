"""Generate feature-importance plots for the Logistic Regression model.

The model is expected to be a fitted MultiOutputClassifier containing two
LogisticRegression estimators: one for category_level_1 and one for
category_level_2.

Run from the repository root:
    python -m news_categorization.modeling.explainability

Optional:
    python -m news_categorization.modeling.explainability --top-n 20
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml


TARGETS = ("category_level_1", "category_level_2")


def find_repo_root() -> Path:
    for path in Path(__file__).resolve().parents:
        if (path / "params.yaml").is_file():
            return path
    raise FileNotFoundError("Could not find params.yaml above this script.")


def resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def load_pickle(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    with path.open("rb") as file:
        return pickle.load(file)


def load_vectorizer_features(paths: dict, root: Path) -> tuple[np.ndarray, np.ndarray]:
    vectorizers_dir = resolve_path(root, paths.get("vectorizers", "models/vectorizer"))
    title_path = resolve_path(
        root, paths.get("title_vectorizer", vectorizers_dir / "title_tfidf.pkl")
    )
    content_path = resolve_path(
        root, paths.get("content_vectorizer", vectorizers_dir / "content_tfidf.pkl")
    )

    title_vectorizer = load_pickle(title_path)
    content_vectorizer = load_pickle(content_path)

    title_features = title_vectorizer.get_feature_names_out()
    content_features = content_vectorizer.get_feature_names_out()

    feature_names = np.concatenate((
        np.asarray([f"title: {term}" for term in title_features]),
        np.asarray([f"content: {term}" for term in content_features]),
    ))
    feature_sources = np.concatenate((
        np.repeat("Title", len(title_features)),
        np.repeat("Content", len(content_features)),
    ))
    return feature_names, feature_sources


def load_logistic_regression(model_path: Path, feature_count: int):
    model = load_pickle(model_path)
    estimators = getattr(model, "estimators_", None)

    if estimators is None or len(estimators) != len(TARGETS):
        raise TypeError(
            "Expected a fitted MultiOutputClassifier with two target estimators."
        )

    expected_features = getattr(model, "n_features_in_", feature_count)
    if int(expected_features) != feature_count:
        raise ValueError(
            f"The model expects {expected_features} features, but the vectorizers "
            f"provide {feature_count}. Check the vectorizer paths in params.yaml."
        )

    for target, estimator in zip(TARGETS, estimators):
        if not hasattr(estimator, "coef_"):
            raise TypeError(f"The estimator for {target} is not a fitted LogisticRegression.")
        if estimator.coef_.shape[1] != feature_count:
            raise ValueError(f"Feature dimension mismatch for {target}.")

    return estimators


def plot_feature_importance(
    coefficients: np.ndarray,
    feature_names: np.ndarray,
    feature_sources: np.ndarray,
    target: str,
    output_path: Path,
    top_n: int,
) -> None:
    # Average absolute coefficients across classes to obtain one global score per term.
    importance = np.mean(np.abs(coefficients), axis=0)
    top_indices = np.argsort(importance)[-top_n:]

    source_importance = [
        float(importance[feature_sources == source].mean())
        for source in ("Title", "Content")
    ]

    fig, (features_ax, sources_ax) = plt.subplots(
        1,
        2,
        figsize=(13, max(5, 0.35 * len(top_indices))),
        gridspec_kw={"width_ratios": [3, 1]},
    )

    features_ax.barh(feature_names[top_indices], importance[top_indices])
    features_ax.set_title(f"Top {len(top_indices)} TF-IDF features")
    features_ax.set_xlabel("Mean absolute coefficient")
    features_ax.grid(axis="x", linestyle="--", alpha=0.3)

    sources_ax.bar(("Title", "Content"), source_importance)
    sources_ax.set_title("Feature source")
    sources_ax.set_ylabel("Mean absolute coefficient")
    sources_ax.grid(axis="y", linestyle="--", alpha=0.3)

    fig.suptitle(f"Logistic Regression — {target}")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = find_repo_root()
    parser = argparse.ArgumentParser(
        description="Generate feature-importance plots for Logistic Regression."
    )
    parser.add_argument("--params-file", type=Path, default=root / "params.yaml")
    parser.add_argument("--top-n", type=int, default=15)
    args = parser.parse_args()

    if args.top_n < 1:
        parser.error("--top-n must be greater than zero.")

    params_path = args.params_file
    if not params_path.is_absolute():
        params_path = root / params_path
    with params_path.open(encoding="utf-8") as file:
        params = yaml.safe_load(file) or {}

    paths = params.get("paths", {})
    models_dir = resolve_path(root, paths.get("models", "models"))
    reports_dir = resolve_path(root, paths.get("reports", "reports/models"))

    feature_names, feature_sources = load_vectorizer_features(paths, root)
    model_path = models_dir / "logistic_regression.pkl"
    estimators = load_logistic_regression(model_path, len(feature_names))

    output_dir = reports_dir / "logistic_regression" / "interpretability"
    for target, estimator in zip(TARGETS, estimators):
        output_path = output_dir / f"{target}.png"
        plot_feature_importance(
            coefficients=estimator.coef_,
            feature_names=feature_names,
            feature_sources=feature_sources,
            target=target,
            output_path=output_path,
            top_n=args.top_n,
        )
        print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
