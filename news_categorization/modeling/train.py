import argparse
import pickle
from pathlib import Path

import dagshub
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml

from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.neighbors import KNeighborsClassifier

from news_categorization.models.bert import train_bert_model


def repo_root():
    for path in Path(__file__).resolve().parents:
        if (path / "dvc.yaml").exists() and (path / "params.yaml").exists():
            return path
    raise FileNotFoundError("Repository root not found.")


def load_params(root):
    with open(root / "params.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def resolve(root, path):
    path = Path(path)
    return path if path.is_absolute() else root / path


def build_model(model_type, config):
    seed = config.get("random_state", 42)

    if model_type == "logistic_regression":
        estimator = LogisticRegression(
            max_iter=config.get("max_iter", 1000),
            C=3.0,                    
            class_weight="balanced",
            random_state=seed,
        )

    elif model_type == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=config.get("n_estimators", 100),
            n_jobs=config.get("n_jobs", -1),
            random_state=seed,
        )

    elif model_type == "knn":
        knn = config.get("knn", {})

        estimator = KNeighborsClassifier(
            n_neighbors=knn.get("n_neighbors", 5),
            weights=knn.get("weights", "distance"),
            metric=knn.get("metric", "cosine"),
            algorithm="brute",
            n_jobs=knn.get("n_jobs", config.get("n_jobs", -1)),
        )

    else:
        raise ValueError(f"Unsupported model: {model_type}")

    return MultiOutputClassifier(estimator)


def log_configuration(params):
    """Log the main project configuration to MLflow."""
    config = {}

    def flatten(data, prefix=""):
        for key, value in data.items():
            name = f"{prefix}{key}"

            if isinstance(value, dict):
                flatten(value, f"{name}.")

            elif value is not None:
                config[name] = str(value)

    flatten(params)
    mlflow.log_params(config)


def train_classical_model(model_type, root, params):
    paths = params["paths"]
    training = params.get("training", {})
    features_dir = resolve(root, paths["processed"])
    models_dir = resolve(root, paths.get("models", "models"))

    # Load training data
    x_train = sparse.load_npz(features_dir / "x_train.npz")
    y_train = np.column_stack([
        np.load(features_dir / "y_train_l1.npy"),
        np.load(features_dir / "y_train_l2.npy"),
    ])

    print(f"Training {model_type}: X={x_train.shape}, y={y_train.shape}")

    model = build_model(model_type, training)

    if model_type == "knn":
        if model.estimator.n_neighbors > x_train.shape[0]:
            raise ValueError("KNN n_neighbors exceeds training samples.")

    # Model output
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"{model_type}.pkl"

    # MLflow experiment name
    tfidf = params["featurization"]

    experiment_name = (
        f"{model_type}_"
        f"title{tfidf['title_max_features']}_"
        f"content{tfidf['content_max_features']}"
    )

    # Train and log
    dagshub.init(
        repo_owner="NapoliFabian",
        repo_name="News-Categorization",
        mlflow=True,
    )

    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=experiment_name):

        mlflow.log_params({
            "model_type": model_type,
            "title_max_features": tfidf["title_max_features"],
            "content_max_features": tfidf["content_max_features"],
            "n_samples": x_train.shape[0],
            "n_features": x_train.shape[1],
        })

        log_configuration({
            "training": training,
            "featurization": tfidf,
        })

        model.fit(x_train, y_train)

        # Save locally
        with open(model_path, "wb") as file:
            pickle.dump(model, file)

        # Log trained model
        """mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            skops_trusted_types=[
                "sklearn.tree._tree.Tree",
                "scipy.sparse._csr.csr_matrix"
            ]
        )"""

        print(f"Model saved to: {model_path}")
        print(f"MLflow experiment: {experiment_name}")

    return model_path


def main():
    parser = argparse.ArgumentParser(description="Train a news classification model.")
    parser.add_argument(
        "--model-type",
        required=True,
        choices=[
            "logistic_regression",
            "random_forest",
            "knn",
            "bert_uncased",
        ],
    )
    args = parser.parse_args()

    root = repo_root()
    params = load_params(root)

    if args.model_type == "bert_uncased":
        # BERT retains its dedicated training implementation.
        models_dir = resolve(root, params["paths"].get("models", "models"))
        train_bert_model(root, models_dir, params)
    else:
        train_classical_model(args.model_type, root, params)


if __name__ == "__main__":
    main()