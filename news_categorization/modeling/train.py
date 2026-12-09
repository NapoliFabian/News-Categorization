import argparse
from pathlib import Path
import pickle

import dagshub
import mlflow
import numpy as np
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.neighbors import KNeighborsClassifier
import yaml

from news_categorization.models.bert import train_bert_model

ALIASES = {
    "lr": "logistic_regression",
    "logreg": "logistic_regression",
    "rf": "random_forest",
    "knn": "knn",
    "bert_uncased": "bert",
    "bert-base-uncased": "bert",
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_params(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def build_model(model_type: str, params: dict) -> MultiOutputClassifier:
    cfg = params.get("training", {})
    seed = int(cfg.get("random_state", 42))

    if model_type == "logistic_regression":
        estimator = LogisticRegression(
            max_iter=int(cfg.get("max_iter", 1000)), random_state=seed
        )
    elif model_type == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=int(cfg.get("n_estimators", 100)),
            n_jobs=int(cfg.get("n_jobs", -1)),
            random_state=seed,
        )
    elif model_type == "knn":
        knn = cfg.get("knn", {})
        k = int(knn.get("n_neighbors", 5))
        if k < 1:
            raise ValueError("training.knn.n_neighbors must be >= 1")
        estimator = KNeighborsClassifier(
            n_neighbors=k,
            weights=knn.get("weights", "distance"),
            metric=knn.get("metric", "cosine"),
            algorithm="brute",
            n_jobs=int(knn.get("n_jobs", cfg.get("n_jobs", -1))),
        )
    else:
        raise ValueError(f"Unsupported scikit-learn model: {model_type}")

    return MultiOutputClassifier(estimator)


def train_classical_model(
    model_type: str, features_dir: Path, models_dir: Path, params: dict
) -> Path:
    paths = [
        features_dir / name
        for name in ("x_train.npz", "y_train_l1.npy", "y_train_l2.npy")
    ]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Training artifact not found: {path}")

    x_train = sparse.load_npz(paths[0])
    y_train = np.column_stack((np.load(paths[1]), np.load(paths[2])))
    model = build_model(model_type, params)
    if model_type == "knn" and model.estimator.n_neighbors > x_train.shape[0]:
        raise ValueError("KNN n_neighbors exceeds the number of training samples")

    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"{model_type}.pkl"
    feature_name = features_dir.name
    tfidf_dim = feature_name.rsplit("_", 1)[-1]
    if not tfidf_dim.isdigit():
        tfidf_dim = str(
            params.get("featurization", {}).get("tfidf_max_features", feature_name)
        )
    lemmatizer = str(
        params.get("normalization", {}).get("lemmatizer") or "wordnet"
    ).lower()
    experiment = f"experiment_{model_type}_tfidf_{tfidf_dim}_lemma:{lemmatizer}"

    dagshub.init(
        repo_owner="NapoliFabian", repo_name="News-Categorization", mlflow=True
    )
    mlflow.set_experiment(experiment)
    with mlflow.start_run(
        run_name=f"train_{model_type}_TFIDF_{tfidf_dim}_{lemmatizer}"
    ):
        print(f"Training {model_type}: X={x_train.shape}, y={y_train.shape}")
        model.fit(x_train, y_train)
        with model_path.open("wb") as file:
            pickle.dump(model, file)

        logged = {
            "model_type": model_type,
            "tfidf_max_features": tfidf_dim,
            "lemmatizer": lemmatizer,
            "n_samples": x_train.shape[0],
            "n_features": x_train.shape[1],
        }
        for section, values in params.get("training", {}).items():
            if isinstance(values, dict):
                logged.update(
                    {
                        f"training.{section}.{key}": value
                        for key, value in values.items()
                    }
                )
            else:
                logged[f"training.{section}"] = values
        mlflow.log_params(logged)

    print(f"Model saved to: {model_path}")
    return model_path


def run_training(
    model_type: str, features_dir: Path, models_dir: Path, params: dict
) -> Path:
    model_type = ALIASES.get(model_type.strip().lower(), model_type.strip().lower())
    root = repo_root()
    if model_type == "bert":
        return train_bert_model(root, models_dir, params)
    if model_type == "lstm":
        return train_lstm_model(root, models_dir, params)
    return train_classical_model(model_type, features_dir, models_dir, params)


def main() -> None:
    root = repo_root()
    parser = argparse.ArgumentParser(description="Train a news classification model.")
    parser.add_argument("--model-type", default="logistic_regression")
    parser.add_argument(
        "--features-dir", type=Path, default=root / "data/processed/TFIDF_5000"
    )
    parser.add_argument("--models-dir", type=Path, default=root / "models")
    parser.add_argument("--params-file", type=Path, default=root / "params.yaml")
    args = parser.parse_args()

    params = load_params(args.params_file)
    run_training(args.model_type, args.features_dir, args.models_dir, params)


if __name__ == "__main__":
    main()
