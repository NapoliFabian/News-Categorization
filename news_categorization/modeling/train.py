import argparse
import json
import pickle
from pathlib import Path

import dagshub
import mlflow
import numpy as np
import yaml
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier

from news_categorization.models.bert import fit_bert_model


def get_default_repo_root() -> Path:
    """Resolve repository root assuming this script lives in <root>/news_categorization/modeling."""
    return Path(__file__).resolve().parents[2]


def load_yaml_params(params_path: Path) -> dict:
    """Load parameters from params.yaml if present."""
    if params_path.exists():
        with open(params_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def infer_tfidf_dimension(features_dir: Path, params: dict) -> str:
    """Infer TF-IDF feature dimension from directory name or params."""
    name = features_dir.name
    if "_" in name:
        suffix = name.split("_")[-1]
        if suffix.isdigit():
            return suffix
    feat_cfg = params.get("featurization", {})
    if "tfidf_max_features" in feat_cfg:
        return str(feat_cfg["tfidf_max_features"])
    return name


def resolve_lemmatizer(model_type: str, params: dict) -> str:
    """Resolve lemmatizer label for experiment naming ('none' for unnormalized BERT)."""
    if model_type.strip().lower() in {"bert", "bert_base", "bert-base-uncased"}:
        return "none"
    norm_cfg = params.get("normalization", {})
    lemmatizer = norm_cfg.get("lemmatizer")
    if lemmatizer:
        return str(lemmatizer).strip().lower()
    return "wordnet"


def is_bert_model(model_type: str) -> bool:
    """Return True when requested model corresponds to BERT."""
    return model_type.strip().lower() in {"bert", "bert_base", "bert-base-uncased"}


def build_experiment_name(
    model_type: str, tfidf_dim: str | None, lemmatizer: str
) -> str:
    """Build MLflow experiment name following the required naming convention."""
    clean_model = model_type.strip().lower()
    if is_bert_model(clean_model):
        return f"experiment_{clean_model}"
    return f"experiment_{clean_model}_tfidf_{tfidf_dim}_lemma:{lemmatizer}"


def build_model(model_type: str, params: dict | None = None) -> MultiOutputClassifier:
    """Instantiate a scikit-learn multi-output estimator using its relevant parameters."""
    cfg = params or {}
    train_cfg = cfg.get("training", {})
    seed = int(train_cfg.get("random_state", 42))

    normalized_type = model_type.strip().lower()
    if normalized_type in {"logistic_regression", "logreg", "lr"}:
        max_iter = int(train_cfg.get("max_iter", 1000))
        return MultiOutputClassifier(
            LogisticRegression(max_iter=max_iter, random_state=seed)
        )

    if normalized_type in {"random_forest", "rf"}:
        n_estimators = int(train_cfg.get("n_estimators", 100))
        n_jobs = int(train_cfg.get("n_jobs", -1))
        return MultiOutputClassifier(
            RandomForestClassifier(
                n_estimators=n_estimators,
                n_jobs=n_jobs,
                random_state=seed,
            )
        )

    raise ValueError(
        f"Unsupported model_type '{model_type}'. "
        "Supported: 'logistic_regression', 'random_forest', 'bert'."
    )


def run_training(
    features_dir: Path,
    models_dir: Path,
    model_type: str = "logistic_regression",
    params: dict | None = None,
    params_path: Path | None = None,
) -> Path:
    """Train a multi-output model, log to MLflow/DagsHub, and save artifacts."""
    repo_root = get_default_repo_root()
    default_params_path = params_path or (repo_root / "params.yaml")
    loaded_params = params if params is not None else load_yaml_params(default_params_path)
    train_cfg = loaded_params.get("training", {})

    tfidf_dim = infer_tfidf_dimension(features_dir, loaded_params)
    resolved_lemma = resolve_lemmatizer(model_type, loaded_params)
    experiment_name = build_experiment_name(model_type, tfidf_dim, resolved_lemma)

    dagshub.init(repo_owner="NapoliFabian", repo_name="News-Categorization", mlflow=True)
    mlflow.set_experiment(experiment_name)
    print(f"Tracking training run under MLflow experiment: '{experiment_name}'")

    if is_bert_model(model_type):
        with mlflow.start_run(run_name=f"train_{model_type}"):
            model_path, metadata_path, mlflow_params = fit_bert_model(
                repo_root=repo_root,
                features_dir=features_dir,
                models_dir=models_dir,
                model_type=model_type,
                experiment_name=experiment_name,
                resolved_lemma=resolved_lemma,
                tfidf_dim=tfidf_dim,
                loaded_params=loaded_params,
                log_to_mlflow=True,
            )
            mlflow.log_params(mlflow_params)
            mlflow.log_artifact(str(metadata_path), artifact_path="training")

        print(f"BERT model trained successfully and saved to: {model_path}")
        print(f"Training metadata saved to: {metadata_path}")
        return model_path

    if not features_dir.exists():
        raise FileNotFoundError(f"Features directory not found: {features_dir}")

    x_train_path = features_dir / "x_train.npz"
    y_train_l1_path = features_dir / "y_train_l1.npy"
    y_train_l2_path = features_dir / "y_train_l2.npy"

    for required_file in [x_train_path, y_train_l1_path, y_train_l2_path]:
        if not required_file.exists():
            raise FileNotFoundError(f"Required training artifact not found: {required_file}")

    print(f"Loading training features from: {x_train_path}")
    x_train = sparse.load_npz(x_train_path)

    print(f"Loading target labels from: {y_train_l1_path} and {y_train_l2_path}")
    y_train_l1 = np.load(y_train_l1_path)
    y_train_l2 = np.load(y_train_l2_path)
    y_train_multi = np.column_stack([y_train_l1, y_train_l2])

    print(f"X_train shape: {x_train.shape} | Y_train multi-output shape: {y_train_multi.shape}")
    print(f"Building multi-output model ('{model_type}')...")
    model = build_model(model_type=model_type, params=loaded_params)

    models_dir.mkdir(parents=True, exist_ok=True)

    model_stem = f"{model_type}_{features_dir.name}"

    model_path = models_dir / f"{model_stem}.pkl"
    metadata_path = models_dir / f"{model_stem}_metadata.json"

    with mlflow.start_run(run_name=f"train_{model_type}_{features_dir.name}_{resolved_lemma}"):
        print("Training multi-output model...")
        model.fit(x_train, y_train_multi)

        with open(model_path, "wb") as f:
            pickle.dump(model, f)

        metadata = {
            "model_type": model_type,
            "features_dir": str(features_dir),
            "tfidf_dimension": tfidf_dim,
            "lemmatizer": resolved_lemma,
            "experiment_name": experiment_name,
            "n_samples": int(x_train.shape[0]),
            "n_features": int(x_train.shape[1]),
            "training_params": train_cfg,
        }
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        mlflow_params = {
            "model_type": model_type,
            "tfidf_max_features": tfidf_dim,
            "lemmatizer": resolved_lemma,
            "n_samples": int(x_train.shape[0]),
            "n_features": int(x_train.shape[1]),
        }
        for key, value in train_cfg.items():
            if isinstance(value, dict):
                for sub_k, sub_v in value.items():
                    mlflow_params[f"training.{key}.{sub_k}"] = sub_v
            else:
                mlflow_params[f"training.{key}"] = value

        mlflow.log_params(mlflow_params)
        mlflow.log_artifact(str(metadata_path), artifact_path="training")

    print(f"Model trained successfully and saved to: {model_path}")
    print(f"Training metadata saved to: {metadata_path}")
    return model_path


def build_cli_params(args: argparse.Namespace) -> dict:
    """Merge params.yaml with any explicit CLI overrides."""
    params = load_yaml_params(args.params_file)
    params.setdefault("normalization", {})
    params.setdefault("training", {})
    params["training"].setdefault("bert", {})

    if args.lemmatizer is not None:
        params["normalization"]["lemmatizer"] = args.lemmatizer
    if args.max_iter is not None:
        params["training"]["max_iter"] = args.max_iter
    if args.n_estimators is not None:
        params["training"]["n_estimators"] = args.n_estimators
    if args.n_jobs is not None:
        params["training"]["n_jobs"] = args.n_jobs
    if args.random_state is not None:
        params["training"]["random_state"] = args.random_state

    return params


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for multi-output model training."""
    default_root = get_default_repo_root()
    parser = argparse.ArgumentParser(
        description="Train a multi-output model on processed features or interim text, log to MLflow/DagsHub, and save to models/."
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="logistic_regression",
        help="Model type to train ('logistic_regression', 'random_forest', 'bert').",
    )
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=default_root / "data" / "processed" / "TFIDF_5000",
        help="Directory containing x_train.npz, y_train_l1.npy, and y_train_l2.npy (or naming context for BERT).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=default_root / "models",
        help="Output directory where the trained model will be saved (default: <root>/models).",
    )
    parser.add_argument(
        "--params-file",
        type=Path,
        default=default_root / "params.yaml",
        help="Path to params.yaml.",
    )
    parser.add_argument(
        "--lemmatizer",
        type=str,
        default=None,
        help="Optional override for normalization.lemmatizer.",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=None,
        help="Optional override for LogisticRegression max_iter.",
    )
    parser.add_argument(
        "--n-estimators",
        type=int,
        default=None,
        help="Optional override for RandomForest estimators count.",
    )
    parser.add_argument(
        "--n_jobs",
        type=int,
        default=None,
        help="Optional override for parallel jobs count.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=None,
        help="Optional override for training random_state.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cli_params = build_cli_params(args)
    run_training(
        features_dir=args.features_dir,
        models_dir=args.models_dir,
        model_type=args.model_type,
        params=cli_params,
        params_path=args.params_file,
    )