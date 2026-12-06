import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier


def get_default_repo_root() -> Path:
    """Resolve repository root assuming this script lives in <root>/news_categorization/modeling."""
    return Path(__file__).resolve().parents[2]


def build_model(model_type: str, max_iter: int = 1000, random_state: int = 42) -> MultiOutputClassifier:
    """Instantiate the requested multi-output estimator."""
    normalized_type = model_type.strip().lower()
    if normalized_type in {"logistic_regression", "logreg", "lr"}:
        base_estimator = LogisticRegression(max_iter=max_iter, random_state=random_state)
        return MultiOutputClassifier(base_estimator)

    raise ValueError(
        f"Unsupported model_type '{model_type}'. Currently supported: 'logistic_regression'."
    )


def run_training(
    features_dir: Path,
    models_dir: Path,
    model_type: str = "logistic_regression",
    max_iter: int = 1000,
    random_state: int = 42,
) -> Path:
    """Load processed features and multi-output labels, train the model, and save it."""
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
    model = build_model(model_type=model_type, max_iter=max_iter, random_state=random_state)

    print("Training multi-output model...")
    model.fit(x_train, y_train_multi)

    models_dir.mkdir(parents=True, exist_ok=True)
    model_filename = f"{model_type}_{features_dir.name}.pkl"
    model_path = models_dir / model_filename

    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    metadata = {
        "model_type": model_type,
        "features_dir": str(features_dir),
        "n_samples": int(x_train.shape[0]),
        "n_features": int(x_train.shape[1]),
        "max_iter": int(max_iter),
        "random_state": int(random_state),
    }
    metadata_path = models_dir / f"{model_type}_{features_dir.name}_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Model trained successfully and saved to: {model_path}")
    print(f"Training metadata saved to: {metadata_path}")
    return model_path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for multi-output model training."""
    default_root = get_default_repo_root()
    parser = argparse.ArgumentParser(
        description="Train a multi-output model on processed features and save to models/."
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="logistic_regression",
        help="Model type to train (default: 'logistic_regression').",
    )
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=default_root / "data" / "processed" / "TFIDF_5000",
        help="Directory containing x_train.npz, y_train_l1.npy, and y_train_l2.npy.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=default_root / "models",
        help="Output directory where the trained model will be saved (default: <root>/models).",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=1000,
        help="Maximum iterations for LogisticRegression solver (default: 1000).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_training(
        features_dir=args.features_dir,
        models_dir=args.models_dir,
        model_type=args.model_type,
        max_iter=args.max_iter,
        random_state=args.random_state,
    )