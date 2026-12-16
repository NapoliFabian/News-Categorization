import pickle
from unittest.mock import patch

import numpy as np
import pytest
import yaml
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier
from sklearn.neighbors import KNeighborsClassifier

from news_categorization.modeling import train


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def project_env(tmp_path):
    """Create a mock repository with params.yaml, dvc.yaml, and training artifacts."""
    (tmp_path / "dvc.yaml").touch()

    features_dir = tmp_path / "data" / "processed"
    features_dir.mkdir(parents=True)

    x_train = sparse.csr_matrix(
        [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.8, 0.2, 0.0],
            [0.7, 0.3, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.9, 0.1],
            [0.0, 0.8, 0.2],
            [0.0, 0.7, 0.3],
        ]
    )

    y_train_l1 = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_train_l2 = np.array([0, 1, 0, 1, 0, 1, 0, 1])

    sparse.save_npz(features_dir / "x_train.npz", x_train)
    np.save(features_dir / "y_train_l1.npy", y_train_l1)
    np.save(features_dir / "y_train_l2.npy", y_train_l2)

    params = {
        "paths": {
            "processed": "data/processed",
            "models": "models",
        },
        "featurization": {
            "title_max_features": 100,
            "content_max_features": 500,
        },
        "training": {
            "random_state": 42,
            "max_iter": 200,
            "n_estimators": 5,
            "n_jobs": 1,
            "knn": {
                "n_neighbors": 3,
                "weights": "distance",
                "metric": "cosine",
                "n_jobs": 1,
            },
        },
    }

    with open(tmp_path / "params.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(params, file)

    return tmp_path, params

# ============================================================
# build_model
# ============================================================


@pytest.mark.parametrize(
    ("model_type", "expected_estimator"),
    [
        ("logistic_regression", LogisticRegression),
        ("random_forest", RandomForestClassifier),
        ("knn", KNeighborsClassifier),
    ],
)
def test_build_model(model_type, expected_estimator):
    """Test construction of supported classical models."""
    model = train.build_model(model_type, {})

    assert isinstance(model, MultiOutputClassifier)
    assert isinstance(model.estimator, expected_estimator)


def test_build_model_unsupported():
    """Test rejection of unsupported classical models."""
    with pytest.raises(
        ValueError,
        match="Unsupported model: svm",
    ):
        train.build_model("svm", {})


# ============================================================
# train_classical_model
# ============================================================


@pytest.mark.parametrize(
    ("model_type", "expected_estimator"),
    [
        ("logistic_regression", LogisticRegression),
        ("random_forest", RandomForestClassifier),
        ("knn", KNeighborsClassifier),
    ],
)
def test_train_classical_model(
    model_type,
    expected_estimator,
    project_env,
):
    """Test classical model training, serialization"""
    root, params = project_env
    models_dir = root / "models"

    with (
        patch.object(train.dagshub, "init") as mock_dagshub,
        patch.object(train.mlflow, "set_experiment") as mock_experiment,
        patch.object(train.mlflow, "start_run") as mock_run,
        patch.object(train.mlflow, "log_params") as mock_log_params,
    ):
        model_path = train.train_classical_model(
            model_type=model_type,
            root=root,
            params=params,
        )

    # Check saved model.
    assert model_path == models_dir / f"{model_type}.pkl"
    assert model_path.exists()

    with model_path.open("rb") as file:
        saved_model = pickle.load(file)

    assert isinstance(saved_model, MultiOutputClassifier)
    assert isinstance(saved_model.estimator, expected_estimator)

    # Check predictions shape.
    x_train = sparse.load_npz(root / "data" / "processed" / "x_train.npz")
    predictions = saved_model.predict(x_train)
    assert predictions.shape == (8, 2)


@pytest.mark.parametrize(
    "missing_file",
    [
        "x_train.npz",
        "y_train_l1.npy",
        "y_train_l2.npy",
    ],
)

def test_train_classical_model_missing_artifact(
    project_env,
    missing_file,
):
    """Test FileNotFoundError when a training artifact is missing."""
    root, params = project_env
    (root / "data" / "processed" / missing_file).unlink()

    with pytest.raises(FileNotFoundError):
        train.train_classical_model(
            model_type="logistic_regression",
            root=root,
            params=params,
        )


# ============================================================
# main (CLI entrypoint)
# ============================================================


@pytest.mark.parametrize(
    "model_type",
    ["logistic_regression", "random_forest", "knn"],
)
def test_main_classical_models(model_type, project_env):
    """Test CLI dispatch to train_classical_model."""
    root, params = project_env

    with (
        patch("sys.argv", ["train.py", "--model-type", model_type]),
        patch.object(train, "repo_root", return_value=root),
        patch.object(train, "train_classical_model") as mock_train_classical,
    ):
        train.main()

    mock_train_classical.assert_called_once_with(model_type, root, params)


def test_main_bert(project_env):
    """Test CLI dispatch to train_bert_model."""
    root, params = project_env
    expected_models_dir = root / "models"

    with (
        patch("sys.argv", ["train.py", "--model-type", "bert_uncased"]),
        patch.object(train, "repo_root", return_value=root),
        patch.object(train, "train_bert_model") as mock_train_bert,
    ):
        train.main()

    mock_train_bert.assert_called_once_with(root, expected_models_dir, params)