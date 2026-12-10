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
def training_artifacts(tmp_path):
    """Create sample training artifacts for classical models."""

    features_dir = tmp_path / "TFIDF_3"
    features_dir.mkdir()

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

    return features_dir


@pytest.fixture
def training_params():
    """Provide sample model training parameters."""

    return {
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
        "normalization": {
            "lemmatizer": "none",
        },
    }


# ============================================================
# repo_root
# ============================================================

def test_repo_root(tmp_path):
    """Test repository root resolution."""

    fake_file = (
        tmp_path
        / "project"
        / "news_categorization"
        / "modeling"
        / "train.py"
    )

    with patch.object(train, "__file__", str(fake_file)):
        result = train.repo_root()

    assert result == tmp_path / "project"


# ============================================================
# load_params
# ============================================================

def test_load_params_missing_file(tmp_path):
    """Test that an empty dictionary is returned when the file is missing."""

    result = train.load_params(tmp_path / "missing.yaml")

    assert result == {}


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (
            "training:\n  random_state: 42\n  max_iter: 500",
            {"training": {"random_state": 42, "max_iter": 500}},
        ),
        (
            "",
            {},
        ),
    ],
)
def test_load_params(content, expected, tmp_path):
    """Test loading YAML parameters."""

    params_file = tmp_path / "params.yaml"
    params_file.write_text(content, encoding="utf-8")

    result = train.load_params(params_file)

    assert result == expected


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


def test_build_model_knn_custom_params():
    """Test KNN construction with custom parameters."""

    params = {
        "training": {
            "knn": {
                "n_neighbors": 3,
                "weights": "uniform",
                "metric": "euclidean",
                "n_jobs": 1,
            }
        }
    }

    model = train.build_model("knn", params)

    assert model.estimator.n_neighbors == 3
    assert model.estimator.weights == "uniform"
    assert model.estimator.metric == "euclidean"
    assert model.estimator.algorithm == "brute"
    assert model.estimator.n_jobs == 1


@pytest.mark.parametrize("neighbors", [0, -1])
def test_build_model_invalid_knn_neighbors(neighbors):
    """Test rejection of invalid KNN neighbor counts."""

    params = {
        "training": {
            "knn": {
                "n_neighbors": neighbors,
            }
        }
    }

    with pytest.raises(
        ValueError,
        match="training.knn.n_neighbors must be >= 1",
    ):
        train.build_model("knn", params)


def test_build_model_unsupported():
    """Test rejection of unsupported classical models."""

    with pytest.raises(
        ValueError,
        match="Unsupported scikit-learn model",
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
    training_artifacts,
    training_params,
    tmp_path,
):
    """Test classical model training and artifact generation."""

    models_dir = tmp_path / "models"

    # Prevent external DagsHub and MLflow operations.
    with (
        patch.object(train.dagshub, "init") as mock_dagshub,
        patch.object(train.mlflow, "set_experiment") as mock_experiment,
        patch.object(train.mlflow, "start_run") as mock_run,
        patch.object(train.mlflow, "log_params") as mock_log_params,
    ):
        model_path = train.train_classical_model(
            model_type=model_type,
            features_dir=training_artifacts,
            models_dir=models_dir,
            params=training_params,
        )

    # Check saved model.
    assert model_path == models_dir / f"{model_type}.pkl"
    assert model_path.exists()

    with model_path.open("rb") as file:
        saved_model = pickle.load(file)

    assert isinstance(saved_model, MultiOutputClassifier)
    assert isinstance(saved_model.estimator, expected_estimator)

    # Check that the model can make predictions.
    x_train = sparse.load_npz(training_artifacts / "x_train.npz")
    predictions = saved_model.predict(x_train)

    assert predictions.shape == (8, 2)

    # Check experiment configuration.
    mock_dagshub.assert_called_once_with(
        repo_owner="NapoliFabian",
        repo_name="News-Categorization",
        mlflow=True,
    )

    mock_experiment.assert_called_once_with(
        f"experiment_{model_type}_tfidf_3_lemma:none"
    )

    mock_run.assert_called_once_with(
        run_name=f"train_{model_type}_TFIDF_3_none"
    )

    # Check logged parameters.
    logged_params = mock_log_params.call_args.args[0]

    assert logged_params["model_type"] == model_type
    assert logged_params["tfidf_max_features"] == "3"
    assert logged_params["lemmatizer"] == "none"
    assert logged_params["n_samples"] == 8
    assert logged_params["n_features"] == 3
    assert logged_params["training.random_state"] == 42


@pytest.mark.parametrize(
    "missing_file",
    [
        "x_train.npz",
        "y_train_l1.npy",
        "y_train_l2.npy",
    ],
)
def test_train_classical_model_missing_artifact(
    training_artifacts,
    missing_file,
    tmp_path,
):
    """Test error handling when a training artifact is missing."""

    (training_artifacts / missing_file).unlink()

    with pytest.raises(
        FileNotFoundError,
        match="Training artifact not found",
    ):
        train.train_classical_model(
            model_type="logistic_regression",
            features_dir=training_artifacts,
            models_dir=tmp_path / "models",
            params={},
        )


def test_train_classical_model_knn_too_many_neighbors(
    training_artifacts,
    tmp_path,
):
    """Test rejection when KNN neighbors exceed training samples."""

    params = {
        "training": {
            "knn": {
                "n_neighbors": 9,
            }
        }
    }

    with pytest.raises(
        ValueError,
        match="KNN n_neighbors exceeds the number of training samples",
    ):
        train.train_classical_model(
            model_type="knn",
            features_dir=training_artifacts,
            models_dir=tmp_path / "models",
            params=params,
        )


# ============================================================
# run_training
# ============================================================

@pytest.mark.parametrize(
    ("alias", "expected_model"),
    [
        ("lr", "logistic_regression"),
        ("logreg", "logistic_regression"),
        ("LOGREG", "logistic_regression"),
        ("rf", "random_forest"),
        ("knn", "knn"),
    ],
)
def test_run_training_aliases(alias, expected_model, tmp_path):
    """Test model aliases and classical training delegation."""

    features_dir = tmp_path / "TFIDF_3"
    models_dir = tmp_path / "models"
    expected_path = models_dir / "model.pkl"
    params = {}

    with (
        patch.object(train, "repo_root", return_value=tmp_path),
        patch.object(
            train,
            "train_classical_model",
            return_value=expected_path,
        ) as mock_training,
    ):
        result = train.run_training(
            model_type=alias,
            features_dir=features_dir,
            models_dir=models_dir,
            params=params,
        )

    assert result == expected_path

    mock_training.assert_called_once_with(
        expected_model,
        features_dir,
        models_dir,
        params,
    )


def test_run_training_bert(tmp_path):
    """Test delegation to BERT training."""

    models_dir = tmp_path / "models"
    expected_path = models_dir / "bert_model"
    params = {"training": {"epochs": 3}}

    with (
        patch.object(train, "repo_root", return_value=tmp_path),
        patch.object(
            train,
            "train_bert_model",
            return_value=expected_path,
        ) as mock_bert,
    ):
        result = train.run_training(
            model_type="bert-base-uncased",
            features_dir=tmp_path / "features",
            models_dir=models_dir,
            params=params,
        )

    assert result == expected_path
    mock_bert.assert_called_once_with(
        tmp_path,
        models_dir,
        params,
    )


@pytest.mark.xfail(
    reason="train_lstm_model non è importata né definita in train.py",
    strict=True,
)
def test_run_training_lstm(tmp_path):
    """Test delegation to LSTM training."""

    models_dir = tmp_path / "models"
    params = {}

    with (
        patch.object(train, "repo_root", return_value=tmp_path),
        patch.object(train, "train_lstm_model") as mock_lstm,
    ):
        train.run_training(
            model_type="lstm",
            features_dir=tmp_path / "features",
            models_dir=models_dir,
            params=params,
        )

    mock_lstm.assert_called_once_with(
        tmp_path,
        models_dir,
        params,
    )