import json
import pickle
from unittest.mock import patch

import matplotlib
import mlflow
import numpy as np
import pytest
import yaml
from scipy import sparse

from news_categorization.modeling import evaluate

matplotlib.use("Agg")


class DummyClassifier:
    """Simple serializable classifier returning predetermined predictions."""

    def __init__(self, predictions):
        self.predictions = np.asarray(predictions)

    def predict(self, x):
        return self.predictions[: x.shape[0]]


@pytest.fixture
def project_env(tmp_path):
    """Create a mock repository with params.yaml, dvc.yaml, test data, and a local model."""
    (tmp_path / "dvc.yaml").touch()

    features_dir = tmp_path / "data" / "processed"
    models_dir = tmp_path / "models"
    features_dir.mkdir(parents=True)
    models_dir.mkdir(parents=True)

    x_test = sparse.csr_matrix(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [0.5, 0.5],
        ]
    )
    y_test_l1 = np.array([0, 1, 0, 1])
    y_test_l2 = np.array([0, 2, 1, 2])

    sparse.save_npz(features_dir / "x_test.npz", x_test)
    np.save(features_dir / "y_test_l1.npy", y_test_l1)
    np.save(features_dir / "y_test_l2.npy", y_test_l2)

    preds = np.array(
        [
            [0, 0],
            [1, 2],
            [0, 1],
            [1, 1],
        ]
    )
    with open(models_dir / "logistic_regression.pkl", "wb") as file:
        pickle.dump(DummyClassifier(preds), file)

    params = {
        "paths": {
            "processed": "data/processed",
            "models": "models",
            "reports": "reports/models",
        },
        "featurization": {
            "title_max_features": 100,
            "content_max_features": 500,
        },
    }

    with open(tmp_path / "params.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(params, file)

    return tmp_path, params


@pytest.fixture
def isolated_mlflow(tmp_path, monkeypatch):
    """Point MLflow tracking to a temporary local SQLite database."""
    db_path = tmp_path / "mlflow.db"
    tracking_uri = f"sqlite:///{db_path.as_posix()}"

    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    return tracking_uri


# ============================================================
# Paths & Model Loading
# ============================================================


def test_repo_root_and_resolve(tmp_path):
    """Test repository root resolution and relative/absolute path handling."""
    (tmp_path / "dvc.yaml").touch()
    fake_file = tmp_path / "src" / "news_categorization" / "modeling" / "evaluate.py"
    fake_file.parent.mkdir(parents=True)

    with patch.object(evaluate, "__file__", str(fake_file)):
        root = evaluate.repo_root()

    assert root == tmp_path
    assert evaluate.resolve(root, "data/processed") == tmp_path / "data" / "processed"
    abs_path = tmp_path / "custom" / "dir"
    assert evaluate.resolve(root, abs_path) == abs_path


def test_load_model_local(project_env, isolated_mlflow):
    """Test loading a local model associated with a finished MLflow run and errors when missing."""
    root, params = project_env
    exp_name = evaluate.experiment_name("logistic_regression", params)
    exp_id = mlflow.create_experiment(exp_name)

    with mlflow.start_run(experiment_id=exp_id, run_name=exp_name) as run:
        expected_run_id = run.info.run_id

    model, run_id = evaluate.load_model("logistic_regression", "local", root, params)
    assert isinstance(model, DummyClassifier)
    assert run_id == expected_run_id

    with pytest.raises(FileNotFoundError):
        evaluate.load_model("random_forest", "local", root, params)


# ============================================================
# Joint Metrics (custom hierarchical logic)
# ============================================================


def test_joint_metrics():
    """Test hierarchical joint exact-match computation."""
    y_true = np.array([[0, 0], [1, 2], [0, 1], [1, 2]])
    y_pred = np.array([[0, 0], [1, 2], [0, 1], [1, 1]])

    result = evaluate.joint_metrics(y_true, y_pred)

    assert set(result.keys()) == {
        "exact_accuracy",
        "recall_macro",
        "exact_recall_weighted",
        "exact_f1_macro",
        "exact_f1_weighted",
    }
    assert result["exact_accuracy"] == pytest.approx(0.75)


# ============================================================
# Output Paths & End-to-End Pipeline
# ============================================================


def test_run_evaluation_output_paths(project_env):
    """Test that evaluation reads from configured paths and writes all expected report files."""
    root, params = project_env
    with open(root / "models" / "logistic_regression.pkl", "rb") as file:
        model = pickle.load(file)

    with (
        patch.object(evaluate, "init_mlflow"),
        patch.object(evaluate, "load_model", return_value=(model, "test-run-id")),
        patch.object(evaluate, "log_evaluation"),
    ):
        evaluate.run_evaluation("logistic_regression", "local", root, params)

    report_dir = root / "reports" / "models" / "logistic_regression"

    assert (report_dir / "metrics.json").is_file()
    assert (report_dir / "metrics_summary.png").is_file()
    assert (report_dir / "confusion_matrix_level_1.png").is_file()
    assert (report_dir / "confusion_matrix_level_2.png").is_file()


def test_run_evaluation_invalid_prediction_shape(project_env):
    """Test ValueError when model predictions do not match (n_samples, 2)."""
    root, params = project_env
    bad_model = DummyClassifier([0, 1, 0, 1])

    with (
        patch.object(evaluate, "init_mlflow"),
        patch.object(evaluate, "load_model", return_value=(bad_model, "test-run-id")),
        pytest.raises(ValueError, match=r"Expected predictions \(4, 2\), got \(4,\)"),
    ):
        evaluate.run_evaluation("logistic_regression", "local", root, params)