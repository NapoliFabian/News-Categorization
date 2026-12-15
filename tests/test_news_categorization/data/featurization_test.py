import json
import pickle
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import sparse

from news_categorization.data import featurization


@pytest.fixture
def project_env(tmp_path):
    """Create a mock repository structure with params.yaml, dvc.yaml, and datasets."""
    (tmp_path / "dvc.yaml").touch()

    raw_dir = tmp_path / "data" / "interim"
    raw_dir.mkdir(parents=True)

    train_df = pd.DataFrame(
        {
            "title": [
                "football finals",
                "election day",
                "team championship",
            ],
            "content": [
                "football team wins",
                "election politics vote",
                "football match team",
            ],
            "category_level_1": ["A", "B", "A"],
            "category_level_2": ["A1", "B1", "A2"],
        }
    )

    test_df = pd.DataFrame(
        {
            "title": [
                "football exclusiveword",
                "election news",
            ],
            "content": [
                "football vote exclusiveword",
                "election match",
            ],
            "category_level_1": ["B", "A"],
            "category_level_2": ["B1", "A1"],
        }
    )

    train_path = raw_dir / "train.csv"
    test_path = raw_dir / "test.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    params = {
        "paths": {
            "train_dataset": "data/interim/train.csv",
            "test_dataset": "data/interim/test.csv",
            "processed": "data/processed",
            "vectorizers": "models/vectorizers",
            "label_encoders": "models/encoders",
            "label_mappings": "models/label_mappings.json",
        },
        "columns": {
            "title": "title",
            "content": "content",
            "level_1": "category_level_1",
            "level_2": "category_level_2",
        },
        "featurization": {
            "ngram_range": [1, 1],
            "min_df": 1,
            "max_df": 1.0,
            "stop_words": None,
            "sublinear_tf": False,
            "title_max_features": 10,
            "content_max_features": 20,
        },
    }

    with open(tmp_path / "params.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(params, file)

    return tmp_path


# ============================================================
# get_root
# ============================================================


def test_get_root_success(tmp_path):
    """Test finding the repository root containing dvc.yaml and params.yaml."""
    (tmp_path / "dvc.yaml").touch()
    (tmp_path / "params.yaml").touch()

    fake_script = tmp_path / "src" / "news_categorization" / "data" / "featurization.py"
    fake_script.parent.mkdir(parents=True)

    with patch.object(featurization, "__file__", str(fake_script)):
        assert featurization.get_root() == tmp_path


def test_get_root_not_found(tmp_path):
    """Test FileNotFoundError when dvc.yaml and params.yaml are missing."""
    fake_script = tmp_path / "isolated" / "featurization.py"
    fake_script.parent.mkdir(parents=True)

    with (
        patch.object(featurization, "__file__", str(fake_script)),
        pytest.raises(FileNotFoundError, match="Repository root not found"),
    ):
        featurization.get_root()


# ============================================================
# encode_labels
# ============================================================


def test_encode_labels():
    """Test label encoding with missing value fallback to UNKNOWN."""
    train_df = pd.DataFrame({"category": ["A", "B", "A", None]})
    test_df = pd.DataFrame({"category": ["B", "A", None]})

    y_train, y_test, encoder = featurization.encode_labels(
        train=train_df,
        test=test_df,
        column="category",
    )

    assert np.array_equal(y_train, [0, 1, 0, 2])
    assert np.array_equal(y_test, [1, 0, 2])
    assert list(encoder.classes_) == ["A", "B", "UNKNOWN"]


def test_encode_labels_unseen_class():
    """Test rejection of test labels not present in the training set."""
    train_df = pd.DataFrame({"category": ["A", "B", "A"]})
    test_df = pd.DataFrame({"category": ["A", "C"]})

    with pytest.raises(ValueError, match=r"Unseen labels in category: \['C'\]"):
        featurization.encode_labels(
            train=train_df,
            test=test_df,
            column="category",
        )


# ============================================================
# main (end-to-end featurization)
# ============================================================


def test_main_featurization(project_env):
    """Test complete dual-TF-IDF featurization and artifact generation."""
    with patch.object(featurization, "get_root", return_value=project_env):
        featurization.main()

    processed_dir = project_env / "data" / "processed"
    vectorizer_dir = project_env / "models" / "vectorizers"
    encoder_dir = project_env / "models" / "encoders"
    mappings_path = project_env / "models" / "label_mappings.json"

    # Check vectorizers (fitted exclusively on train set)
    with open(vectorizer_dir / "title_tfidf.pkl", "rb") as file:
        title_vec = pickle.load(file)
    with open(vectorizer_dir / "content_tfidf.pkl", "rb") as file:
        content_vec = pickle.load(file)


    # Check combined sparse matrices (hstack of title + content features)
    x_train = sparse.load_npz(processed_dir / "x_train.npz")
    x_test = sparse.load_npz(processed_dir / "x_test.npz")

    expected_features = len(title_vec.vocabulary_) + len(content_vec.vocabulary_)
    assert x_train.shape == (3, expected_features)
    assert x_test.shape == (2, expected_features)
    assert x_train.nnz > 0
    assert x_test.nnz > 0

    # Check encoded target arrays
    assert np.array_equal(np.load(processed_dir / "y_train_l1.npy"), [0, 1, 0])
    assert np.array_equal(np.load(processed_dir / "y_test_l1.npy"), [1, 0])
    assert np.array_equal(np.load(processed_dir / "y_train_l2.npy"), [0, 2, 1])
    assert np.array_equal(np.load(processed_dir / "y_test_l2.npy"), [2, 0])

    # Check serialized LabelEncoders
    with open(encoder_dir / "level_1.pkl", "rb") as file:
        enc_l1 = pickle.load(file)
    with open(encoder_dir / "level_2.pkl", "rb") as file:
        enc_l2 = pickle.load(file)

    assert list(enc_l1.classes_) == ["A", "B"]
    assert list(enc_l2.classes_) == ["A1", "A2", "B1"]

    # Check saved label mappings JSON
    with open(mappings_path, encoding="utf-8") as file:
        mappings = json.load(file)

    assert mappings["category_level_1"] == {"A": 0, "B": 1}
    assert mappings["category_level_2"] == {"A1": 0, "A2": 1, "B1": 2}


def test_main_missing_column(project_env):
    """Test KeyError when a configured column is missing from input datasets."""
    test_path = project_env / "data" / "interim" / "test.csv"
    test_df = pd.read_csv(test_path).drop(columns=["category_level_2"])
    test_df.to_csv(test_path, index=False)

    with (
        patch.object(featurization, "get_root", return_value=project_env),
        pytest.raises(KeyError, match="category_level_2"),
    ):
        featurization.main()