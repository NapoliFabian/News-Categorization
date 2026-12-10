import json
import pickle

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from news_categorization.data import featurization


@pytest.fixture
def dataset_files(tmp_path):
    """Create sample train and test datasets."""

    train_df = pd.DataFrame(
        {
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
            "content": [
                "football vote exclusiveword",
                "election match",
            ],
            "category_level_1": ["B", "A"],
            "category_level_2": ["B1", "A1"],
        }
    )

    train_input = tmp_path / "train.csv"
    test_input = tmp_path / "test.csv"

    train_df.to_csv(train_input, index=False)
    test_df.to_csv(test_input, index=False)

    return train_input, test_input


def test_label_encoding():
    """Test label encoding using training classes."""

    train_labels = pd.Series(["A", "B", "A", None])
    test_labels = pd.Series(["B", "A", None])

    y_train, y_test, encoder = featurization.fit_and_transform_labels(
        train_series=train_labels,
        test_series=test_labels,
        level_name="category",
    )

    assert np.array_equal(y_train, [0, 1, 0, 2])
    assert np.array_equal(y_test, [1, 0, 2])

    assert list(encoder.classes_) == ["A", "B", "UNKNOWN"]


def test_label_encoding_unseen_class():
    """Test rejection of labels not present in the training set."""

    train_labels = pd.Series(["A", "B", "A"])
    test_labels = pd.Series(["A", "C"])

    with pytest.raises(ValueError, match="Found unseen labels"):
        featurization.fit_and_transform_labels(
            train_series=train_labels,
            test_series=test_labels,
            level_name="category",
        )


def test_featurization(dataset_files, tmp_path):
    """Test complete TF-IDF featurization and artifact generation."""

    train_input, test_input = dataset_files
    output_root = tmp_path / "processed"

    output_dir = featurization.run_featurization(
        train_input=train_input,
        test_input=test_input,
        output_root=output_root,
        max_features=20,
    )

    assert output_dir == output_root / "TFIDF_20"
    assert output_dir.exists()

    # Check TF-IDF matrices.
    x_train = sparse.load_npz(output_dir / "x_train.npz")
    x_test = sparse.load_npz(output_dir / "x_test.npz")

    assert x_train.shape[0] == 3
    assert x_test.shape[0] == 2
    assert x_train.shape[1] == x_test.shape[1]
    assert x_train.nnz > 0
    assert x_test.nnz > 0

    # Check encoded labels.
    assert np.array_equal(
        np.load(output_dir / "y_train_l1.npy"),
        [0, 1, 0],
    )
    assert np.array_equal(
        np.load(output_dir / "y_test_l1.npy"),
        [1, 0],
    )
    assert np.array_equal(
        np.load(output_dir / "y_train_l2.npy"),
        [0, 2, 1],
    )
    assert np.array_equal(
        np.load(output_dir / "y_test_l2.npy"),
        [2, 0],
    )

    # Check that the vectorizer was fitted only on training data.
    with open(output_dir / "tfidf_vectorizer.pkl", "rb") as file:
        vectorizer = pickle.load(file)

    assert "football" in vectorizer.vocabulary_
    assert "exclusiveword" not in vectorizer.vocabulary_

    # Check saved vocabulary and label mappings.
    with open(output_dir / "vocabulary.json", encoding="utf-8") as file:
        vocabulary = json.load(file)

    assert vocabulary == vectorizer.vocabulary_

    with open(output_dir / "label_mappings.json", encoding="utf-8") as file:
        mappings = json.load(file)

    assert mappings["category_level_1"] == {"A": 0, "B": 1}
    assert mappings["category_level_2"] == {
        "A1": 0,
        "A2": 1,
        "B1": 2,
    }


def test_featurization_invalid_max_features(dataset_files, tmp_path):
    """Test rejection of non-positive max_features values."""

    train_input, test_input = dataset_files

    with pytest.raises(ValueError, match="max_features must be a positive integer"):
        featurization.run_featurization(
            train_input=train_input,
            test_input=test_input,
            output_root=tmp_path / "processed",
            max_features=0,
        )


def test_featurization_missing_column(dataset_files, tmp_path):
    """Test error handling when a required column is missing."""

    train_input, test_input = dataset_files

    test_df = pd.read_csv(test_input)
    test_df = test_df.drop(columns=["category_level_2"])
    test_df.to_csv(test_input, index=False)

    with pytest.raises(
        ValueError,
        match="Required column 'category_level_2'",
    ):
        featurization.run_featurization(
            train_input=train_input,
            test_input=test_input,
            output_root=tmp_path / "processed",
            max_features=20,
        )