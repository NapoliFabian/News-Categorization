"""Unit tests for the news classification inference pipeline."""

import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import csr_matrix, isspmatrix_csr


# --------------------------------------------------
# INFERENCE LOADING
# --------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[3]
INFERENCE_PATH = REPO_ROOT / "news_categorization/modeling/inference.py"

spec = importlib.util.spec_from_file_location(
    "project_inference", INFERENCE_PATH
)

if spec is None or spec.loader is None:
    raise ImportError(f"Cannot load inference module: {INFERENCE_PATH}")

inference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(inference)


# --------------------------------------------------
# FIXTURES
# --------------------------------------------------

@pytest.fixture
def label_mappings():
    return {
        "category_level_1": {
            "sport": 1,
            "politics": 2,
        },
        "category_level_2": {
            "football": 10,
            "government": 20,
        },
    }


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

def test_load_params(tmp_path):
    params_file = tmp_path / "params.yaml"

    params_file.write_text(
        "paths:\n  models: models\n",
        encoding="utf-8",
    )

    assert inference.load_params(params_file) == {
        "paths": {"models": "models"}
    }


def test_resolve_relative_path(tmp_path, monkeypatch):
    monkeypatch.setattr(inference, "ROOT", tmp_path)

    result = inference.resolve_path("models/model.pkl")

    assert result == tmp_path / "models/model.pkl"


def test_resolve_absolute_path(tmp_path):
    result = inference.resolve_path(str(tmp_path))

    assert result == tmp_path


# --------------------------------------------------
# NORMALIZATION
# --------------------------------------------------

@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "<p>BREAKING&nbsp;News!</p> "
            "Visit https://example.com/story and www.example.org. "
            "Score: 2-1.",
            "breaking news visit and score 2 1",
        ),
        (
            "COVID-19 in 2026",
            "covid 19 in 2026",
        ),
        (
            "  Hello,\n\tWORLD!!! ",
            "hello world",
        ),
        (
            None,
            "",
        ),
        (
            "",
            "",
        ),
    ],
)
def test_normalize_text(text, expected):
    assert inference.normalize_text(text) == expected


# --------------------------------------------------
# ARTIFACT LOADING
# --------------------------------------------------

def test_load_model(tmp_path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    model = {"name": "test_model"}

    with (models_dir / "knn.pkl").open("wb") as file:
        pickle.dump(model, file)

    loaded_model, bert_dir = inference.load_model(
        "knn",
        {"paths": {"models": str(models_dir)}},
    )

    assert loaded_model == model
    assert bert_dir is None


def test_load_model_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="Model not found"):
        inference.load_model(
            "knn",
            {"paths": {"models": str(tmp_path)}},
        )


def test_load_vectorizers(tmp_path):
    title_path = tmp_path / "title.pkl"
    content_path = tmp_path / "content.pkl"

    title_vectorizer = {"name": "title"}
    content_vectorizer = {"name": "content"}

    for path, vectorizer in (
        (title_path, title_vectorizer),
        (content_path, content_vectorizer),
    ):
        with path.open("wb") as file:
            pickle.dump(vectorizer, file)

    result = inference.load_vectorizers({
        "paths": {
            "title_vectorizer": str(title_path),
            "content_vectorizer": str(content_path),
        }
    })

    assert result == (title_vectorizer, content_vectorizer)


def test_load_label_mappings(tmp_path):
    mappings = {
        "category_level_1": {"sport": 1},
        "category_level_2": {"football": 10},
    }

    mapping_path = tmp_path / "label_mappings.json"

    mapping_path.write_text(
        json.dumps(mappings),
        encoding="utf-8",
    )

    result = inference.load_label_mappings(
        {
            "paths": {
                "label_mappings": str(mapping_path)
            }
        },
        model_type="knn",
    )

    assert result == mappings


# --------------------------------------------------
# LABEL DECODING
# --------------------------------------------------

def test_decode_prediction(label_mappings):
    prediction = np.array([1, 10])

    result = inference.decode_prediction(
        prediction,
        label_mappings,
    )

    assert result == ("sport", "football")


@pytest.mark.parametrize(
    "prediction",
    [
        [99, 10],
        [1, 99],
    ],
)
def test_decode_unknown_class(prediction, label_mappings):
    with pytest.raises(ValueError, match="Unknown encoded class"):
        inference.decode_prediction(
            prediction,
            label_mappings,
        )


# --------------------------------------------------
# PREDICTION PIPELINE
# --------------------------------------------------

def test_predict_text(monkeypatch, label_mappings):

    class FakeVectorizer:
        def __init__(self, features):
            self.features = features
            self.received_text = None

        def transform(self, texts):
            self.received_text = texts
            return csr_matrix([self.features])

    class FakeModel:
        def predict(self, features):
            self.received_features = features
            return np.array([[1, 10]])

    title_vectorizer = FakeVectorizer([1, 2])
    content_vectorizer = FakeVectorizer([3])

    model = FakeModel()

    monkeypatch.setattr(
        inference,
        "load_params",
        lambda params_file=None: {},
    )

    monkeypatch.setattr(
        inference,
        "load_model",
        lambda model_type, params: (model, None),
    )

    monkeypatch.setattr(
        inference,
        "load_vectorizers",
        lambda params: (
            title_vectorizer,
            content_vectorizer,
        ),
    )

    monkeypatch.setattr(
        inference,
        "load_label_mappings",
        lambda params, model_type, bert_dir=None: label_mappings,
    )

    result = inference.predict_text(
        title="<b>THURAM</b> injury!",
        content="Visit https://example.com and score 2-1!",
        model_type="knn",
    )

    # Check normalized inputs.
    assert title_vectorizer.received_text == ["thuram injury"]

    assert content_vectorizer.received_text == [
        "visit and score 2 1"
    ]

    # Check feature concatenation.
    assert isspmatrix_csr(model.received_features)

    np.testing.assert_array_equal(
        model.received_features.toarray(),
        [[1, 2, 3]],
    )

    # Check decoded predictions.
    assert result == ("sport", "football")


def test_predict_unsupported_model():
    with pytest.raises(ValueError, match="Unsupported model"):
        inference.predict_text(
            title="Test title",
            content="Test content",
            model_type="unsupported",
        )