from unittest.mock import Mock

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from news_categorization.api.predictor import Predictor
from news_categorization.modeling import inference


# --------------------------------------------------
# TEST DATA
# --------------------------------------------------

LABEL_MAPPINGS = {
    "category_level_1": {
        f"level1_{i}": i for i in range(7)
    },
    "category_level_2": {
        f"level2_{i}": i for i in range(7)
    },
}


# --------------------------------------------------
# FIXTURES
# --------------------------------------------------

@pytest.fixture
def predictor(monkeypatch):
    params = {
        "models": [
            "logistic_regression",
            "random_forest",
            "knn",
        ],
    }

    monkeypatch.setattr(
        inference,
        "load_params",
        lambda: params,
    )

    monkeypatch.setattr(
        inference,
        "load_label_mappings",
        lambda params: LABEL_MAPPINGS,
    )

    return Predictor()


class FakeVectorizer:

    def __init__(self):
        self.inputs = []

    def transform(self, texts):

        self.inputs.append(texts)

        return csr_matrix([[1.0]])


class FakeClassicModel:

    classes_ = [
        np.arange(7),
        np.arange(7),
    ]

    def predict(self, features):

        return np.array([[0, 1]])

    def predict_proba(self, features):

        return [
            np.array([[0.70, 0.10, 0.08, 0.05, 0.03, 0.02, 0.02]]),
            np.array([[0.05, 0.60, 0.10, 0.08, 0.07, 0.05, 0.05]]),
        ]


class FakeBertModel:

    def __init__(self):
        self.calls = 0

    def predict_proba(self, df):
        self.calls += 1
        return (
            np.array([[0.70, 0.10, 0.08, 0.05, 0.03, 0.02, 0.02]]),
            np.array([[0.05, 0.60, 0.10, 0.08, 0.07, 0.05, 0.05]]),
        )


def test_predict_empty_input(predictor):
    """Check that an empty title and content are rejected."""

    with pytest.raises(
        ValueError,
        match="cannot both be empty",
    ):
        predictor.predict(
            model_type="logistic_regression",
            title="   ",
            content="",
        )

    assert predictor.models == {}
    assert predictor.vectorizers is None


# --------------------------------------------------
# CATEGORY RESULT
# --------------------------------------------------

def test_build_category_result(predictor):
    """Check label decoding and selection of the top five alternatives."""

    result = predictor.build_category_result(
        predicted_id=0,
        class_ids=np.arange(7),
        probabilities=[0.70, 0.10, 0.08, 0.05, 0.03, 0.02, 0.02],
        mapping=LABEL_MAPPINGS["category_level_1"],
    )

    assert result.label == "level1_0"
    assert result.probability == pytest.approx(0.70)

    assert len(result.alternatives) == 5

    assert [
        alternative.label
        for alternative in result.alternatives
    ] == [
        "level1_1",
        "level1_2",
        "level1_3",
        "level1_4",
        "level1_5",
    ]


def test_build_category_result_unknown_class(predictor):
    """Check that an unknown predicted class raises ValueError."""

    with pytest.raises(ValueError, match="Unknown predicted class"):
        predictor.build_category_result(
            predicted_id=99,
            class_ids=[0, 1],
            probabilities=[0.8, 0.2],
            mapping=LABEL_MAPPINGS["category_level_1"],
        )


def test_build_category_result_missing_probability(predictor):
    """Check that a prediction without a corresponding probability is rejected."""

    with pytest.raises(ValueError, match="Missing probability"):
        predictor.build_category_result(
            predicted_id=1,
            class_ids=[0],
            probabilities=[1.0],
            mapping=LABEL_MAPPINGS["category_level_1"],
        )


# --------------------------------------------------
# CLASSIC MODELS
# --------------------------------------------------

def test_predict_classic_and_cache(predictor, monkeypatch):
    """Check classic model predictions and caching of model artifacts."""

    model = FakeClassicModel()

    title_vectorizer = FakeVectorizer()
    content_vectorizer = FakeVectorizer()

    load_model = Mock(return_value=model)
    load_vectorizers = Mock(
        return_value=(title_vectorizer, content_vectorizer)
    )

    monkeypatch.setattr(inference, "load_model", load_model)
    monkeypatch.setattr(inference, "load_vectorizers", load_vectorizers)

    monkeypatch.setattr(
        inference,
        "normalize_text",
        lambda text: f"normalized_{text}",
    )

    # First prediction: model and vectorizers are loaded.
    result = predictor.predict(
        model_type="logistic_regression",
        title="Test title",
        content="Test content",
    )

    # Second prediction: cached artifacts are reused.
    predictor.predict(
        model_type="logistic_regression",
        title="Another title",
        content="Another content",
    )

    # Check that artifacts were loaded only once.
    load_model.assert_called_once_with(
        "logistic_regression",
        predictor.params,
    )

    load_vectorizers.assert_called_once_with(predictor.params)

    # Check that title and content are normalized and transformed separately.
    assert title_vectorizer.inputs == [
        ["normalized_Test title"],
        ["normalized_Another title"],
    ]

    assert content_vectorizer.inputs == [
        ["normalized_Test content"],
        ["normalized_Another content"],
    ]

    # Check hierarchical predictions.
    assert result.model_type == "logistic_regression"

    assert result.category_level_1.label == "level1_0"
    assert result.category_level_2.label == "level2_1"

    assert len(result.category_level_1.alternatives) == 5
    assert len(result.category_level_2.alternatives) == 5


# --------------------------------------------------
# BERT
# --------------------------------------------------

def test_predict_bert_and_cache(predictor, monkeypatch):
    """Check BERT predictions, probability conversion, and model caching."""

    bert_model = FakeBertModel()
    load_model = Mock(return_value=bert_model)
    monkeypatch.setattr(inference, "load_model", load_model)

    # First prediction: BERT model is loaded and cached.
    result = predictor.predict(
        model_type="bert_uncased",
        title="Test title",
        content="Test content",
    )

    # Second prediction: the cached model is reused.
    predictor.predict(
        model_type="bert_uncased",
        title="Another title",
        content="Another content",
    )

    load_model.assert_called_once_with(
        "bert_uncased",
        predictor.params,
    )

    assert bert_model.calls == 2

    # Check predicted labels.
    assert result.model_type == "bert_uncased"
    assert result.category_level_1.label == "level1_0"
    assert result.category_level_2.label == "level2_1"

    # Check that probabilities are generated and alternatives are returned.
    assert 0 < result.category_level_1.probability <= 1
    assert 0 < result.category_level_2.probability <= 1

    assert len(result.category_level_1.alternatives) == 5
    assert len(result.category_level_2.alternatives) == 5


def test_get_models_status(predictor):
    """Check that model loading status reflects the current cache."""

    status = predictor.get_models_status()

    assert all(
        not model["loaded"]
        for model in status["models"]
    )

    assert status["vectorizers_loaded"] is False

    # Simulate loaded models.
    predictor.models["logistic_regression"] = Mock()
    predictor.models["bert_uncased"] = Mock()
    predictor.vectorizers = (Mock(), Mock())

    status = predictor.get_models_status()

    loaded_models = {
        model["name"]: model["loaded"]
        for model in status["models"]
    }

    assert loaded_models["logistic_regression"] is True
    assert loaded_models["random_forest"] is False
    assert loaded_models["knn"] is False
    assert loaded_models["bert_uncased"] is True

    assert status["vectorizers_loaded"] is True


def test_predict_voting(predictor, monkeypatch):
    """Check ensemble voting across classic models and BERT."""

    classic_model = FakeClassicModel()
    bert_model = FakeBertModel()

    def fake_load_model(model_type, params):
        if model_type == "bert_uncased":
            return bert_model
        return classic_model

    monkeypatch.setattr(inference, "load_model", fake_load_model)
    monkeypatch.setattr(
        inference,
        "load_vectorizers",
        lambda params: (FakeVectorizer(), FakeVectorizer()),
    )
    monkeypatch.setattr(
        inference,
        "normalize_text",
        lambda text: text,
    )

    result = predictor.predict(
        model_type="voting",
        title="Test title",
        content="Test content",
    )

    assert result.model_type == "voting"
    assert result.category_level_1.label == "level1_0"
    assert result.category_level_2.label == "level2_1"
    assert len(result.category_level_1.alternatives) == 5
    assert len(result.category_level_2.alternatives) == 5


def test_predict_batch(predictor):
    """Check that batch prediction processes every article."""

    predictor.predict = Mock(
        side_effect=["prediction_1", "prediction_2"]
    )

    articles = [
        ("First title", "First content"),
        ("Second title", "Second content"),
    ]

    results = predictor.predict_batch(
        model_type="logistic_regression",
        articles=articles,
    )

    assert results == ["prediction_1", "prediction_2"]
    assert predictor.predict.call_count == 2

    predictor.predict.assert_any_call(
        model_type="logistic_regression",
        title="First title",
        content="First content",
    )

    predictor.predict.assert_any_call(
        model_type="logistic_regression",
        title="Second title",
        content="Second content",
    )


def test_predict_batch_empty(predictor):
    """Check that an empty batch raises ValueError."""

    with pytest.raises(
        ValueError,
        match="At least one article must be provided",
    ):
        predictor.predict_batch(
            model_type="logistic_regression",
            articles=[],
        )