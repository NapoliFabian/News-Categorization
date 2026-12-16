"""
API tests for the News Categorization application.

These tests verify the main API endpoints, application lifecycle,
request validation, prediction responses, and error handling.

The Predictor is mocked to isolate the API from the actual ML models.
This allows us to test the API behavior without loading model artifacts
or performing real predictions.
"""

from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from http import HTTPStatus

import news_categorization.api.app as app_module


# --------------------------------------------------
# MOCK RESPONSE
# --------------------------------------------------

# Simulated prediction returned by the Predictor.
# It reproduces the structure of the actual API response.

PREDICTION = {
    "model_type": "logistic_regression",
    "category_level_1": {
        "label": "sport",
        "probability": 0.80,
        "alternatives": [
            {"label": "politics", "probability": 0.10},
            {"label": "science and technology", "probability": 0.04},
            {"label": "society", "probability": 0.03},
            {"label": "labour", "probability": 0.02},
            {"label": "human interest", "probability": 0.01},
        ],
    },
    "category_level_2": {
        "label": "sport event",
        "probability": 0.75,
        "alternatives": [
            {"label": "football", "probability": 0.10},
            {"label": "basketball", "probability": 0.06},
            {"label": "sport achievement", "probability": 0.04},
            {"label": "disciplinary action in sport", "probability": 0.03},
            {"label": "other sport", "probability": 0.02},
        ],
    },
}


# --------------------------------------------------
# FIXTURE
# --------------------------------------------------

@pytest.fixture
def api_client(monkeypatch):

    # Replace the real Predictor with a mock to avoid loading ML models.
    predictor = Mock()

    monkeypatch.setattr(
        app_module,
        "Predictor",
        lambda: predictor,
    )

    with TestClient(
        app_module.app,
        raise_server_exceptions=False,
    ) as client:

        yield client, predictor


# --------------------------------------------------
# ROOT ENDPOINT
# --------------------------------------------------

def test_home(api_client):
    """Check that the root endpoint returns the API information."""

    client, _ = api_client

    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["application"] == "News Categorization API"
    assert data["status"] == "running"

    assert "/predict" in data["endpoints"]["predict"]
    assert "/docs" in data["endpoints"]["documentation"]

    assert "logistic_regression" in data["supported_models"]
    assert "random_forest" in data["supported_models"]
    assert "knn" in data["supported_models"]
    assert "bert_uncased" in data["supported_models"]



# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

def test_predict_success(api_client):
    """Check that a valid request returns the expected prediction."""

    client, predictor = api_client

    predictor.predict.return_value = PREDICTION

    response = client.post(
        "/predict",
        json={
            "model_type": "logistic_regression",
            "title": "Inter wins against Milan",
            "content": "Inter secured an important victory.",
        },
    )

    assert response.status_code == 200
    assert response.json() == PREDICTION

    predictor.predict.assert_called_once_with(
        model_type="logistic_regression",
        title="Inter wins against Milan",
        content="Inter secured an important victory.",
    )


def test_predict_invalid_request(api_client):
    """Check that invalid input is rejected before reaching the Predictor."""

    client, predictor = api_client

    response = client.post(
        "/predict",
        json={
            "model_type": "unknown_model",
            "title": "Test title",
            "content": "Test content",
        },
    )

    assert response.status_code == 422
    predictor.predict.assert_not_called()


# --------------------------------------------------
# ERROR HANDLING
# --------------------------------------------------

def test_predict_value_error(api_client):
    """Check that ValueError exceptions are translated into HTTP 422."""

    client, predictor = api_client

    predictor.predict.side_effect = ValueError("Unsupported model")

    response = client.post(
        "/predict",
        json={
            "model_type": "logistic_regression",
            "title": "Test title",
            "content": "Test content",
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"] == "Unsupported model"


def test_predict_file_not_found(api_client):
    """Check that missing model artifacts produce HTTP 503."""

    client, predictor = api_client

    predictor.predict.side_effect = FileNotFoundError("Model not found")

    response = client.post(
        "/predict",
        json={
            "model_type": "bert",
            "title": "Test title",
            "content": "Test content",
        },
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Model not found"


def test_predict_unexpected_error(api_client):
    """Check that unexpected exceptions produce a generic HTTP 500 response."""

    client, predictor = api_client

    #predictro fails to run ( removed or other )
    predictor.predict.side_effect = RuntimeError("Unexpected failure")

    response = client.post(
        "/predict",
        json={
            "model_type": "logistic_regression",
            "title": "Test title",
            "content": "Test content",
        },
    )

def test_predict_response(api_client):
    """Check that the API returns a valid prediction response."""

    client, predictor = api_client
    predictor.predict.return_value = PREDICTION

    response = client.post(
        "/predict",
        json={
            "model_type": "logistic_regression",
            "title": "Inter wins against Milan",
            "content": "Inter secured an important victory.",
        },
    )

    assert response.status_code == HTTPStatus.OK

    data = response.json()

    assert data["model_type"] == "logistic_regression"

    assert "category_level_1" in data
    assert "category_level_2" in data

    assert "label" in data["category_level_1"]
    assert "probability" in data["category_level_1"]

    assert "label" in data["category_level_2"]
    assert "probability" in data["category_level_2"]

    assert len(data["category_level_1"]["alternatives"]) == 5
    assert len(data["category_level_2"]["alternatives"]) == 5

# --------------------------------------------------
# MODELS ENDPOINT
# --------------------------------------------------

def test_get_models(api_client):
    """Check that the API returns the supported models and loading status."""

    client, predictor = api_client

    expected = {
        "models": [
            {"name": "logistic_regression", "loaded": False},
            {"name": "random_forest", "loaded": False},
            {"name": "knn", "loaded": False},
            {"name": "bert", "loaded": False},
        ],
        "vectorizers_loaded": False,
    }

    predictor.get_models_status.return_value = expected

    response = client.get("/models")

    assert response.status_code == 200
    assert response.json() == expected

    predictor.get_models_status.assert_called_once()


# --------------------------------------------------
# BATCH PREDICTION
# --------------------------------------------------
def test_predict_batch_empty(api_client):
    """Check that an empty batch is rejected."""

    client, predictor = api_client

    predictor.predict_batch.side_effect = ValueError(
        "At least one article must be provided."
    )

    response = client.post(
        "/predict/batch",
        json={
            "model_type": "logistic_regression",
            "articles": [],
        },
    )

    assert response.status_code == 422

    assert response.json()["detail"] == (
        "At least one article must be provided."
    )
    
def test_predict_batch_success(api_client):
    """Check that multiple articles receive individual predictions."""

    client, predictor = api_client

    predictor.predict_batch.return_value = [
        PREDICTION,
        PREDICTION,
    ]

    response = client.post(
        "/predict/batch",
        json={
            "model_type": "logistic_regression",
            "articles": [
                {
                    "title": "Inter wins against Milan",
                    "content": "Inter secured an important victory.",
                },
                {
                    "title": "New scientific discovery",
                    "content": "Researchers announced an important discovery.",
                },
            ],
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["model_type"] == "logistic_regression"
    assert len(data["predictions"]) == 2

    assert data["predictions"][0] == PREDICTION
    assert data["predictions"][1] == PREDICTION

    predictor.predict_batch.assert_called_once_with(
        model_type="logistic_regression",
        articles=[
            (
                "Inter wins against Milan",
                "Inter secured an important victory.",
            ),
            (
                "New scientific discovery",
                "Researchers announced an important discovery.",
            ),
        ],
    )