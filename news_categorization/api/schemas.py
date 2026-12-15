from typing import Literal

from pydantic import BaseModel, Field


# --------------------------------------------------
# REQUEST
# --------------------------------------------------

class PredictionRequest(BaseModel):
    model_type: Literal[
        "logistic_regression",
        "random_forest",
        "knn",
        "bert",
    ]

    title: str = ""
    content: str = ""


# --------------------------------------------------
# RESPONSE
# --------------------------------------------------

class AlternativeClass(BaseModel):
    label: str
    probability: float = Field(ge=0.0, le=1.0)


class CategoryPrediction(BaseModel):
    label: str
    probability: float = Field(ge=0.0, le=1.0)
    alternatives: list[AlternativeClass]


class PredictionResponse(BaseModel):
    model_type: str

    category_level_1: CategoryPrediction
    category_level_2: CategoryPrediction


from pydantic import BaseModel
from typing import Literal


# --------------------------------------------------
# MODELS
# --------------------------------------------------

class ModelStatus(BaseModel):
    name: str
    loaded: bool


class ModelsResponse(BaseModel):
    models: list[ModelStatus]
    vectorizers_loaded: bool


# --------------------------------------------------
# BATCH PREDICTION
# --------------------------------------------------

class ArticleInput(BaseModel):
    title: str
    content: str


class BatchPredictionRequest(BaseModel):
    model_type: Literal[
        "logistic_regression",
        "random_forest",
        "knn",
        "bert",
    ]

    articles: list[ArticleInput]


class BatchPredictionResponse(BaseModel):
    model_type: str
    predictions: list[PredictionResponse]