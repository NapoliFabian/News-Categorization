from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException

from .predictor import Predictor
from .schemas import (
    PredictionRequest,
    PredictionResponse,
    ModelsResponse,
    BatchPredictionRequest,
    BatchPredictionResponse,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------
# APPLICATION LIFESPAN
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.predictor = Predictor()

    yield

    app.state.predictor = None


# --------------------------------------------------
# APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="News Categorization API",
    description="Hierarchical news classification using ML and BERT.",
    version="1.0.0",
    lifespan=lifespan,
)


# --------------------------------------------------
# ROOT
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "application": "News Categorization API",
        "status": "running",
        "endpoints": {
            "predict": "/predict",
            "documentation": "/docs",
        },
        "supported_models": [
            "logistic_regression",
            "random_forest",
            "knn",
            "bert",
        ],
    }

# --------------------------------------------------
# MODELS
# --------------------------------------------------

@app.get(
    "/models",
    response_model=ModelsResponse,
)
def get_models():

    return app.state.predictor.get_models_status()


# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

@app.post(
    "/predict",
    response_model=PredictionResponse,
)
def predict(request: PredictionRequest):

    try:

        result = app.state.predictor.predict(
            model_type=request.model_type,
            title=request.title,
            content=request.content,
        )

        return result

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    except FileNotFoundError as error:

        raise HTTPException(
            status_code=503,
            detail=str(error),
        ) from error

    except Exception as error:

        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Internal prediction error.",
        ) from error


# --------------------------------------------------
# BATCH PREDICTION
# --------------------------------------------------

@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
)
def predict_batch(request: BatchPredictionRequest):

    try:

        articles = [
            (article.title, article.content)
            for article in request.articles
        ]

        predictions = app.state.predictor.predict_batch(
            model_type=request.model_type,
            articles=articles,
        )

        return BatchPredictionResponse(
            model_type=request.model_type,
            predictions=predictions,
        )

    except ValueError as error:

        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    except FileNotFoundError as error:

        raise HTTPException(
            status_code=503,
            detail=str(error),
        ) from error

    except Exception as error:

        logger.exception("Batch prediction failed")

        raise HTTPException(
            status_code=500,
            detail="Internal prediction error.",
        ) from error