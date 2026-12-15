from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException
import gradio as gr

from ..modeling import inference
from .predictor import Predictor
from .schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ModelsResponse,
    PredictionRequest,
    PredictionResponse,
)
from .ui import build_ui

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
    description="Hierarchical news classification using ML, BERT, and ensemble voting.",
    version="1.0.0",
    lifespan=lifespan,
)


def _available_models() -> list[str]:
    params = inference.load_params()
    classic_models = params.get("models", [])
    return [*classic_models, "bert_uncased", "voting"]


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
            "predict_batch": "/predict/batch",
            "models": "/models",
            "ui": "/ui",
            "documentation": "/docs",
        },
        "supported_models": _available_models(),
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
        return app.state.predictor.predict(
            model_type=request.model_type,
            title=request.title,
            content=request.content,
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


# --------------------------------------------------
# GRADIO UI
# --------------------------------------------------

models = _available_models()

demo = build_ui(
    app=app,
    models=models,
)

app = gr.mount_gradio_app(
    app,
    demo,
    path="/ui",
    footer_links=[],
    run_history=False,
)