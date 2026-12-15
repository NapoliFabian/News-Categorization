from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from news_categorization.modeling import inference

from .schemas import (
    AlternativeClass,
    CategoryPrediction,
    PredictionResponse,
)


ROOT = inference.ROOT
TOP_K = 5


class Predictor:


    @property
    def supported_models(self) -> list[str]:
        """Return classic models from params.yaml plus BERT."""

        return self.params["models"] + ["bert"]


    def __init__(self):
        self.params = inference.load_params()

        self.mappings = inference.load_label_mappings(
            self.params
        )

        self.models = {}
        self.vectorizers = None
        self.bert_backend = None

    # --------------------------------------------------
    # CLASS LABEL DECODING
    # --------------------------------------------------

    @staticmethod
    def _inverse_mapping(mapping: dict) -> dict:
        return {
            int(class_id): label
            for label, class_id in mapping.items()
        }

    def build_category_result(
        self,
        predicted_id,
        class_ids,
        probabilities,
        mapping,
    ) -> CategoryPrediction:

        inverse = self._inverse_mapping(mapping)

        predicted_id = int(predicted_id)

        probability_by_class = {
            int(class_id): float(probability)
            for class_id, probability in zip(
                class_ids,
                probabilities,
            )
        }

        if predicted_id not in inverse:
            raise ValueError(
                f"Unknown predicted class: {predicted_id}"
            )

        if predicted_id not in probability_by_class:
            raise ValueError(
                f"Missing probability for class: {predicted_id}"
            )

        alternatives = []

        ranked_classes = sorted(
            probability_by_class.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        for class_id, probability in ranked_classes:

            if class_id == predicted_id:
                continue

            if class_id not in inverse:
                continue

            alternatives.append(
                AlternativeClass(
                    label=inverse[class_id],
                    probability=probability,
                )
            )

            if len(alternatives) == TOP_K:
                break

        return CategoryPrediction(
            label=inverse[predicted_id],
            probability=probability_by_class[predicted_id],
            alternatives=alternatives,
        )

    # --------------------------------------------------
    # CLASSIC MODELS
    # --------------------------------------------------

    def _load_classic_artifacts(self, model_type: str):

        if model_type not in self.models:

            self.models[model_type] = inference.load_model(
                model_type,
                self.params,
            )

        if self.vectorizers is None:

            self.vectorizers = inference.load_vectorizers(
                self.params
            )

        return self.models[model_type], self.vectorizers

    def predict_classic(
        self,
        title: str,
        content: str,
        model_type: str,
    ) -> PredictionResponse:

        model, vectorizers = self._load_classic_artifacts(
            model_type
        )

        title_vectorizer, content_vectorizer = vectorizers

        # Normalize input.
        title = inference.normalize_text(title)
        content = inference.normalize_text(content)

        # TF-IDF transformation.
        title_features = title_vectorizer.transform([title])
        content_features = content_vectorizer.transform([content])

        # Combine features.
        from scipy.sparse import hstack

        features = hstack(
            [title_features, content_features],
            format="csr",
        )

        # Predictions.
        predictions = np.asarray(model.predict(features))[0]

        # Probabilities for both classification levels.
        if not hasattr(model, "predict_proba"):
            raise RuntimeError(
                f"{model_type} does not support predict_proba."
            )

        probabilities = model.predict_proba(features)

        if not isinstance(probabilities, (list, tuple)):
            raise RuntimeError(
                "Expected two probability arrays from the "
                "multi-output classifier."
            )

        if len(probabilities) != 2:
            raise RuntimeError(
                "Expected probabilities for two classification levels."
            )

        # Classes associated with each probability array.
        classes = getattr(model, "classes_", None)

        if classes is None or len(classes) != 2:
            estimators = getattr(model, "estimators_", None)

            if estimators is None or len(estimators) != 2:
                raise RuntimeError(
                    "Cannot retrieve classes from the model."
                )

            classes = [
                estimator.classes_
                for estimator in estimators
            ]

        # Decode predictions and alternatives.
        l1 = self.build_category_result(
            predicted_id=predictions[0],
            class_ids=classes[0],
            probabilities=probabilities[0][0],
            mapping=self.mappings["category_level_1"],
        )

        l2 = self.build_category_result(
            predicted_id=predictions[1],
            class_ids=classes[1],
            probabilities=probabilities[1][0],
            mapping=self.mappings["category_level_2"],
        )

        return PredictionResponse(
            model_type=model_type,
            category_level_1=l1,
            category_level_2=l2,
        )

    # --------------------------------------------------
    # BERT
    # --------------------------------------------------

    def _load_bert(self):

        if self.bert_backend is None:

            from .bert_backend import BertBackend

            self.bert_backend = BertBackend(
                params=self.params,
                mappings=self.mappings,
            )

        return self.bert_backend

    def predict_bert(
        self,
        title: str,
        content: str,
    ) -> PredictionResponse:

        backend = self._load_bert()

        logits_l1, logits_l2 = backend.predict(
            title,
            content,
        )

        # Convert logits into probabilities.
        probabilities_l1 = torch.softmax(
            logits_l1,
            dim=-1,
        )[0].cpu().numpy()

        probabilities_l2 = torch.softmax(
            logits_l2,
            dim=-1,
        )[0].cpu().numpy()

        # Predicted class IDs.
        prediction_l1 = int(np.argmax(probabilities_l1))
        prediction_l2 = int(np.argmax(probabilities_l2))

        l1 = self.build_category_result(
            predicted_id=prediction_l1,
            class_ids=np.arange(len(probabilities_l1)),
            probabilities=probabilities_l1,
            mapping=self.mappings["category_level_1"],
        )

        l2 = self.build_category_result(
            predicted_id=prediction_l2,
            class_ids=np.arange(len(probabilities_l2)),
            probabilities=probabilities_l2,
            mapping=self.mappings["category_level_2"],
        )

        return PredictionResponse(
            model_type="bert",
            category_level_1=l1,
            category_level_2=l2,
        )

    # --------------------------------------------------
    # MAIN PREDICTION
    # --------------------------------------------------

    def predict(
        self,
        model_type: str,
        title: str,
        content: str,
    ) -> PredictionResponse:

        if not title.strip() and not content.strip():
            raise ValueError(
                "Title and content cannot both be empty."
            )

        if model_type not in self.supported_models:
            raise ValueError(f"Unsupported model: {model_type}")
        if model_type == "bert":

            return self.predict_bert(
                title,
                content,
            )

        return self.predict_classic(
            title,
            content,
            model_type,
        )

    # --------------------------------------------------
    # MODEL STATUS
    # --------------------------------------------------

    def get_models_status(self) -> dict:
        """Return supported models and their current loading status."""

        return {
            "models": [
                {
                    "name": model_type,
                    "loaded": (
                        self.bert_backend is not None
                        if model_type == "bert"
                        else model_type in self.models
                    ),
                }
                for model_type in self.supported_models
            ],
            "vectorizers_loaded": self.vectorizers is not None,
        }


    # --------------------------------------------------
    # BATCH PREDICTION
    # --------------------------------------------------

    def predict_batch(
        self,
        model_type: str,
        articles: list[tuple[str, str]],
    ) -> list[PredictionResponse]:
        """Generate predictions for multiple articles."""

        if not articles:
            raise ValueError("At least one article must be provided.")

        return [
            self.predict(
                model_type=model_type,
                title=title,
                content=content,
            )
            for title, content in articles
        ]