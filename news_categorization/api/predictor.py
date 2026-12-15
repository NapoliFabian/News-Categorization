from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from scipy.sparse import hstack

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
        """Return classic models from params.yaml plus BERT and ensemble voting."""

        return self.params["models"] + ["bert_uncased", "voting"]

    @property
    def voting_models(self) -> list[str]:
        """Return all individual models participating in voting."""

        return self.params["models"] + ["bert_uncased"]

    def __init__(self):
        self.params = inference.load_params()

        self.mappings = inference.load_label_mappings(
            self.params
        )

        self.models = {}
        self.vectorizers = None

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

        if "bert_uncased" not in self.models:

            self.models["bert_uncased"] = inference.load_model(
                "bert_uncased",
                self.params,
            )

        return self.models["bert_uncased"]

    @staticmethod
    def _to_probabilities(scores) -> np.ndarray:
        tensor = torch.as_tensor(scores, dtype=torch.float32)
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        row_sums = tensor.sum(dim=-1)
        if not torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-2):
            tensor = torch.softmax(tensor, dim=-1)
        return tensor[0].detach().cpu().numpy()

    def predict_bert(
        self,
        title: str,
        content: str,
    ) -> PredictionResponse:

        model = self._load_bert()
        df = pd.DataFrame(
            [{"title": title or "", "content": content or ""}]
        )

        if hasattr(model, "predict_proba"):
            raw_l1, raw_l2 = model.predict_proba(df)
            probabilities_l1 = self._to_probabilities(raw_l1)
            probabilities_l2 = self._to_probabilities(raw_l2)
            prediction_l1 = int(np.argmax(probabilities_l1))
            prediction_l2 = int(np.argmax(probabilities_l2))
        else:
            preds = np.asarray(model.predict(df))[0]
            prediction_l1 = int(preds[0])
            prediction_l2 = int(preds[1])
            n_l1 = len(self.mappings["category_level_1"])
            n_l2 = len(self.mappings["category_level_2"])
            probabilities_l1 = np.eye(n_l1, dtype=np.float32)[prediction_l1]
            probabilities_l2 = np.eye(n_l2, dtype=np.float32)[prediction_l2]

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
            model_type="bert_uncased",
            category_level_1=l1,
            category_level_2=l2,
        )

    # --------------------------------------------------
    # VOTING ENSEMBLE
    # --------------------------------------------------

    @staticmethod
    def _combine_level_scores(
        responses: list[PredictionResponse],
        level_attr: str,
        mapping: dict,
        method: str = "soft",
        weights: dict[str, float] | None = None,
    ) -> tuple[int, np.ndarray, np.ndarray]:
        """Aggregate scores across models for a single hierarchy level."""

        class_ids = np.array(
            sorted(int(cid) for cid in mapping.values()),
            dtype=np.int64,
        )
        id_to_idx = {int(cid): idx for idx, cid in enumerate(class_ids)}
        scores = np.zeros(len(class_ids), dtype=np.float64)
        total_weight = 0.0

        for resp in responses:
            weight = float(weights.get(resp.model_type, 1.0)) if weights else 1.0
            if weight <= 0:
                continue

            total_weight += weight
            cat: CategoryPrediction = getattr(resp, level_attr)

            if method == "hard":
                pred_id = int(mapping[cat.label])
                if pred_id in id_to_idx:
                    scores[id_to_idx[pred_id]] += weight
            elif method == "soft":
                # Ricostruisce le probabilità per tutte le classi note
                prob_map = {cat.label: float(cat.probability)}
                for alt in cat.alternatives:
                    prob_map[alt.label] = float(alt.probability)

                for label, cid in mapping.items():
                    cid_int = int(cid)
                    if cid_int in id_to_idx and label in prob_map:
                        scores[id_to_idx[cid_int]] += weight * prob_map[label]
            else:
                raise ValueError(f"Unsupported voting method: {method}")

        if total_weight == 0:
            raise ValueError("Total voting weight must be greater than zero.")

        scores = scores / total_weight
        best_id = int(class_ids[int(np.argmax(scores))])
        return best_id, class_ids, scores

    def predict_voting(
        self,
        title: str,
        content: str,
        models: list[str] | None = None,
        method: str = "soft",
        weights: dict[str, float] | None = None,
    ) -> PredictionResponse:
        """Compute a combined prediction across all (or selected) models."""

        if not title.strip() and not content.strip():
            raise ValueError("Title and content cannot both be empty.")

        selected_models = models or self.voting_models
        responses = [
            self.predict(
                model_type=model_name,
                title=title,
                content=content,
            )
            for model_name in selected_models
        ]

        best_l1, ids_l1, scores_l1 = self._combine_level_scores(
            responses=responses,
            level_attr="category_level_1",
            mapping=self.mappings["category_level_1"],
            method=method,
            weights=weights,
        )

        best_l2, ids_l2, scores_l2 = self._combine_level_scores(
            responses=responses,
            level_attr="category_level_2",
            mapping=self.mappings["category_level_2"],
            method=method,
            weights=weights,
        )

        l1 = self.build_category_result(
            predicted_id=best_l1,
            class_ids=ids_l1,
            probabilities=scores_l1,
            mapping=self.mappings["category_level_1"],
        )

        l2 = self.build_category_result(
            predicted_id=best_l2,
            class_ids=ids_l2,
            probabilities=scores_l2,
            mapping=self.mappings["category_level_2"],
        )

        return PredictionResponse(
            model_type="voting",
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

        if model_type == "voting":
            return self.predict_voting(
                title=title,
                content=content,
            )

        if model_type == "bert_uncased":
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
                        all(m in self.models for m in self.voting_models)
                        if model_type == "voting"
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