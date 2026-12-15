import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

from news_categorization.models import bert


# ============================================================
# Test components
# ============================================================


class FakeTokenizer:
    """Lightweight tokenizer supporting paired (title, content) inputs."""

    def __call__(self, titles, contents=None, max_length=4, **kwargs):
        if isinstance(titles, str):
            titles = [titles]

        batch_size = len(titles)

        return {
            "input_ids": torch.ones((batch_size, max_length), dtype=torch.long),
            "attention_mask": torch.ones((batch_size, max_length), dtype=torch.long),
            "token_type_ids": torch.zeros((batch_size, max_length), dtype=torch.long),
        }

    def save_pretrained(self, output_dir):
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "tokenizer.txt").touch()


class FakeEncoder(nn.Module):
    """Small encoder replacing the pretrained BERT model."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=8)
        self.embedding = nn.Embedding(10, 8)

    def forward(self, input_ids, attention_mask, token_type_ids):
        hidden = self.embedding(input_ids % 10)

        return SimpleNamespace(
            pooler_output=hidden[:, 0, :],
            last_hidden_state=hidden,
        )


class FakePredictorModel(nn.Module):
    """Simple model for inference tests."""

    def forward(self, input_ids, attention_mask, token_type_ids):
        batch_size = input_ids.shape[0]

        return (
            torch.zeros(batch_size, 2),
            torch.zeros(batch_size, 2),
        )


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def sample_dataframe():
    return pd.DataFrame(
        {
            "title": [
                "Match report",
                "Election day",
                "League final",
                "Senate vote",
            ],
            "content": [
                "Football news",
                "Politics news",
                "Football match",
                "Politics election",
            ],
            "category_level_1": [
                "Sports",
                "Politics",
                "Sports",
                "Politics",
            ],
            "category_level_2": [
                "Football",
                "Elections",
                "Football",
                "Elections",
            ],
        }
    )


@pytest.fixture
def tokenizer():
    return FakeTokenizer()


# ============================================================
# NewsDataset
# ============================================================


def test_news_dataset(tokenizer):
    """Test paired tokenization (title + content) and label retrieval."""
    dataset = bert.NewsDataset(
        titles=["Match report", "Election day"],
        contents=["Football news", "Politics news"],
        labels_l1=[0, 1],
        labels_l2=[1, 0],
        tokenizer=tokenizer,
        max_length=4,
    )

    sample = dataset[0]

    assert len(dataset) == 2
    assert sample["input_ids"].shape == (4,)
    assert sample["attention_mask"].shape == (4,)
    assert sample["token_type_ids"].shape == (4,)
    assert sample["y_l1"].item() == 0
    assert sample["y_l2"].item() == 1


# ============================================================
# BertClassifier
# ============================================================


def test_bert_classifier():
    """Test the two classification heads with token_type_ids."""
    with patch.object(
        bert.AutoModel,
        "from_pretrained",
        return_value=FakeEncoder(),
    ):
        model = bert.BertClassifier(
            pretrained_name="fake-bert",
            num_classes_l1=3,
            num_classes_l2=5,
            dropout=0.1,
        )

    input_ids = torch.ones((4, 8), dtype=torch.long)
    attention_mask = torch.ones((4, 8), dtype=torch.long)
    token_type_ids = torch.zeros((4, 8), dtype=torch.long)

    logits_l1, logits_l2 = model(input_ids, attention_mask, token_type_ids)

    assert logits_l1.shape == (4, 3)
    assert logits_l2.shape == (4, 5)


# ============================================================
# _load_data
# ============================================================


def test_load_data(sample_dataframe, tmp_path):
    """Test CSV loading of title/content and label encoding."""
    csv_path = tmp_path / "train.csv"
    sample_dataframe.to_csv(csv_path, index=False)

    titles, contents, y_l1, y_l2, map_l1, map_l2 = bert._load_data(csv_path)

    assert len(titles) == 4
    assert len(contents) == 4

    assert np.array_equal(y_l1, [1, 0, 1, 0])
    assert np.array_equal(y_l2, [1, 0, 1, 0])

    assert map_l1 == {"Politics": 0, "Sports": 1}
    assert map_l2 == {"Elections": 0, "Football": 1}


# ============================================================
# BertPredictor
# ============================================================


def test_bert_predictor(tmp_path, tokenizer):
    """Test inference on a DataFrame and batch processing."""
    artifact_dir = tmp_path / "bert"
    artifact_dir.mkdir()

    config = {
        "pretrained_model_name": "fake-bert",
        "num_classes_l1": 2,
        "num_classes_l2": 2,
        "max_length": 4,
        "dropout": 0.1,
    }

    with (artifact_dir / "bert_config.json").open("w", encoding="utf-8") as file:
        json.dump(config, file)

    predictor = bert.BertPredictor(
        artifact_dir=artifact_dir,
        test_csv=tmp_path / "test.csv",
        batch_size=2,
    )

    input_df = pd.DataFrame(
        {
            "title": ["Title 1", "Title 2", "Title 3"],
            "content": ["News 1", "News 2", "News 3"],
        }
    )

    with (
        patch.object(
            bert.AutoTokenizer,
            "from_pretrained",
            return_value=tokenizer,
        ),
        patch.object(
            bert,
            "BertClassifier",
            return_value=FakePredictorModel(),
        ),
        patch.object(bert.torch, "load", return_value={}),
        patch.object(bert.torch.cuda, "is_available", return_value=False),
    ):
        predictions = predictor.predict(input_df)

    assert predictions.shape == (3, 2)


def test_bert_predictor_invalid_input(tmp_path):
    """Test validation when BertPredictor receives non-DataFrame or missing columns."""
    predictor = bert.BertPredictor(
        artifact_dir=tmp_path / "bert",
        test_csv=tmp_path / "missing_test.csv",
    )

    with pytest.raises(FileNotFoundError, match="Test CSV not found"):
        predictor.predict(None)

    with pytest.raises(ValueError, match="requires a DataFrame"):
        predictor.predict(["Raw string list"])

    with pytest.raises(ValueError, match=r"Missing columns: \['title'\]"):
        predictor.predict(pd.DataFrame({"content": ["Only content"]}))


# ============================================================
# train_bert_model
# ============================================================


def test_train_bert_model(sample_dataframe, tokenizer, tmp_path):
    """Test training and generation of BERT artifacts."""
    repo_root = tmp_path / "project"
    data_dir = repo_root / "data" / "interim"
    data_dir.mkdir(parents=True)

    train_csv = data_dir / "train.csv"
    sample_dataframe.to_csv(train_csv, index=False)

    models_dir = tmp_path / "models"

    params = {
        "training": {
            "bert": {
                "pretrained_model_name": "fake-bert",
                "max_length": 4,
                "batch_size": 2,
                "epochs": 1,
                "use_class_weights": False,
                "train_csv": str(train_csv),
                "test_csv": str(data_dir / "test.csv"),
            }
        }
    }

    with (
        patch.object(bert.dagshub, "init"),
        patch.object(bert.mlflow, "set_experiment"),
        patch.object(bert.mlflow, "start_run", return_value=MagicMock()),
        patch.object(bert.mlflow, "log_params"),
        patch.object(bert.mlflow, "log_metrics"),
        patch.object(
            bert.AutoTokenizer,
            "from_pretrained",
            return_value=tokenizer,
        ),
        patch.object(
            bert.AutoModel,
            "from_pretrained",
            return_value=FakeEncoder(),
        ),
        patch.object(bert.torch.cuda, "is_available", return_value=False),
        patch.object(bert.pickle, "dump"),
    ):
        result = bert.train_bert_model(
            repo_root=repo_root,
            models_dir=models_dir,
            loaded_params=params,
        )

    artifact_dir = models_dir / bert.MODEL_NAME

    assert result == models_dir / f"{bert.MODEL_NAME}.pkl"
    assert (artifact_dir / "model_weights.pt").exists()
    assert (artifact_dir / "tokenizer" / "tokenizer.txt").exists()
    assert (artifact_dir / "bert_config.json").exists()
    assert (artifact_dir / "label_mappings.json").exists()

    with (artifact_dir / "label_mappings.json").open(encoding="utf-8") as file:
        mappings = json.load(file)

    assert mappings["category_level_1"] == {
        "Politics": 0,
        "Sports": 1,
    }
    assert mappings["category_level_2"] == {
        "Elections": 0,
        "Football": 1,
    }