"""BERT classifier for hierarchical news categorization (two output levels)."""

import json
from pathlib import Path
import pickle

import dagshub
import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer


MODEL_NAME = "bert_uncased"
EXPERIMENT_NAME = "experiment_bert"
RUN_NAME = "train_bert"


# --------------------------------------------------
# DATASET
# --------------------------------------------------

class NewsDataset(Dataset):
    def __init__(self, titles, contents, labels_l1, labels_l2, tokenizer, max_length):
        self.titles = titles
        self.contents = contents
        self.labels_l1 = torch.tensor(labels_l1, dtype=torch.long)
        self.labels_l2 = torch.tensor(labels_l2, dtype=torch.long)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.titles)

    def __getitem__(self, index):
        encoded = self.tokenizer(
            self.titles[index],
            self.contents[index],
            max_length=self.max_length,
            truncation="only_second",
            padding="max_length",
            return_tensors="pt",
        )

        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "token_type_ids": encoded["token_type_ids"].squeeze(0),
            "y_l1": self.labels_l1[index],
            "y_l2": self.labels_l2[index],
        }


# --------------------------------------------------
# MODEL
# --------------------------------------------------

class BertClassifier(nn.Module):
    def __init__(self, pretrained_name, num_classes_l1, num_classes_l2, dropout):
        super().__init__()

        self.encoder = AutoModel.from_pretrained(pretrained_name)

        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)

        self.head_l1 = nn.Linear(hidden_size, num_classes_l1)
        self.head_l2 = nn.Linear(hidden_size, num_classes_l2)

    def forward(self, input_ids, attention_mask, token_type_ids):
        output = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

        pooled = output.pooler_output

        if pooled is None:
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (output.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(
                min=1e-9
            )

        pooled = self.dropout(pooled)

        return self.head_l1(pooled), self.head_l2(pooled)


# --------------------------------------------------
# PREDICTOR
# --------------------------------------------------

class BertPredictor:
    """BERT predictor with cached artifacts and probability output."""

    def __init__(self, artifact_dir, test_csv, batch_size=32):

        self.artifact_dir = Path(artifact_dir)
        self.test_csv = Path(test_csv)
        self.batch_size = batch_size

        self.config = None
        self.device = None
        self.tokenizer = None
        self.model = None

    # --------------------------------------------------
    # ARTIFACT LOADING
    # --------------------------------------------------

    def _load_artifacts(self):

        if self.model is not None:
            return

        with open(
            self.artifact_dir / "bert_config.json",
            encoding="utf-8",
        ) as file:
            self.config = json.load(file)

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            self.artifact_dir / "tokenizer"
        )

        self.model = BertClassifier(
            self.config["pretrained_model_name"],
            self.config["num_classes_l1"],
            self.config["num_classes_l2"],
            self.config["dropout"],
        ).to(self.device)

        self.model.load_state_dict(
            torch.load(
                self.artifact_dir / "model_weights.pt",
                map_location=self.device,
                weights_only=True,
            )
        )

        self.model.eval()

    # --------------------------------------------------
    # INPUT
    # --------------------------------------------------

    def _texts(self, data):

        if data is None:

            if not self.test_csv.exists():
                raise FileNotFoundError(
                    f"Test CSV not found: {self.test_csv}"
                )

            data = pd.read_csv(self.test_csv)

        if not isinstance(data, pd.DataFrame):
            raise ValueError(
                "BERT prediction requires a DataFrame containing title and content."
            )

        required = {"title", "content"}
        missing = required - set(data.columns)

        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")

        titles = data["title"].fillna("").astype(str).tolist()
        contents = data["content"].fillna("").astype(str).tolist()

        return titles, contents

    # --------------------------------------------------
    # PROBABILITIES
    # --------------------------------------------------

    @torch.inference_mode()
    def predict_proba(self, data=None):

        titles, contents = self._texts(data)

        self._load_artifacts()

        probabilities_l1 = []
        probabilities_l2 = []

        for start in range(0, len(titles), self.batch_size):

            end = start + self.batch_size

            batch = self.tokenizer(
                titles[start:end],
                contents[start:end],
                max_length=self.config["max_length"],
                truncation="only_second",
                padding="max_length",
                return_tensors="pt",
            )

            logits_l1, logits_l2 = self.model(
                batch["input_ids"].to(self.device),
                batch["attention_mask"].to(self.device),
                batch["token_type_ids"].to(self.device),
            )

            probabilities_l1.append(
                torch.softmax(logits_l1, dim=1).cpu().numpy()
            )

            probabilities_l2.append(
                torch.softmax(logits_l2, dim=1).cpu().numpy()
            )

        if not titles:
            return (
                np.empty((0, self.config["num_classes_l1"])),
                np.empty((0, self.config["num_classes_l2"])),
            )

        return (
            np.concatenate(probabilities_l1),
            np.concatenate(probabilities_l2),
        )

    # --------------------------------------------------
    # PREDICTIONS
    # --------------------------------------------------

    def predict(self, data=None):

        probabilities_l1, probabilities_l2 = self.predict_proba(data)

        if len(probabilities_l1) == 0:
            return np.empty((0, 2), dtype=np.int64)

        return np.column_stack((
            probabilities_l1.argmax(axis=1),
            probabilities_l2.argmax(axis=1),
        ))

    # --------------------------------------------------
    # PICKLE SUPPORT
    # --------------------------------------------------

    def __getstate__(self):

        state = self.__dict__.copy()

        for key in ("config", "device", "tokenizer", "model"):
            state[key] = None

        return state


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

def _load_data(csv_path):
    if not csv_path.exists():
        raise FileNotFoundError(f"Training CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    required = {
        "title",
        "content",
        "category_level_1",
        "category_level_2",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {sorted(missing)}")

    titles = df["title"].fillna("").astype(str).tolist()
    contents = df["content"].fillna("").astype(str).tolist()

    classes_l1 = sorted(df["category_level_1"].astype(str).unique())
    classes_l2 = sorted(df["category_level_2"].astype(str).unique())

    map_l1 = {label: index for index, label in enumerate(classes_l1)}
    map_l2 = {label: index for index, label in enumerate(classes_l2)}

    y_l1 = df["category_level_1"].astype(str).map(map_l1).to_numpy(np.int64)
    y_l2 = df["category_level_2"].astype(str).map(map_l2).to_numpy(np.int64)

    return titles, contents, y_l1, y_l2, map_l1, map_l2


# --------------------------------------------------
# CLASS WEIGHTS
# --------------------------------------------------

def _class_weights(labels, n_classes, device):
    counts = np.bincount(labels, minlength=n_classes).astype(np.float32)
    weights = counts.sum() / (n_classes * np.maximum(counts, 1.0))
    weights /= weights.mean()

    return torch.tensor(weights, dtype=torch.float32, device=device)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

def _read_config(params):
    train = params.get("training", {})
    cfg = train.get("bert", {})

    return {
        "pretrained_model_name": cfg.get("pretrained_model_name", "bert-base-uncased"),
        "max_length": int(cfg.get("max_length", 256)),
        "batch_size": int(cfg.get("batch_size", 16)),
        "epochs": int(cfg.get("epochs", 3)),
        "learning_rate": float(cfg.get("learning_rate", 2e-5)),
        "weight_decay": float(cfg.get("weight_decay", 0.01)),
        "dropout": float(cfg.get("dropout", 0.2)),
        "label_smoothing_l1": float(cfg.get("label_smoothing_l1", 0.0)),
        "label_smoothing_l2": float(cfg.get("label_smoothing_l2", 0.05)),
        "loss_weight_l1": float(cfg.get("loss_weight_l1", 1.0)),
        "loss_weight_l2": float(cfg.get("loss_weight_l2", 1.0)),
        "use_class_weights": bool(cfg.get("use_class_weights", True)),
        "random_state": int(train.get("random_state", 42)),
    }


# --------------------------------------------------
# TRAINING
# --------------------------------------------------

def train_bert_model(repo_root: Path, models_dir: Path, loaded_params: dict) -> Path:
    """Train BERT, log metrics to MLflow and save inference artifacts."""

    dagshub.init(
        repo_owner="NapoliFabian",
        repo_name="News-Categorization",
        mlflow=True,
    )

    mlflow.set_experiment(EXPERIMENT_NAME)

    train_cfg = loaded_params.get("training", {}).get("bert", {})

    train_csv = Path(
        train_cfg.get("train_csv", repo_root / "data/interim/train.csv")
    )

    test_csv = Path(
        train_cfg.get("test_csv", repo_root / "data/interim/test.csv")
    )

    titles, contents, y_l1, y_l2, map_l1, map_l2 = _load_data(train_csv)

    cfg = _read_config(loaded_params)

    torch.manual_seed(cfg["random_state"])
    np.random.seed(cfg["random_state"])

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg["random_state"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(cfg["pretrained_model_name"])

    dataset = NewsDataset(
        titles,
        contents,
        y_l1,
        y_l2,
        tokenizer,
        cfg["max_length"],
    )

    loader = DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,
    )

    model = BertClassifier(
        cfg["pretrained_model_name"],
        len(map_l1),
        len(map_l2),
        cfg["dropout"],
    ).to(device)

    weights_l1 = (
        _class_weights(y_l1, len(map_l1), device)
        if cfg["use_class_weights"]
        else None
    )

    weights_l2 = (
        _class_weights(y_l2, len(map_l2), device)
        if cfg["use_class_weights"]
        else None
    )

    loss_l1 = nn.CrossEntropyLoss(
        weights_l1,
        label_smoothing=cfg["label_smoothing_l1"],
    )

    loss_l2 = nn.CrossEntropyLoss(
        weights_l2,
        label_smoothing=cfg["label_smoothing_l2"],
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["learning_rate"],
        weight_decay=cfg["weight_decay"],
    )

    models_dir = Path(models_dir)
    artifact_dir = models_dir / MODEL_NAME
    artifact_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / f"{MODEL_NAME}.pkl"

    with mlflow.start_run(run_name=RUN_NAME):
        mlflow.log_params({
            f"training.bert.{key}": value
            for key, value in cfg.items()
        })

        mlflow.log_params({
            "n_samples": len(titles),
            "n_classes_l1": len(map_l1),
            "n_classes_l2": len(map_l2),
        })

        print(
            f"Training BERT on {device}: "
            f"{len(titles)} samples, {cfg['epochs']} epochs"
        )

        for epoch in range(1, cfg["epochs"] + 1):
            model.train()
            totals = np.zeros(3, dtype=np.float64)

            progress = tqdm(
                loader,
                desc=f"Epoch {epoch}/{cfg['epochs']}",
                unit="batch",
            )

            for batch in progress:
                ids = batch["input_ids"].to(device)
                mask = batch["attention_mask"].to(device)
                token_types = batch["token_type_ids"].to(device)

                target_l1 = batch["y_l1"].to(device)
                target_l2 = batch["y_l2"].to(device)

                optimizer.zero_grad()

                logits_l1, logits_l2 = model(ids, mask, token_types)

                current_l1 = loss_l1(logits_l1, target_l1)
                current_l2 = loss_l2(logits_l2, target_l2)

                total = (
                    cfg["loss_weight_l1"] * current_l1
                    + cfg["loss_weight_l2"] * current_l2
                )

                total.backward()
                optimizer.step()

                values = np.array([
                    current_l1.item(),
                    current_l2.item(),
                    total.item(),
                ])

                totals += values
                progress.set_postfix(loss=f"{values[2]:.4f}")

            averages = totals / max(len(loader), 1)

            mlflow.log_metrics(
                {
                    "train.loss_l1": averages[0],
                    "train.loss_l2": averages[1],
                    "train.loss_total": averages[2],
                },
                step=epoch,
            )

            print(
                f"Epoch {epoch}/{cfg['epochs']} - "
                f"L1: {averages[0]:.4f} | "
                f"L2: {averages[1]:.4f} | "
                f"Total: {averages[2]:.4f}"
            )

        # Save model weights and tokenizer.
        torch.save(
            model.state_dict(),
            artifact_dir / "model_weights.pt",
        )

        tokenizer.save_pretrained(artifact_dir / "tokenizer")

        with open(
            artifact_dir / "bert_config.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                {
                    **cfg,
                    "num_classes_l1": len(map_l1),
                    "num_classes_l2": len(map_l2),
                },
                file,
                indent=2,
            )

        with open(
            artifact_dir / "label_mappings.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                {
                    "category_level_1": map_l1,
                    "category_level_2": map_l2,
                },
                file,
                indent=2,
            )

        predictor = BertPredictor(
            artifact_dir,
            test_csv,
            batch_size=max(cfg["batch_size"] * 2, 16),
        )

        with open(model_path, "wb") as file:
            pickle.dump(predictor, file)

    print(f"BERT model saved to: {model_path}")

    return model_path