import json
import pickle
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer


class InterimNewsDataset(Dataset):
    """Dataset for unnormalized interim news texts with dual hierarchy targets."""

    def __init__(
        self,
        texts: list[str],
        y_l1: np.ndarray,
        y_l2: np.ndarray,
        tokenizer,
        max_length: int = 256,
    ):
        self.texts = texts
        self.y_l1 = torch.tensor(y_l1, dtype=torch.long)
        self.y_l2 = torch.tensor(y_l2, dtype=torch.long)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
            "y_l1": self.y_l1[idx],
            "y_l2": self.y_l2[idx],
        }


class DualHeadBertClassifier(nn.Module):
    """BERT backbone with distinct classification heads for level_1 and level_2."""

    def __init__(
        self,
        pretrained_model_name: str,
        num_classes_l1: int,
        num_classes_l2: int,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(pretrained_model_name)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head_l1 = nn.Linear(hidden_size, num_classes_l1)
        self.head_l2 = nn.Linear(hidden_size, num_classes_l2)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        if getattr(outputs, "pooler_output", None) is not None:
            pooled = outputs.pooler_output
        else:
            mask_expanded = (
                attention_mask.unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
            )
            sum_embeddings = torch.sum(outputs.last_hidden_state * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            pooled = sum_embeddings / sum_mask

        repr_dropped = self.dropout(pooled)
        logits_l1 = self.head_l1(repr_dropped)
        logits_l2 = self.head_l2(repr_dropped)
        return logits_l1, logits_l2


class BertMultiOutputPredictor:
    """Pickle-friendly inference wrapper supporting evaluate.py calls."""

    def __init__(
        self,
        artifact_dir: Path,
        default_test_csv: Path,
        max_length: int = 256,
        batch_size: int = 32,
    ):
        self.artifact_dir = Path(artifact_dir)
        self.default_test_csv = Path(default_test_csv)
        self.max_length = max_length
        self.batch_size = batch_size

    def _extract_texts(self, x_input) -> list[str]:
        if isinstance(x_input, (list, tuple)):
            return [str(t) for t in x_input]
        if isinstance(x_input, pd.DataFrame):
            col = "content" if "content" in x_input.columns else x_input.columns[0]
            return x_input[col].fillna("").astype(str).tolist()
        if self.default_test_csv.exists():
            df_test = pd.read_csv(self.default_test_csv)
            if "content" in df_test.columns:
                return df_test["content"].fillna("").astype(str).tolist()
        raise ValueError(
            f"Cannot extract raw text from input of type {type(x_input)} "
            f"and test CSV not found at {self.default_test_csv}."
        )

    def predict(self, x_input) -> np.ndarray:
        texts = self._extract_texts(x_input)
        meta_path = self.artifact_dir / "bert_config.json"
        with open(meta_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(self.artifact_dir / "tokenizer")
        model = DualHeadBertClassifier(
            pretrained_model_name=cfg["pretrained_model_name"],
            num_classes_l1=int(cfg["num_classes_l1"]),
            num_classes_l2=int(cfg["num_classes_l2"]),
            dropout=float(cfg.get("dropout", 0.2)),
        ).to(device)
        state_dict = torch.load(self.artifact_dir / "model_weights.pt", map_location=device)
        model.load_state_dict(state_dict)
        model.eval()

        preds_l1, preds_l2 = [], []
        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch_texts = texts[start : start + self.batch_size]
                enc = tokenizer(
                    batch_texts,
                    truncation=True,
                    max_length=self.max_length,
                    padding=True,
                    return_tensors="pt",
                )
                input_ids = enc["input_ids"].to(device)
                attention_mask = enc["attention_mask"].to(device)
                logits_l1, logits_l2 = model(input_ids=input_ids, attention_mask=attention_mask)
                preds_l1.append(torch.argmax(logits_l1, dim=-1).cpu().numpy())
                preds_l2.append(torch.argmax(logits_l2, dim=-1).cpu().numpy())

        out_l1 = np.concatenate(preds_l1) if preds_l1 else np.array([], dtype=np.int64)
        out_l2 = np.concatenate(preds_l2) if preds_l2 else np.array([], dtype=np.int64)
        return np.column_stack([out_l1, out_l2])


def compute_class_weights(
    y_indices: np.ndarray,
    num_classes: int,
    device: torch.device,
) -> torch.Tensor:
    """Compute normalized inverse-frequency class weights for imbalanced targets."""
    counts = np.bincount(y_indices, minlength=num_classes).astype(np.float32)
    counts = np.clip(counts, min=1.0)
    weights = counts.sum() / (num_classes * counts)
    weights = weights / np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def fit_bert_model(
    repo_root: Path,
    features_dir: Path,
    models_dir: Path,
    model_type: str,
    experiment_name: str,
    resolved_lemma: str,
    tfidf_dim: str | None,
    loaded_params: dict,
    log_to_mlflow: bool = True,
) -> tuple[Path, Path, dict]:
    """Train bert-base-uncased on interim/train.csv with separate L1 and L2 losses."""
    train_cfg = loaded_params.get("training", {})
    bert_cfg = train_cfg.get("bert", {})

    interim_train_path = Path(
        bert_cfg.get("train_csv", repo_root / "data" / "interim" / "train.csv")
    )
    interim_test_path = Path(
        bert_cfg.get("test_csv", repo_root / "data" / "interim" / "test.csv")
    )
    if not interim_train_path.exists():
        raise FileNotFoundError(f"Interim train CSV not found: {interim_train_path}")

    df_train = pd.read_csv(interim_train_path)
    if "content" not in df_train.columns:
        raise ValueError(
            f"Expected 'content' column in {interim_train_path}, found: {list(df_train.columns)}"
        )
    if "category_level_1" not in df_train.columns or "category_level_2" not in df_train.columns:
        raise ValueError(
            "Expected 'category_level_1' and 'category_level_2' columns in interim train CSV."
        )

    texts = df_train["content"].fillna("").astype(str).tolist()

    # Build deterministic mappings strictly from train split to avoid data leakage
    l1_classes = sorted(df_train["category_level_1"].astype(str).unique().tolist())
    l2_classes = sorted(df_train["category_level_2"].astype(str).unique().tolist())
    l1_to_idx = {label: idx for idx, label in enumerate(l1_classes)}
    l2_to_idx = {label: idx for idx, label in enumerate(l2_classes)}

    y_train_l1 = df_train["category_level_1"].astype(str).map(l1_to_idx).to_numpy(dtype=np.int64)
    y_train_l2 = df_train["category_level_2"].astype(str).map(l2_to_idx).to_numpy(dtype=np.int64)

    num_classes_l1 = len(l1_classes)
    num_classes_l2 = len(l2_classes)

    pretrained_name = str(bert_cfg.get("pretrained_model_name", "bert-base-uncased"))
    max_length = int(bert_cfg.get("max_length", 256))
    batch_size = int(bert_cfg.get("batch_size", 16))
    epochs = int(bert_cfg.get("epochs", 3))
    lr = float(bert_cfg.get("learning_rate", 2e-5))
    weight_decay = float(bert_cfg.get("weight_decay", 0.01))
    dropout = float(bert_cfg.get("dropout", 0.2))
    label_smoothing_l1 = float(bert_cfg.get("label_smoothing_l1", 0.0))
    label_smoothing_l2 = float(bert_cfg.get("label_smoothing_l2", 0.05))
    loss_weight_l1 = float(bert_cfg.get("loss_weight_l1", 1.0))
    loss_weight_l2 = float(bert_cfg.get("loss_weight_l2", 1.0))
    use_class_weights = bool(bert_cfg.get("use_class_weights", True))
    seed = int(train_cfg.get("random_state", 42))

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training '{pretrained_name}' on device: {device} from '{interim_train_path}'")
    print(f"Distributions -> L1: {num_classes_l1} classes | L2: {num_classes_l2} classes")

    tokenizer = AutoTokenizer.from_pretrained(pretrained_name)
    dataset = InterimNewsDataset(texts, y_train_l1, y_train_l2, tokenizer, max_length=max_length)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = DualHeadBertClassifier(
        pretrained_model_name=pretrained_name,
        num_classes_l1=num_classes_l1,
        num_classes_l2=num_classes_l2,
        dropout=dropout,
    ).to(device)

    weight_tensor_l1 = (
        compute_class_weights(y_train_l1, num_classes_l1, device) if use_class_weights else None
    )
    weight_tensor_l2 = (
        compute_class_weights(y_train_l2, num_classes_l2, device) if use_class_weights else None
    )

    criterion_l1 = nn.CrossEntropyLoss(weight=weight_tensor_l1, label_smoothing=label_smoothing_l1)
    criterion_l2 = nn.CrossEntropyLoss(weight=weight_tensor_l2, label_smoothing=label_smoothing_l2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    models_dir.mkdir(parents=True, exist_ok=True)
    # BERT model naming
    stem = "bert_uncased"

    artifact_dir = models_dir / stem
    artifact_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / f"{stem}.pkl"
    metadata_path = models_dir / f"{stem}_metadata.json"

    for epoch in range(1, epochs + 1):
        model.train()
        sum_loss_l1, sum_loss_l2, sum_loss_total = 0.0, 0.0, 0.0
        n_batches = max(len(loader), 1)

        progress_bar = tqdm(
            loader,
            desc=f"Epoch {epoch}/{epochs}",
            unit="batch",
            leave=True,
            mininterval=0.5,
        )

        for batch in progress_bar:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            target_l1 = batch["y_l1"].to(device)
            target_l2 = batch["y_l2"].to(device)

            logits_l1, logits_l2 = model(input_ids=input_ids, attention_mask=attention_mask)
            loss_l1 = criterion_l1(logits_l1, target_l1)
            loss_l2 = criterion_l2(logits_l2, target_l2)
            total_loss = (loss_weight_l1 * loss_l1) + (loss_weight_l2 * loss_l2)

            total_loss.backward()
            optimizer.step()

            loss_l1_val = float(loss_l1.item())
            loss_l2_val = float(loss_l2.item())
            loss_total_val = float(total_loss.item())

            sum_loss_l1 += loss_l1_val
            sum_loss_l2 += loss_l2_val
            sum_loss_total += loss_total_val

            progress_bar.set_postfix(
                loss_l1=f"{loss_l1_val:.4f}",
                loss_l2=f"{loss_l2_val:.4f}",
                loss=f"{loss_total_val:.4f}",
            )

        avg_l1 = sum_loss_l1 / n_batches
        avg_l2 = sum_loss_l2 / n_batches
        avg_total = sum_loss_total / n_batches
        tqdm.write(
            f"Epoch {epoch}/{epochs} completed -> "
            f"Avg Loss L1: {avg_l1:.4f} | Avg Loss L2: {avg_l2:.4f} | Avg Total Loss: {avg_total:.4f}"
        )
        if log_to_mlflow:
            mlflow.log_metrics(
                {
                    "train.loss_l1": avg_l1,
                    "train.loss_l2": avg_l2,
                    "train.loss_total": avg_total,
                },
                step=epoch,
            )

    torch.save(model.state_dict(), artifact_dir / "model_weights.pt")
    tokenizer.save_pretrained(artifact_dir / "tokenizer")

    bert_cfg_payload = {
        "pretrained_model_name": pretrained_name,
        "num_classes_l1": num_classes_l1,
        "num_classes_l2": num_classes_l2,
        "dropout": dropout,
        "max_length": max_length,
        "batch_size": batch_size,
        "epochs": epochs,
        "learning_rate": lr,
        "weight_decay": weight_decay,
        "label_smoothing_l1": label_smoothing_l1,
        "label_smoothing_l2": label_smoothing_l2,
        "loss_weight_l1": loss_weight_l1,
        "loss_weight_l2": loss_weight_l2,
        "use_class_weights": use_class_weights,
        "random_state": seed,
    }
    with open(artifact_dir / "bert_config.json", "w", encoding="utf-8") as f:
        json.dump(bert_cfg_payload, f, indent=2)

    mappings_payload = {
        "category_level_1": l1_to_idx,
        "category_level_2": l2_to_idx,
    }
    with open(artifact_dir / "label_mappings.json", "w", encoding="utf-8") as f:
        json.dump(mappings_payload, f, indent=2)

    predictor = BertMultiOutputPredictor(
        artifact_dir=artifact_dir,
        default_test_csv=interim_test_path,
        max_length=max_length,
        batch_size=max(batch_size * 2, 16),
    )
    with open(model_path, "wb") as f:
        pickle.dump(predictor, f)

    metadata = {
        "model_type": model_type,
        "source_train_csv": str(interim_train_path),
        "source_test_csv": str(interim_test_path),
        "features_dir": str(features_dir),
        "lemmatizer": resolved_lemma,
        "experiment_name": experiment_name,
        "n_samples": int(len(texts)),
        "num_classes_l1": num_classes_l1,
        "num_classes_l2": num_classes_l2,
        "training_params": train_cfg,
    }
    if tfidf_dim is not None:
        metadata["tfidf_dimension"] = tfidf_dim
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    mlflow_params = {
        "model_type": model_type,
        "source_data": str(interim_train_path),
        "lemmatizer": resolved_lemma,
        "n_samples": int(len(texts)),
        "num_classes_l1": num_classes_l1,
        "num_classes_l2": num_classes_l2,
    }
    if tfidf_dim is not None:
        mlflow_params["tfidf_max_features"] = tfidf_dim
    for key, value in bert_cfg_payload.items():
        mlflow_params[f"training.bert.{key}"] = value

    return model_path, metadata_path, mlflow_params