import argparse
import json
import pickle
from pathlib import Path

import dagshub
import matplotlib.pyplot as plt
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
import yaml
from scipy import sparse
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)


BERT_MODEL_TYPES = {"bert", "bert_base", "bert-base-uncased"}


def get_default_repo_root() -> Path:
    """Resolve repository root assuming this script lives in <root>/news_categorization/modeling."""
    return Path(__file__).resolve().parents[2]


def load_yaml_params(params_path: Path) -> dict:
    """Load parameters from params.yaml if present."""
    if params_path.exists():
        with open(params_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def load_model_metadata(model_path: Path) -> dict:
    """Load training metadata JSON alongside the model file if available."""
    meta_path = model_path.parent / f"{model_path.stem}_metadata.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def is_bert_model(model_path: Path, metadata: dict) -> bool:
    """Determine whether the target model is a BERT classifier."""
    m_type = str(metadata.get("model_type", "")).strip().lower()
    if m_type in BERT_MODEL_TYPES:
        return True
    stem_prefix = model_path.stem.split("_TFIDF_", maxsplit=1)[0].strip().lower()
    if stem_prefix in BERT_MODEL_TYPES:
        return True
    return (model_path.parent / model_path.stem / "label_mappings.json").exists()


def infer_features_dir(model_path: Path, repo_root: Path) -> Path:
    """Infer processed feature directory from model filename if not explicitly provided."""
    stem = model_path.stem
    if "_TFIDF_" in stem:
        suffix = "TFIDF_" + stem.split("_TFIDF_", maxsplit=1)[1]
        candidate = repo_root / "data" / "processed" / suffix
        if candidate.exists():
            return candidate
    return repo_root / "data" / "processed" / "TFIDF_5000"


def resolve_experiment_context(
    model_path: Path,
    features_dir: Path,
    metadata: dict,
    config: dict,
) -> tuple[str, str, str, str]:
    """Resolve model_type, tfidf_dim, lemmatizer, and MLflow experiment name."""
    model_type = metadata.get("model_type")
    if not model_type:
        stem = model_path.stem
        model_type = stem.split("_TFIDF_", maxsplit=1)[0] if "_TFIDF_" in stem else stem
    model_type = str(model_type).strip().lower()

    model_type = str(model_type).strip().lower()

# BERT does not use TF-IDF features or lemmatization
    if is_bert_model(model_path, metadata):
        return model_type, "none", "none", f"experiment_{model_type}"
    tfidf_dim = metadata.get("tfidf_dimension")
    if not tfidf_dim:
        feat_name = features_dir.name
        if "_" in feat_name and feat_name.split("_")[-1].isdigit():
            tfidf_dim = feat_name.split("_")[-1]
        elif "tfidf_max_features" in config.get("featurization", {}):
            tfidf_dim = str(config["featurization"]["tfidf_max_features"])
        else:
            tfidf_dim = feat_name
    tfidf_dim = str(tfidf_dim)

    eval_cfg = config.get("evaluation", {})
    if eval_cfg.get("lemmatizer"):
        lemmatizer = str(eval_cfg["lemmatizer"]).strip().lower()
    elif model_type in BERT_MODEL_TYPES:
        lemmatizer = "none"
    elif metadata.get("lemmatizer"):
        lemmatizer = str(metadata["lemmatizer"]).strip().lower()
    elif config.get("normalization", {}).get("lemmatizer"):
        lemmatizer = str(config["normalization"]["lemmatizer"]).strip().lower()
    else:
        lemmatizer = "wordnet"

    experiment_name = f"experiment_{model_type}_tfidf_{tfidf_dim}_lemma:{lemmatizer}"
    return model_type, tfidf_dim, lemmatizer, experiment_name


def find_latest_train_run_id(experiment_name: str, train_run_name: str) -> str | None:
    """Find the most recent MLflow run ID matching train_run_name inside experiment_name."""
    try:
        client = MlflowClient()
        experiment = client.get_experiment_by_name(experiment_name)
        if experiment is None:
            return None

        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string=f'tags.mlflow.runName = "{train_run_name}"',
            order_by=["attribute.start_time DESC"],
            max_results=1,
        )
        if runs:
            return runs[0].info.run_id
    except Exception as exc:
        print(f"Warning: could not look up existing training run ({exc}). Creating new eval run.")
    return None


def compute_level_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute accuracy, recall, and F1 metrics for a single category level."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def compute_joint_exact_metrics(y_true_multi: np.ndarray, y_pred_multi: np.ndarray) -> dict[str, float]:
    """Compute exact match accuracy, recall, and F1 across both output levels jointly."""
    exact_acc = float(np.mean(np.all(y_true_multi == y_pred_multi, axis=1)))

    true_pairs = np.array([f"{r[0]}_{r[1]}" for r in y_true_multi])
    pred_pairs = np.array([f"{r[0]}_{r[1]}" for r in y_pred_multi])

    return {
        "exact_accuracy": exact_acc,
        "exact_recall_macro": float(recall_score(true_pairs, pred_pairs, average="macro", zero_division=0)),
        "exact_recall_weighted": float(recall_score(true_pairs, pred_pairs, average="weighted", zero_division=0)),
        "exact_f1_macro": float(f1_score(true_pairs, pred_pairs, average="macro", zero_division=0)),
        "exact_f1_weighted": float(f1_score(true_pairs, pred_pairs, average="weighted", zero_division=0)),
    }


def load_aligned_bert_test_data(
    model_path: Path,
    metadata: dict,
    config: dict,
    features_dir: Path,
    repo_root: Path,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict]:
    """Load test texts and ground-truth labels aligned to BERT's training label mappings."""
    bert_cfg = config.get("training", {}).get("bert", {})
    test_csv_path = Path(
        metadata.get("source_test_csv")
        or bert_cfg.get("test_csv")
        or (repo_root / "data" / "interim" / "test.csv")
    )
    if not test_csv_path.exists():
        raise FileNotFoundError(f"BERT test CSV not found: {test_csv_path}")

    df_test = pd.read_csv(test_csv_path)
    if "content" not in df_test.columns:
        raise ValueError(f"Expected 'content' column in {test_csv_path}, found: {list(df_test.columns)}")

    artifact_dir = model_path.parent / model_path.stem
    bert_mappings_path = artifact_dir / "label_mappings.json"
    if not bert_mappings_path.exists():
        raise FileNotFoundError(f"BERT label mappings not found at: {bert_mappings_path}")

    with open(bert_mappings_path, "r", encoding="utf-8") as f:
        bert_mappings = json.load(f)

    l1_map = bert_mappings.get("category_level_1", {})
    l2_map = bert_mappings.get("category_level_2", {})

    if "category_level_1" in df_test.columns and "category_level_2" in df_test.columns:
        y_test_l1 = df_test["category_level_1"].astype(str).map(lambda x: l1_map.get(x, -1)).to_numpy(dtype=np.int64)
        y_test_l2 = df_test["category_level_2"].astype(str).map(lambda x: l2_map.get(x, -1)).to_numpy(dtype=np.int64)
        return df_test, y_test_l1, y_test_l2, bert_mappings

    # Fallback if interim test CSV has no raw string category columns: remap processed IDs via processed mappings
    proc_mappings_path = features_dir / "label_mappings.json"
    y_l1_proc = np.load(features_dir / "y_test_l1.npy")
    y_l2_proc = np.load(features_dir / "y_test_l2.npy")
    if not proc_mappings_path.exists():
        return df_test, y_l1_proc, y_l2_proc, bert_mappings

    with open(proc_mappings_path, "r", encoding="utf-8") as f:
        proc_mappings = json.load(f)

    inv_l1_proc = {int(v): str(k) for k, v in proc_mappings.get("category_level_1", {}).items()}
    inv_l2_proc = {int(v): str(k) for k, v in proc_mappings.get("category_level_2", {}).items()}

    y_test_l1 = np.array([l1_map.get(inv_l1_proc.get(int(i), ""), -1) for i in y_l1_proc], dtype=np.int64)
    y_test_l2 = np.array([l2_map.get(inv_l2_proc.get(int(i), ""), -1) for i in y_l2_proc], dtype=np.int64)
    return df_test, y_test_l1, y_test_l2, bert_mappings


def save_metrics_bar_plot(metrics: dict, output_path: Path, model_name: str) -> None:
    """Save a comparison bar chart across category_level_1, category_level_2, and joint exact metrics."""
    labels = ["Accuracy", "Recall (weighted)", "F1 (weighted)"]
    l1_vals = [
        metrics["category_level_1"]["accuracy"],
        metrics["category_level_1"]["recall_weighted"],
        metrics["category_level_1"]["f1_weighted"],
    ]
    l2_vals = [
        metrics["category_level_2"]["accuracy"],
        metrics["category_level_2"]["recall_weighted"],
        metrics["category_level_2"]["f1_weighted"],
    ]
    joint_vals = [
        metrics["joint_exact"]["exact_accuracy"],
        metrics["joint_exact"]["exact_recall_weighted"],
        metrics["joint_exact"]["exact_f1_weighted"],
    ]

    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))
    rects1 = ax.bar(x - width, l1_vals, width, label="Category Level 1")
    rects2 = ax.bar(x, l2_vals, width, label="Category Level 2")
    rects3 = ax.bar(x + width, joint_vals, width, label="Joint Exact Match")

    ax.set_ylabel("Score")
    ax.set_title(f"Evaluation Metrics Summary - {model_name}")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 1.05)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()

    for rects in (rects1, rects2, rects3):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_confusion_matrix_plot(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
    title: str,
    max_classes: int | None = None,
) -> None:
    """Save a confusion matrix heatmap (optionally restricted to most frequent true classes)."""
    unique_true, counts_true = np.unique(y_true, return_counts=True)
    if max_classes is not None and len(unique_true) > max_classes:
        top_order = np.argsort(counts_true)[::-1][:max_classes]
        labels = np.sort(unique_true[top_order])
        mask = np.isin(y_true, labels) & np.isin(y_pred, labels)
        y_true = y_true[mask]
        y_pred = y_pred[mask]
    else:
        labels = np.sort(np.unique(np.concatenate([y_true, y_pred])))

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax)

    ax.set_title(title)
    ax.set_xlabel("Predicted Label ID")
    ax.set_ylabel("True Label ID")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def log_evaluation_to_mlflow(
    metrics: dict,
    model_report_dir: Path,
    experiment_name: str,
    model_type: str,
    tfidf_dim: str,
    lemmatizer: str,
    attach_to_train_run: bool = True,
) -> None:
    """Log evaluation metrics and artifacts to the training experiment on DagsHub/MLflow."""
    dagshub.init(repo_owner="NapoliFabian", repo_name="News-Categorization", mlflow=True)
    mlflow.set_experiment(experiment_name)

    if model_type in BERT_MODEL_TYPES:
        train_run_name = f"train_{model_type}"
    else:
        train_run_name = f"train_{model_type}_TFIDF_{tfidf_dim}_{lemmatizer}"
    target_run_id = find_latest_train_run_id(experiment_name, train_run_name) if attach_to_train_run else None

    if target_run_id:
        print(f"Attaching evaluation results to training run '{target_run_id}' in '{experiment_name}'...")
        run_ctx = mlflow.start_run(run_id=target_run_id)
    else:
        eval_run_name = f"eval_{metrics['model_name']}_{lemmatizer}"
        print(f"Starting new evaluation run '{eval_run_name}' in '{experiment_name}'...")
        run_ctx = mlflow.start_run(run_name=eval_run_name)

    with run_ctx:
        mlflow.log_params(
            {
                "eval_model_name": metrics["model_name"],
                "n_test_samples": metrics["n_test_samples"],
            }
        )
        for section in ["category_level_1", "category_level_2", "joint_exact"]:
            for metric_name, val in metrics.get(section, {}).items():
                mlflow.log_metric(f"eval.{section}.{metric_name}", float(val))

        mlflow.log_artifacts(str(model_report_dir), artifact_path="evaluation_report")


def run_evaluation(
    model_path: Path,
    features_dir: Path,
    reports_root: Path,
    config: dict | None = None,
    params_path: Path | None = None,
) -> Path:
    """Evaluate trained multi-output model (TF-IDF or BERT) on test set, save reports, and log."""
    repo_root = get_default_repo_root()
    default_params_path = params_path or (repo_root / "params.yaml")
    loaded_config = config if config is not None else load_yaml_params(default_params_path)
    metadata = load_model_metadata(model_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Required model file not found: {model_path}")

    model_type, tfidf_dim, lemmatizer, experiment_name = resolve_experiment_context(
        model_path=model_path,
        features_dir=features_dir,
        metadata=metadata,
        config=loaded_config,
    )

    print(f"Loading trained model from: {model_path}")
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    bert_mode = is_bert_model(model_path, metadata)
    loaded_mappings = None

    if bert_mode:
        df_test, y_test_l1, y_test_l2, loaded_mappings = load_aligned_bert_test_data(
            model_path=model_path,
            metadata=metadata,
            config=loaded_config,
            features_dir=features_dir,
            repo_root=repo_root,
        )
        valid_mask = (y_test_l1 >= 0) & (y_test_l2 >= 0)
        if not np.all(valid_mask):
            print(
                f"Warning: filtering out {int(np.sum(~valid_mask))} test samples with unseen labels in train mapping."
            )
            df_test = df_test.loc[valid_mask].reset_index(drop=True)
            y_test_l1 = y_test_l1[valid_mask]
            y_test_l2 = y_test_l2[valid_mask]

        y_test_multi = np.column_stack([y_test_l1, y_test_l2])
        n_test_samples = int(len(df_test))
        print(f"Running BERT predictions on test set ({n_test_samples} samples)...")
        y_pred_multi = model.predict(df_test)
    else:
        x_test_path = features_dir / "x_test.npz"
        y_test_l1_path = features_dir / "y_test_l1.npy"
        y_test_l2_path = features_dir / "y_test_l2.npy"
        for req_path in [x_test_path, y_test_l1_path, y_test_l2_path]:
            if not req_path.exists():
                raise FileNotFoundError(f"Required input file not found: {req_path}")

        print(f"Loading test features from: {x_test_path}")
        x_test = sparse.load_npz(x_test_path)

        print(f"Loading test labels from: {y_test_l1_path} and {y_test_l2_path}")
        y_test_l1 = np.load(y_test_l1_path)
        y_test_l2 = np.load(y_test_l2_path)
        y_test_multi = np.column_stack([y_test_l1, y_test_l2])
        n_test_samples = int(x_test.shape[0])

        print(f"Running predictions on test set ({n_test_samples} samples)...")
        y_pred_multi = model.predict(x_test)

    if y_pred_multi.ndim != 2 or y_pred_multi.shape[1] != 2:
        raise ValueError(f"Expected multi-output predictions of shape (N, 2), got {y_pred_multi.shape}.")

    y_pred_l1 = y_pred_multi[:, 0]
    y_pred_l2 = y_pred_multi[:, 1]

    metrics = {
        "model_name": model_path.stem,
        "model_path": str(model_path),
        "experiment_name": experiment_name,
        "lemmatizer": lemmatizer,
        "tfidf_dimension": tfidf_dim,
        "n_test_samples": n_test_samples,
        "category_level_1": compute_level_metrics(y_test_l1, y_pred_l1),
        "category_level_2": compute_level_metrics(y_test_l2, y_pred_l2),
        "joint_exact": compute_joint_exact_metrics(y_test_multi, y_pred_multi),
    }

    if loaded_mappings is not None:
        metrics["label_mappings"] = loaded_mappings
    else:
        mappings_path = features_dir / "label_mappings.json"
        if mappings_path.exists():
            with open(mappings_path, "r", encoding="utf-8") as f:
                metrics["label_mappings"] = json.load(f)

    model_report_dir = reports_root / model_path.stem
    model_report_dir.mkdir(parents=True, exist_ok=True)

    metrics_json_path = model_report_dir / "metrics.json"
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    save_metrics_bar_plot(metrics, model_report_dir / "metrics_summary.png", model_path.stem)
    save_confusion_matrix_plot(
        y_test_l1,
        y_pred_l1,
        model_report_dir / "confusion_matrix_level_1.png",
        title=f"Confusion Matrix - Category Level 1 ({model_path.stem})",
    )
    save_confusion_matrix_plot(
        y_test_l2,
        y_pred_l2,
        model_report_dir / "confusion_matrix_level_2_top20.png",
        title=f"Confusion Matrix (Top 20 Classes) - Category Level 2 ({model_path.stem})",
        max_classes=20,
    )

    attach_to_train_run = bool(loaded_config.get("evaluation", {}).get("attach_to_train_run", True))
    log_evaluation_to_mlflow(
        metrics=metrics,
        model_report_dir=model_report_dir,
        experiment_name=experiment_name,
        model_type=model_type,
        tfidf_dim=tfidf_dim,
        lemmatizer=lemmatizer,
        attach_to_train_run=attach_to_train_run,
    )

    print("=== Evaluation Results ===")
    print(
        f"Level 1 -> Acc: {metrics['category_level_1']['accuracy']:.4f} | "
        f"Recall (w): {metrics['category_level_1']['recall_weighted']:.4f} | "
        f"F1 (w): {metrics['category_level_1']['f1_weighted']:.4f}"
    )
    print(
        f"Level 2 -> Acc: {metrics['category_level_2']['accuracy']:.4f} | "
        f"Recall (w): {metrics['category_level_2']['recall_weighted']:.4f} | "
        f"F1 (w): {metrics['category_level_2']['f1_weighted']:.4f}"
    )
    print(
        f"Joint Exact -> Acc: {metrics['joint_exact']['exact_accuracy']:.4f} | "
        f"Recall (w): {metrics['joint_exact']['exact_recall_weighted']:.4f} | "
        f"F1 (w): {metrics['joint_exact']['exact_f1_weighted']:.4f}"
    )
    print(f"Saved evaluation metrics and plots to: {model_report_dir}")

    return model_report_dir


def build_cli_config(args: argparse.Namespace) -> dict:
    """Merge params.yaml with any explicit CLI overrides."""
    config = load_yaml_params(args.params_file)
    config.setdefault("normalization", {})
    config.setdefault("evaluation", {})

    if args.lemmatizer is not None:
        config["evaluation"]["lemmatizer"] = args.lemmatizer
    if args.no_attach_train_run:
        config["evaluation"]["attach_to_train_run"] = False

    return config


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for evaluating a trained multi-output model."""
    repo_root = get_default_repo_root()
    default_model = repo_root / "models" / "logistic_regression_TFIDF_5000.pkl"

    parser = argparse.ArgumentParser(
        description="Evaluate a trained multi-output model on test data, save JSON/plots, and log to MLflow."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=default_model,
        help="Path to the trained model .pkl file.",
    )
    parser.add_argument(
        "--features-dir",
        type=Path,
        default=None,
        help="Directory containing x_test.npz, y_test_l1.npy, and y_test_l2.npy (inferred if omitted).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=repo_root / "reports",
        help="Root directory for evaluation reports (default: <root>/reports).",
    )
    parser.add_argument(
        "--params-file",
        type=Path,
        default=repo_root / "params.yaml",
        help="Optional path to params.yaml.",
    )
    parser.add_argument(
        "--lemmatizer",
        type=str,
        default=None,
        help="Optional lemmatizer override for experiment naming.",
    )
    parser.add_argument(
        "--no-attach-train-run",
        action="store_true",
        help="Create a separate evaluation run instead of attaching metrics/artifacts to the training run.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    repo_root = get_default_repo_root()
    features_dir = args.features_dir or infer_features_dir(args.model_path, repo_root)
    cli_config = build_cli_config(args)

    run_evaluation(
        model_path=args.model_path,
        features_dir=features_dir,
        reports_root=args.reports_dir,
        config=cli_config,
        params_path=args.params_file,
    )