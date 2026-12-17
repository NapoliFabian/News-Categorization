import argparse
import json
import pickle
from pathlib import Path

import dagshub
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt

from mlflow.tracking import MlflowClient
from scipy import sparse
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, recall_score
)


def repo_root():
    for path in Path(__file__).resolve().parents:
        if (path / "dvc.yaml").exists():
            return path
    raise FileNotFoundError("Repository root not found.")


def load_params(root):
    with open(root / "params.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def resolve(root, path):
    path = Path(path)
    return path if path.is_absolute() else root / path


def experiment_name(model_type, params):
    if model_type == "bert_uncased":
        return "experiment_bert"

    tfidf = params["featurization"]
    return (
        f"{model_type}_"
        f"title{tfidf['title_max_features']}_"
        f"content{tfidf['content_max_features']}"
    )


def init_mlflow():
    dagshub.init(
        repo_owner="NapoliFabian",
        repo_name="News-Categorization",
        mlflow=True,
    )


def load_model(model_type, source, root, params):

    if source not in ("local", "mlflow"):
        raise ValueError(f"Unknown model source: {source}")

    # 1. Resolve local model path
    model_path = None

    if source == "local":
        models_dir = resolve(
            root,
            params["paths"].get("models", "models")
        )
        model_path = models_dir / f"{model_type}.pkl"

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Local model not found: {model_path}"
            )

    # 2. Find the associated MLflow training run
    experiment = experiment_name(model_type, params)
    mlflow.set_experiment(experiment)

    client = MlflowClient()
    exp = client.get_experiment_by_name(experiment)

    runs = client.search_runs(
        experiment_ids=[exp.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=10,
    )

    target_run_name = (
        "train_bert"
        if model_type == "bert_uncased"
        else experiment
    )

    run = next(
        (
            r for r in runs
            if r.data.tags.get("mlflow.runName") == target_run_name
        ),
        None,
    )

    if run is None:
        raise ValueError(
            f"No training run found for {model_type}."
        )

    # 3. Load model from the selected source
    if source == "local":
        with model_path.open("rb") as file:
            model = pickle.load(file)
    else:
        uri = f"runs:/{run.info.run_id}/model"
        model = mlflow.sklearn.load_model(uri)

    return model, run.info.run_id


def level_metrics(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def joint_metrics(y_true, y_pred):
    true_pairs = np.array([f"{a}_{b}" for a, b in y_true])
    pred_pairs = np.array([f"{a}_{b}" for a, b in y_pred])

    return {
        "exact_accuracy": float(accuracy_score(true_pairs, pred_pairs)),
        "recall_macro": float(recall_score(true_pairs, pred_pairs, average="macro", zero_division=0)),
        "exact_recall_weighted": float(recall_score(true_pairs, pred_pairs, average="weighted", zero_division=0)),
        "exact_f1_macro": float(f1_score(true_pairs, pred_pairs, average="macro", zero_division=0)),
        "exact_f1_weighted": float(f1_score(true_pairs, pred_pairs, average="weighted", zero_division=0)),
    }


def save_reports(metrics, y_true, y_pred, output_dir, model_type):
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    labels = ["Accuracy", "Recall weighted", "F1 weighted"]
    values = [
        [metrics["category_level_1"]["accuracy"], metrics["category_level_1"]["recall_weighted"], metrics["category_level_1"]["f1_weighted"]],
        [metrics["category_level_2"]["accuracy"], metrics["category_level_2"]["recall_weighted"], metrics["category_level_2"]["f1_weighted"]],
        [metrics["joint_exact"]["exact_accuracy"], metrics["joint_exact"]["exact_recall_weighted"], metrics["joint_exact"]["exact_f1_weighted"]],
    ]

    x, width = np.arange(len(labels)), 0.25
    fig, ax = plt.subplots(figsize=(9, 5))

    for offset, row, name in zip((-width, 0, width), values, ("Level 1", "Level 2", "Joint exact")):
        bars = ax.bar(x + offset, row, width, label=name)
        for bar in bars:
            ax.annotate(
                f"{bar.get_height():.3f}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8,
            )

    ax.set_title(f"Evaluation metrics - {model_type}")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(x, labels)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "metrics_summary.png", dpi=150)
    plt.close(fig)

    for index, level in enumerate(("level_1", "level_2")):
        true, pred = y_true[:, index], y_pred[:, index]
        classes, counts = np.unique(true, return_counts=True)

        if len(classes) > 20:
            classes = np.sort(classes[np.argsort(counts)[-20:]])
            keep = np.isin(true, classes) & np.isin(pred, classes)
            true, pred = true[keep], pred[keep]
        else:
            classes = np.unique(np.concatenate((true, pred)))

        matrix = confusion_matrix(true, pred, labels=classes)
        fig, ax = plt.subplots(figsize=(8, 7))
        image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
        fig.colorbar(image, ax=ax)
        ax.set_title(f"Confusion matrix - {level}")
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_xticks(np.arange(len(classes)), classes, rotation=45)
        ax.set_yticks(np.arange(len(classes)), classes)
        fig.tight_layout()
        fig.savefig(output_dir / f"confusion_matrix_{level}.png", dpi=150)
        plt.close(fig)


def log_evaluation(metrics, output_dir, model_type, params, run_id):

    with mlflow.start_run(run_id=run_id):

        mlflow.log_param(
            "evaluation.n_test_samples",
            metrics["n_test_samples"],
        )

        for section in ("category_level_1", "category_level_2", "joint_exact"):

            mlflow.log_metrics({
                f"evaluation.{section}.{key}": value
                for key, value in metrics[section].items()
            })

        mlflow.log_artifacts(
            str(output_dir),
            artifact_path="evaluation_report",
        )


def run_evaluation(model_type, source, root, params):
    init_mlflow()
    model, run_id = load_model(model_type, source, root, params)

    if model_type == "bert_uncased":
        cfg = params.get("training", {}).get("bert", {})
        test_csv = resolve(root, cfg.get("test_csv", "data/interim/test.csv"))
        data = pd.read_csv(test_csv)

        required = {"title", "content", "category_level_1", "category_level_2"}
        if not required.issubset(data.columns):
            raise ValueError(f"Missing columns: {required - set(data.columns)}")

        artifact_dir = Path(model.artifact_dir)
        if not artifact_dir.is_absolute():
            artifact_dir = root / artifact_dir

        with open(artifact_dir / "label_mappings.json", encoding="utf-8") as file:
            mappings = json.load(file)

        y1 = data["category_level_1"].astype(str).map(mappings["category_level_1"])
        y2 = data["category_level_2"].astype(str).map(mappings["category_level_2"])

        if y1.isna().any() or y2.isna().any():
            raise ValueError("Unknown labels in test dataset.")

        y1, y2 = y1.to_numpy(dtype=np.int64), y2.to_numpy(dtype=np.int64)
        y_true = np.column_stack((y1, y2))
        y_pred = np.asarray(model.predict(data[["title", "content"]]))

    else:
        features_dir = resolve(root, params["paths"]["processed"])
        x_test = sparse.load_npz(features_dir / "x_test.npz")
        y1 = np.load(features_dir / "y_test_l1.npy")
        y2 = np.load(features_dir / "y_test_l2.npy")
        y_true = np.column_stack((y1, y2))
        y_pred = np.asarray(model.predict(x_test))

    if y_pred.shape != y_true.shape:
        raise ValueError(f"Expected predictions {y_true.shape}, got {y_pred.shape}.")

    metrics = {
        "model_name": model_type,
        "model_source": source,
        "n_test_samples": len(y_true),
        "category_level_1": level_metrics(y1, y_pred[:, 0]),
        "category_level_2": level_metrics(y2, y_pred[:, 1]),
        "joint_exact": joint_metrics(y_true, y_pred),
    }

    output_dir = resolve(root, params["paths"].get("reports", "reports/models")) / model_type
    save_reports(metrics, y_true, y_pred, output_dir, model_type)
    log_evaluation(metrics, output_dir, model_type, params, run_id)

    print("\n=== Evaluation results ===")
    for name, section in (("Level 1", "category_level_1"), ("Level 2", "category_level_2")):
        result = metrics[section]
        print(f"{name} -> Acc: {result['accuracy']:.4f} | Recall: {result['recall_weighted']:.4f} | F1: {result['f1_weighted']:.4f}")

    result = metrics["joint_exact"]
    print(f"Joint Exact -> Acc: {result['exact_accuracy']:.4f} | Recall: {result['exact_recall_weighted']:.4f} | F1: {result['exact_f1_weighted']:.4f}")
    print(f"\nReports saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained news classification model.")
    parser.add_argument(
        "--model-type",
        required=True,
        choices=["logistic_regression", "random_forest", "knn", "bert_uncased"],
    )
    parser.add_argument("--source", choices=["local", "mlflow"], default="local")
    args = parser.parse_args()

    root = repo_root()
    run_evaluation(args.model_type, args.source, root, load_params(root))


if __name__ == "__main__":
    main()