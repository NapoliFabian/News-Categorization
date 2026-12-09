import argparse
import json
from pathlib import Path
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
import yaml

BERT_NAMES = {"bert", "bert_uncased", "bert_base", "bert-base-uncased"}
TEXT_NAMES = BERT_NAMES | {"lstm"}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def load_params(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def is_text_model(model_path: Path) -> bool:
    return (
        model_path.stem.lower() in TEXT_NAMES
        or (model_path.parent / model_path.stem / "label_mappings.json").exists()
    )


def experiment_context(model_path: Path, features_dir: Path, params: dict):
    name = model_path.stem.lower()
    if name in BERT_NAMES:
        return "bert", "none", "none", "experiment_bert", "train_bert"
    if name == "lstm":
        return "lstm", "none", "none", "experiment_lstm_fasttext", "train_lstm"

    feature = features_dir.name
    dimension = feature.rsplit("_", 1)[-1]
    if not dimension.isdigit():
        dimension = str(
            params.get("featurization", {}).get("tfidf_max_features", feature)
        )
    lemmatizer = str(
        params.get("evaluation", {}).get("lemmatizer")
        or params.get("normalization", {}).get("lemmatizer")
        or "wordnet"
    ).lower()
    experiment = f"experiment_{name}_tfidf_{dimension}_lemma:{lemmatizer}"
    run_name = f"train_{name}_TFIDF_{dimension}_{lemmatizer}"
    return name, dimension, lemmatizer, experiment, run_name


def load_text_test_data(model_path: Path, params: dict, root: Path):
    model_name = "bert" if model_path.stem.lower() in BERT_NAMES else "lstm"
    configured = params.get("training", {}).get(model_name, {}).get("test_csv")
    test_csv = (
        Path(configured) if configured else root / "data" / "interim" / "test.csv"
    )
    if not test_csv.is_absolute():
        test_csv = root / test_csv
    if not test_csv.exists():
        raise FileNotFoundError(f"Test CSV not found: {test_csv}")

    frame = pd.read_csv(test_csv)
    required = {"content", "category_level_1", "category_level_2"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns in {test_csv}: {sorted(missing)}")

    mapping_path = model_path.parent / model_path.stem / "label_mappings.json"
    if not mapping_path.exists():
        raise FileNotFoundError(f"Label mappings not found: {mapping_path}")
    with mapping_path.open(encoding="utf-8") as file:
        mappings = json.load(file)

    y1 = (
        frame["category_level_1"]
        .astype(str)
        .map(mappings["category_level_1"])
        .fillna(-1)
        .to_numpy(dtype=np.int64)
    )
    y2 = (
        frame["category_level_2"]
        .astype(str)
        .map(mappings["category_level_2"])
        .fillna(-1)
        .to_numpy(dtype=np.int64)
    )
    valid = (y1 >= 0) & (y2 >= 0)
    if not valid.all():
        print(
            f"Filtering {int((~valid).sum())} test samples with labels unseen during training."
        )
        frame, y1, y2 = frame.loc[valid].reset_index(drop=True), y1[valid], y2[valid]
    if len(frame) == 0:
        raise ValueError(
            "No test samples remain after aligning labels to the model mappings."
        )
    return frame, y1, y2, mappings


def level_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_weighted": float(
            recall_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
    }


def joint_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    true_pairs = np.array([f"{a}_{b}" for a, b in y_true])
    pred_pairs = np.array([f"{a}_{b}" for a, b in y_pred])
    return {
        "exact_accuracy": float(np.mean(np.all(y_true == y_pred, axis=1))),
        "exact_recall_macro": float(
            recall_score(true_pairs, pred_pairs, average="macro", zero_division=0)
        ),
        "exact_recall_weighted": float(
            recall_score(true_pairs, pred_pairs, average="weighted", zero_division=0)
        ),
        "exact_f1_macro": float(
            f1_score(true_pairs, pred_pairs, average="macro", zero_division=0)
        ),
        "exact_f1_weighted": float(
            f1_score(true_pairs, pred_pairs, average="weighted", zero_division=0)
        ),
    }


def save_plots(
    metrics: dict, y_true: np.ndarray, y_pred: np.ndarray, output_dir: Path, name: str
):
    labels = ["Accuracy", "Recall (weighted)", "F1 (weighted)"]
    values = [
        [
            metrics["category_level_1"]["accuracy"],
            metrics["category_level_1"]["recall_weighted"],
            metrics["category_level_1"]["f1_weighted"],
        ],
        [
            metrics["category_level_2"]["accuracy"],
            metrics["category_level_2"]["recall_weighted"],
            metrics["category_level_2"]["f1_weighted"],
        ],
        [
            metrics["joint_exact"]["exact_accuracy"],
            metrics["joint_exact"]["exact_recall_weighted"],
            metrics["joint_exact"]["exact_f1_weighted"],
        ],
    ]
    x, width = np.arange(len(labels)), 0.25
    fig, ax = plt.subplots(figsize=(9, 5))
    for offset, row, label in zip(
        (-width, 0, width), values, ("Level 1", "Level 2", "Joint exact")
    ):
        bars = ax.bar(x + offset, row, width, label=label)
        for bar in bars:
            ax.annotate(
                f"{bar.get_height():.3f}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    ax.set(title=f"Evaluation metrics - {name}", ylabel="Score", ylim=(0, 1.05))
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
        ax.set(
            title=f"Confusion matrix - {level} ({name})",
            xlabel="Predicted label ID",
            ylabel="True label ID",
        )
        ax.set_xticks(
            np.arange(len(classes)), classes, rotation=45, ha="right", fontsize=8
        )
        ax.set_yticks(np.arange(len(classes)), classes, fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / f"confusion_matrix_{level}.png", dpi=150)
        plt.close(fig)


def log_to_mlflow(
    metrics: dict, report_dir: Path, experiment: str, train_run: str, params: dict
):
    import dagshub
    import mlflow

    dagshub.init(
        repo_owner="NapoliFabian", repo_name="News-Categorization", mlflow=True
    )
    mlflow.set_experiment(experiment)
    target_id = None
    if params.get("evaluation", {}).get("attach_to_train_run", True):
        try:
            client = MlflowClient()
            exp = client.get_experiment_by_name(experiment)
            if exp:
                runs = client.search_runs(
                    [exp.experiment_id],
                    filter_string=f'tags.mlflow.runName = "{train_run}"',
                    order_by=["attribute.start_time DESC"],
                    max_results=1,
                )
                if runs:
                    target_id = runs[0].info.run_id
        except Exception as exc:
            print(
                f"Could not find training run ({exc}); starting a new evaluation run."
            )

    run = (
        mlflow.start_run(run_id=target_id)
        if target_id
        else mlflow.start_run(run_name=f"eval_{metrics['model_name']}")
    )
    with run:
        mlflow.log_params(
            {
                "eval_model_name": metrics["model_name"],
                "n_test_samples": metrics["n_test_samples"],
            }
        )
        for section in ("category_level_1", "category_level_2", "joint_exact"):
            mlflow.log_metrics(
                {
                    f"eval.{section}.{key}": float(value)
                    for key, value in metrics[section].items()
                }
            )
        mlflow.log_artifacts(str(report_dir), artifact_path="evaluation_report")


def run_evaluation(
    model_path: Path, features_dir: Path, reports_dir: Path, params: dict
):
    root = repo_root()
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")
    model_name, dimension, lemmatizer, experiment, train_run = experiment_context(
        model_path, features_dir, params
    )
    with model_path.open("rb") as file:
        model = pickle.load(file)

    mappings = None
    if is_text_model(model_path):
        x_test, y1, y2, mappings = load_text_test_data(model_path, params, root)
        predictions = model.predict(x_test)
    else:
        paths = [
            features_dir / name
            for name in ("x_test.npz", "y_test_l1.npy", "y_test_l2.npy")
        ]
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(f"Test artifact not found: {path}")
        x_test = sparse.load_npz(paths[0])
        y1, y2 = np.load(paths[1]), np.load(paths[2])
        mappings_path = features_dir / "label_mappings.json"
        mappings = (
            json.loads(mappings_path.read_text(encoding="utf-8"))
            if mappings_path.exists()
            else None
        )
        predictions = model.predict(x_test)

    predictions = np.asarray(predictions)
    if predictions.ndim != 2 or predictions.shape != (len(y1), 2):
        raise ValueError(
            f"Expected predictions with shape ({len(y1)}, 2), got {predictions.shape}."
        )
    truth = np.column_stack((y1, y2))
    metrics = {
        "model_name": model_path.stem,
        "model_path": str(model_path),
        "experiment_name": experiment,
        "lemmatizer": lemmatizer,
        "tfidf_dimension": dimension,
        "n_test_samples": len(truth),
        "category_level_1": level_metrics(y1, predictions[:, 0]),
        "category_level_2": level_metrics(y2, predictions[:, 1]),
        "joint_exact": joint_metrics(truth, predictions),
    }
    if mappings is not None:
        metrics["label_mappings"] = mappings

    report_dir = reports_dir / model_path.stem
    report_dir.mkdir(parents=True, exist_ok=True)
    with (report_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    save_plots(metrics, truth, predictions, report_dir, model_path.stem)
    log_to_mlflow(metrics, report_dir, experiment, train_run, params)

    print("=== Evaluation results ===")
    for title, section in (
        ("Level 1", "category_level_1"),
        ("Level 2", "category_level_2"),
    ):
        result = metrics[section]
        print(
            f"{title} -> Acc: {result['accuracy']:.4f} | Recall (weighted): {result['recall_weighted']:.4f} | F1 (weighted): {result['f1_weighted']:.4f}"
        )
    result = metrics["joint_exact"]
    print(
        f"Joint Exact -> Acc: {result['exact_accuracy']:.4f} | Recall (weighted): {result['exact_recall_weighted']:.4f} | F1 (weighted): {result['exact_f1_weighted']:.4f}"
    )
    print(f"Reports saved to: {report_dir}")
    return report_dir


def main():
    root = repo_root()
    parser = argparse.ArgumentParser(
        description="Evaluate a trained news classification model."
    )
    parser.add_argument(
        "--model-path", type=Path, default=root / "models/logistic_regression.pkl"
    )
    parser.add_argument(
        "--features-dir", type=Path, default=root / "data/processed/TFIDF_5000"
    )
    parser.add_argument("--reports-dir", type=Path, default=root / "reports")
    parser.add_argument("--params-file", type=Path, default=root / "params.yaml")
    parser.add_argument("--lemmatizer", type=str, default=None)
    parser.add_argument("--no-attach-train-run", action="store_true")
    args = parser.parse_args()
    params = load_params(args.params_file)
    params.setdefault("evaluation", {})
    if args.lemmatizer is not None:
        params["evaluation"]["lemmatizer"] = args.lemmatizer
    if args.no_attach_train_run:
        params["evaluation"]["attach_to_train_run"] = False
    run_evaluation(args.model_path, args.features_dir, args.reports_dir, params)


if __name__ == "__main__":
    main()
