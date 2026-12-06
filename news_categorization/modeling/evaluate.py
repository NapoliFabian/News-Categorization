import argparse
import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import sparse
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
)


def get_default_repo_root() -> Path:
    """Resolve repository root assuming this script lives in <root>/news_categorization/modeling."""
    return Path(__file__).resolve().parents[2]


def infer_features_dir(model_path: Path, repo_root: Path) -> Path:
    """Infer processed feature directory from model filename if not explicitly provided."""
    stem = model_path.stem
    if "_TFIDF_" in stem:
        suffix = "TFIDF_" + stem.split("_TFIDF_", maxsplit=1)[1]
        candidate = repo_root / "data" / "processed" / suffix
        if candidate.exists():
            return candidate
    return repo_root / "data" / "processed" / "TFIDF_5000"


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

    # Encode joint (level_1, level_2) pairs into string keys to compute joint recall and F1
    true_pairs = np.array([f"{r[0]}_{r[1]}" for r in y_true_multi])
    pred_pairs = np.array([f"{r[0]}_{r[1]}" for r in y_pred_multi])

    return {
        "exact_accuracy": exact_acc,
        "exact_recall_macro": float(recall_score(true_pairs, pred_pairs, average="macro", zero_division=0)),
        "exact_recall_weighted": float(recall_score(true_pairs, pred_pairs, average="weighted", zero_division=0)),
        "exact_f1_macro": float(f1_score(true_pairs, pred_pairs, average="macro", zero_division=0)),
        "exact_f1_weighted": float(f1_score(true_pairs, pred_pairs, average="weighted", zero_division=0)),
    }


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
    """Save a confusion matrix heatmap (optionally restricted to most frequent classes)."""
    labels = np.unique(np.concatenate([y_true, y_pred]))
    if max_classes is not None and len(labels) > max_classes:
        counts = np.bincount(y_true.astype(int))
        top_indices = np.argsort(counts)[::-1][:max_classes]
        mask = np.isin(y_true, top_indices) & np.isin(y_pred, top_indices)
        y_true = y_true[mask]
        y_pred = y_pred[mask]
        labels = np.sort(top_indices)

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


def run_evaluation(
    model_path: Path,
    x_test_path: Path,
    y_test_l1_path: Path,
    y_test_l2_path: Path,
    reports_root: Path,
    mappings_path: Path | None = None,
) -> Path:
    """Evaluate trained multi-output model on test set and save JSON metrics and plots."""
    for req_path in [model_path, x_test_path, y_test_l1_path, y_test_l2_path]:
        if not req_path.exists():
            raise FileNotFoundError(f"Required input file not found: {req_path}")

    print(f"Loading trained model from: {model_path}")
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    print(f"Loading test features from: {x_test_path}")
    x_test = sparse.load_npz(x_test_path)

    print(f"Loading test labels from: {y_test_l1_path} and {y_test_l2_path}")
    y_test_l1 = np.load(y_test_l1_path)
    y_test_l2 = np.load(y_test_l2_path)
    y_test_multi = np.column_stack([y_test_l1, y_test_l2])

    print(f"Running predictions on test set ({x_test.shape[0]} samples)...")
    y_pred_multi = model.predict(x_test)
    if y_pred_multi.ndim != 2 or y_pred_multi.shape[1] != 2:
        raise ValueError(f"Expected multi-output predictions of shape (N, 2), got {y_pred_multi.shape}.")

    y_pred_l1 = y_pred_multi[:, 0]
    y_pred_l2 = y_pred_multi[:, 1]

    metrics = {
        "model_name": model_path.stem,
        "model_path": str(model_path),
        "n_test_samples": int(x_test.shape[0]),
        "category_level_1": compute_level_metrics(y_test_l1, y_pred_l1),
        "category_level_2": compute_level_metrics(y_test_l2, y_pred_l2),
        "joint_exact": compute_joint_exact_metrics(y_test_multi, y_pred_multi),
    }

    if mappings_path is not None and mappings_path.exists():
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


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for evaluating a trained multi-output model."""
    repo_root = get_default_repo_root()
    default_model = repo_root / "models" / "logistic_regression_TFIDF_5000.pkl"

    parser = argparse.ArgumentParser(
        description="Evaluate a trained multi-output model on test data and save JSON metrics and plots."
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
        "--x-test",
        type=Path,
        default=None,
        help="Explicit path to x_test.npz (overrides --features-dir).",
    )
    parser.add_argument(
        "--y-test-l1",
        type=Path,
        default=None,
        help="Explicit path to y_test_l1.npy (overrides --features-dir).",
    )
    parser.add_argument(
        "--y-test-l2",
        type=Path,
        default=None,
        help="Explicit path to y_test_l2.npy (overrides --features-dir).",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=repo_root / "reports",
        help="Root directory for evaluation reports (default: <root>/reports).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    repo_root = get_default_repo_root()
    features_dir = args.features_dir or infer_features_dir(args.model_path, repo_root)

    x_test_path = args.x_test or (features_dir / "x_test.npz")
    y_test_l1_path = args.y_test_l1 or (features_dir / "y_test_l1.npy")
    y_test_l2_path = args.y_test_l2 or (features_dir / "y_test_l2.npy")
    mappings_path = features_dir / "label_mappings.json"

    run_evaluation(
        model_path=args.model_path,
        x_test_path=x_test_path,
        y_test_l1_path=y_test_l1_path,
        y_test_l2_path=y_test_l2_path,
        reports_root=args.reports_dir,
        mappings_path=mappings_path if mappings_path.exists() else None,
    )