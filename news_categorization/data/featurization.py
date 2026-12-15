import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from scipy.sparse import hstack, save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder


def get_root():
    for path in Path(__file__).resolve().parents:
        if (path / "dvc.yaml").exists() and (path / "params.yaml").exists():
            return path
    raise FileNotFoundError("Repository root not found.")


def encode_labels(train, test, column):
    train = train[column].fillna("UNKNOWN").astype(str)
    test = test[column].fillna("UNKNOWN").astype(str)

    encoder = LabelEncoder()
    y_train = encoder.fit_transform(train)

    unseen = set(test.unique()) - set(encoder.classes_)
    if unseen:
        raise ValueError(f"Unseen labels in {column}: {sorted(unseen)}")

    y_test = encoder.transform(test)

    return y_train, y_test, encoder


def main():
    # Load configuration
    root = get_root()

    with open(root / "params.yaml", encoding="utf-8") as file:
        params = yaml.safe_load(file)

    paths = params["paths"]
    columns = params["columns"]
    config = params["featurization"]

    def resolve(path):
        path = Path(path)
        return path if path.is_absolute() else root / path

    # Load datasets
    train = pd.read_csv(resolve(paths["train_dataset"]))
    test = pd.read_csv(resolve(paths["test_dataset"]))

    title_col = columns["title"]
    content_col = columns["content"]
    level_1_col = columns["level_1"]
    level_2_col = columns["level_2"]

    # Prepare text
    train_title = train[title_col].fillna("").astype(str)
    test_title = test[title_col].fillna("").astype(str)

    train_content = train[content_col].fillna("").astype(str)
    test_content = test[content_col].fillna("").astype(str)

    # Common TF-IDF parameters
    tfidf_params = {
        "ngram_range": tuple(config["ngram_range"]),
        "min_df": config["min_df"],
        "max_df": config["max_df"],
        "stop_words": config["stop_words"],
        "sublinear_tf": config["sublinear_tf"],
    }

    # Title vectorizer
    title_vectorizer = TfidfVectorizer(
        max_features=config["title_max_features"],
        **tfidf_params,
    )

    x_train_title = title_vectorizer.fit_transform(train_title)
    x_test_title = title_vectorizer.transform(test_title)

    # Content vectorizer
    content_vectorizer = TfidfVectorizer(
        max_features=config["content_max_features"],
        **tfidf_params,
    )

    x_train_content = content_vectorizer.fit_transform(train_content)
    x_test_content = content_vectorizer.transform(test_content)

    # Combine sparse matrices
    x_train = hstack([x_train_title, x_train_content]).tocsr()
    x_test = hstack([x_test_title, x_test_content]).tocsr()

    # Encode targets
    y_train_l1, y_test_l1, encoder_l1 = encode_labels(
        train, test, level_1_col
    )

    y_train_l2, y_test_l2, encoder_l2 = encode_labels(
        train, test, level_2_col
    )

    # Resolve output directories
    processed_dir = resolve(paths["processed"])
    vectorizer_dir = resolve(paths["vectorizers"])
    encoder_dir = resolve(paths["label_encoders"])
    mappings_path = resolve(paths["label_mappings"])

    for directory in [processed_dir, vectorizer_dir, encoder_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    mappings_path.parent.mkdir(parents=True, exist_ok=True)

    # Save feature matrices
    save_npz(processed_dir / "x_train.npz", x_train)
    save_npz(processed_dir / "x_test.npz", x_test)

    np.save(processed_dir / "y_train_l1.npy", y_train_l1)
    np.save(processed_dir / "y_test_l1.npy", y_test_l1)
    np.save(processed_dir / "y_train_l2.npy", y_train_l2)
    np.save(processed_dir / "y_test_l2.npy", y_test_l2)

    # Save vectorizers
    with open(vectorizer_dir / "title_tfidf.pkl", "wb") as file:
        pickle.dump(title_vectorizer, file)

    with open(vectorizer_dir / "content_tfidf.pkl", "wb") as file:
        pickle.dump(content_vectorizer, file)

    # Save label encoders
    with open(encoder_dir / "level_1.pkl", "wb") as file:
        pickle.dump(encoder_l1, file)

    with open(encoder_dir / "level_2.pkl", "wb") as file:
        pickle.dump(encoder_l2, file)

    # Save label mappings
    mappings = {
        level_1_col: {
            str(label): int(index)
            for index, label in enumerate(encoder_l1.classes_)
        },
        level_2_col: {
            str(label): int(index)
            for index, label in enumerate(encoder_l2.classes_)
        },
    }

    with open(mappings_path, "w", encoding="utf-8") as file:
        json.dump(mappings, file, indent=2)

    print("\nFeaturization completed.")
    print(f"Title features:   {x_train_title.shape[1]}")
    print(f"Content features: {x_train_content.shape[1]}")
    print(f"Combined train:   {x_train.shape}")
    print(f"Combined test:    {x_test.shape}")
    print(f"Vectorizers:      {vectorizer_dir}")
    print(f"Processed data:   {processed_dir}")


if __name__ == "__main__":
    main()