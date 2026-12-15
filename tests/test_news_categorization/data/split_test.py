import pandas as pd
import pytest

from news_categorization.data import split


@pytest.fixture
def sample_dataframe():
    """Create a sample dataset with balanced classes."""
    return pd.DataFrame(
        {
            "title": [f"Title {i}" for i in range(20)],
            "content": [f"Body text {i}" for i in range(20)],
            "category_level_1": ["News"] * 10 + ["Sports"] * 10,
            "category_level_2": ["A"] * 10 + ["B"] * 10,
        }
    )


@pytest.fixture
def input_csv(tmp_path, sample_dataframe):
    """Save the sample dataset to a temporary CSV file."""
    path = tmp_path / "dataset.csv"
    sample_dataframe.to_csv(path, index=False)
    return path


# ============================================================
# split_dataset
# ============================================================


def test_split_dataset(input_csv, tmp_path):
    """Test complete stratified splitting and CSV generation."""
    output_dir = tmp_path / "output"

    train_path, test_path = split.split_dataset(
        input_csv=input_csv,
        output_dir=output_dir,
        train_size=0.8,
        random_state=42,
    )

    assert train_path == output_dir / "train.csv"
    assert test_path == output_dir / "test.csv"
    assert train_path.exists()
    assert test_path.exists()

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Check split sizes.
    assert len(train_df) == 16
    assert len(test_df) == 4

    # Check that all rows are preserved.
    assert len(train_df) + len(test_df) == 20

    # Check stratification.
    assert train_df["category_level_2"].value_counts().to_dict() == {
        "A": 8,
        "B": 8,
    }
    assert test_df["category_level_2"].value_counts().to_dict() == {
        "A": 2,
        "B": 2,
    }

    # Check that title and content remain separate and intact.
    assert "title" in train_df.columns
    assert "content" in train_df.columns
    assert train_df["title"].str.startswith("Title").all()
    assert train_df["content"].str.startswith("Body text").all()


def test_split_dataset_reproducibility(input_csv, tmp_path):
    """Test that the same random_state produces identical splits."""
    train_path_1, test_path_1 = split.split_dataset(
        input_csv=input_csv,
        output_dir=tmp_path / "output_1",
        random_state=42,
    )

    train_path_2, test_path_2 = split.split_dataset(
        input_csv=input_csv,
        output_dir=tmp_path / "output_2",
        random_state=42,
    )

    pd.testing.assert_frame_equal(
        pd.read_csv(train_path_1),
        pd.read_csv(train_path_2),
    )
    pd.testing.assert_frame_equal(
        pd.read_csv(test_path_1),
        pd.read_csv(test_path_2),
    )


def test_split_dataset_custom_stratify_col(input_csv, tmp_path):
    """Test splitting using a custom stratification column."""
    train_path, test_path = split.split_dataset(
        input_csv=input_csv,
        output_dir=tmp_path / "output",
        train_size=0.8,
        stratify_col="category_level_1",
        random_state=42,
    )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    assert train_df["category_level_1"].value_counts().to_dict() == {
        "News": 8,
        "Sports": 8,
    }
    assert test_df["category_level_1"].value_counts().to_dict() == {
        "News": 2,
        "Sports": 2,
    }


def test_split_dataset_drops_missing_labels(
    input_csv,
    sample_dataframe,
    tmp_path,
):
    """Test that rows with missing stratification labels are removed."""
    sample_dataframe.loc[0, "category_level_2"] = None
    sample_dataframe.to_csv(input_csv, index=False)

    train_path, test_path = split.split_dataset(
        input_csv=input_csv,
        output_dir=tmp_path / "output",
    )

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # One row with a missing target must be removed.
    assert len(train_df) + len(test_df) == 19
    assert train_df["category_level_2"].notna().all()
    assert test_df["category_level_2"].notna().all()


def test_split_dataset_missing_input(tmp_path):
    """Test error handling when the input CSV does not exist."""
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        split.split_dataset(
            input_csv=tmp_path / "missing.csv",
            output_dir=tmp_path / "output",
        )


@pytest.mark.parametrize(
    ("missing_cols", "expected_missing"),
    [
        (["title"], r"\['title'\]"),
        (["content"], r"\['content'\]"),
        (["category_level_2"], r"\['category_level_2'\]"),
        (["title", "content"], r"\['content', 'title'\]"),
    ],
)
def test_split_dataset_missing_required_columns(
    input_csv,
    sample_dataframe,
    tmp_path,
    missing_cols,
    expected_missing,
):
    """Test error handling when any required column (title, content, stratify_col) is missing."""
    sample_dataframe = sample_dataframe.drop(columns=missing_cols)
    sample_dataframe.to_csv(input_csv, index=False)

    with pytest.raises(
        ValueError,
        match=f"Missing columns: {expected_missing}",
    ):
        split.split_dataset(
            input_csv=input_csv,
            output_dir=tmp_path / "output",
        )


def test_split_dataset_rare_class(
    input_csv,
    sample_dataframe,
    tmp_path,
):
    """Test rejection of classes containing fewer than two samples."""
    rare_row = pd.DataFrame(
        {
            "title": ["Rare title"],
            "content": ["Rare content"],
            "category_level_1": ["Other"],
            "category_level_2": ["C"],
        }
    )

    sample_dataframe = pd.concat(
        [sample_dataframe, rare_row],
        ignore_index=True,
    )
    sample_dataframe.to_csv(input_csv, index=False)

    with pytest.raises(
        ValueError,
        match="Stratification requires at least 2 samples per class",
    ):
        split.split_dataset(
            input_csv=input_csv,
            output_dir=tmp_path / "output",
        )


# ============================================================
# Invalid train_size (delegated to scikit-learn)
# ============================================================


@pytest.mark.parametrize(
    "train_size",
    [0, 1.0, 1.5, -0.1, float("nan")],
)
def test_split_dataset_invalid_train_size(
    input_csv,
    tmp_path,
    train_size,
):
    """Test rejection of invalid train_size values by scikit-learn."""
    with pytest.raises(ValueError, match="train_size"):
        split.split_dataset(
            input_csv=input_csv,
            output_dir=tmp_path / "output",
            train_size=train_size,
        )