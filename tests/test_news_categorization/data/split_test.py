from unittest.mock import patch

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
# get_default_repo_root
# ============================================================

def test_get_default_repo_root(tmp_path):
    """Test repository root resolution."""

    fake_file = (
        tmp_path
        / "project"
        / "news_categorization"
        / "data"
        / "split.py"
    )

    with patch.object(split, "__file__", str(fake_file)):
        result = split.get_default_repo_root()

    assert result == tmp_path / "project"


# ============================================================
# merge_title_into_content
# ============================================================

def test_merge_title_into_content(sample_dataframe):
    """Test merging title and content while preserving original data."""

    original_df = sample_dataframe.copy()

    result = split.merge_title_into_content(sample_dataframe)

    assert result["content"].iloc[0] == "Title 0 Body text 0"
    assert result["content"].iloc[1] == "Title 1 Body text 1"

    # Original DataFrame must remain unchanged.
    pd.testing.assert_frame_equal(sample_dataframe, original_df)


def test_merge_title_into_content_with_empty_values():
    """Test merging title and content with null or empty values."""

    df = pd.DataFrame(
        {
            "title": [" Title ", None, "Only title", ""],
            "content": [" Body ", "Only content", None, "   "],
        }
    )

    result = split.merge_title_into_content(df)

    assert result["content"].tolist() == [
        "Title Body",
        "Only content",
        "Only title",
        "",
    ]


def test_merge_title_without_content():
    """Test copying title into content when content is missing."""

    df = pd.DataFrame(
        {
            "title": ["First title", "Second title", None],
        }
    )

    result = split.merge_title_into_content(df)

    assert result["content"].tolist() == [
        "First title",
        "Second title",
        "",
    ]


def test_merge_content_without_title():
    """Test that content is preserved when title is missing."""

    df = pd.DataFrame(
        {
            "content": ["First content", "Second content"],
        }
    )

    result = split.merge_title_into_content(df)

    assert result["content"].tolist() == [
        "First content",
        "Second content",
    ]


def test_merge_without_text_columns():
    """Test error handling when both title and content are missing."""

    df = pd.DataFrame(
        {
            "category": ["A", "B"],
        }
    )

    with pytest.raises(ValueError, match="Dataset must contain 'content'"):
        split.merge_title_into_content(df)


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

    # Check title and content merging.
    assert train_df["content"].str.startswith("Title").all()
    assert test_df["content"].str.startswith("Title").all()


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

    with pytest.raises(FileNotFoundError, match="Input CSV not found"):
        split.split_dataset(
            input_csv=tmp_path / "missing.csv",
            output_dir=tmp_path / "output",
        )


def test_split_dataset_missing_stratification_column(
    input_csv,
    sample_dataframe,
    tmp_path,
):
    """Test error handling when the stratification column is missing."""

    sample_dataframe = sample_dataframe.drop(columns=["category_level_2"])
    sample_dataframe.to_csv(input_csv, index=False)

    with pytest.raises(
        ValueError,
        match="Stratification column 'category_level_2' not found",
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
        match="Stratification requires at least 2 samples",
    ):
        split.split_dataset(
            input_csv=input_csv,
            output_dir=tmp_path / "output",
        )


# ============================================================
# Invalid split sizes
# ============================================================

@pytest.mark.parametrize(
    ("train_size", "test_size"),
    [
        (0, 0.2),
        (0.8, 0),
        (0.8, 0.3),
        (-0.1, 0.2),
        (0.8, -0.1),
    ],
)
def test_split_dataset_invalid_sizes(
    input_csv,
    tmp_path,
    train_size,
    test_size,
):
    """Test rejection of invalid train/test proportions."""

    with pytest.raises(ValueError, match="Invalid split sizes"):
        split.split_dataset(
            input_csv=input_csv,
            output_dir=tmp_path / "output",
            train_size=train_size,
            test_size=test_size,
        )


@pytest.mark.xfail(
    reason="train_size e test_size non verificano esplicitamente i valori NaN",
    strict=True,
)
@pytest.mark.parametrize(
    ("train_size", "test_size"),
    [
        (float("nan"), 0.2),
        (0.8, float("nan")),
    ],
)
def test_split_dataset_nan_sizes(
    input_csv,
    tmp_path,
    train_size,
    test_size,
):
    """Test rejection of NaN train/test proportions."""

    with pytest.raises(ValueError, match="Invalid split sizes"):
        split.split_dataset(
            input_csv=input_csv,
            output_dir=tmp_path / "output",
            train_size=train_size,
            test_size=test_size,
        )