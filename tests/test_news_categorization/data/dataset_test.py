import pandas as pd
import pytest
from unittest.mock import patch

from news_categorization.data import dataset


@pytest.fixture
def repo_root(tmp_path):
    """Create a temporary repository structure."""

    root = tmp_path / "project"
    dataset_file = root / "news_categorization" / "data" / "dataset.py"

    dataset_file.parent.mkdir(parents=True)

    # Simulate the actual location of dataset.py
    with patch.object(dataset, "__file__", str(dataset_file)):
        yield root


@pytest.fixture
def sample_dataframe():
    """Create a sample dataset for testing."""

    return pd.DataFrame(
        {
            "title": ["News 1", "News 2", "News 3"],
            "content": ["Content 1", "Content 2", "Content 3"],
            "category_level_1": ["A", "B", "A"],
            "category_level_2": ["A1", "B1", "A2"],
        }
    )


def test_download_dataset(repo_root, sample_dataframe):
    """Test dataset download and CSV creation."""

    with patch.object(
        dataset.pd,
        "read_csv",
        return_value=sample_dataframe,
    ) as mock_read_csv:

        dataset.main()

        mock_read_csv.assert_called_once_with(dataset.URL)

    output_path = (
        repo_root / "data" / "raw" / "MN-DS-news-classification.csv"
    )

    assert output_path.exists()

    result = pd.read_csv(output_path)

    assert len(result) == len(sample_dataframe)
    assert list(result.columns) == list(sample_dataframe.columns)

    pd.testing.assert_frame_equal(result, sample_dataframe)


def test_create_output_directory(repo_root, sample_dataframe):
    """Test automatic creation of the output directory."""

    output_dir = repo_root / "data" / "raw"

    assert not output_dir.exists()

    with patch.object(
        dataset.pd,
        "read_csv",
        return_value=sample_dataframe,
    ):

        dataset.main()

    assert output_dir.exists()
    assert output_dir.is_dir()


def test_skip_download_if_dataset_exists(repo_root):
    """Test that an existing non-empty dataset is not downloaded."""

    output_dir = repo_root / "data" / "raw"
    output_dir.mkdir(parents=True)

    output_path = output_dir / "MN-DS-news-classification.csv"
    output_path.write_text("existing dataset")

    with patch.object(dataset.pd, "read_csv") as mock_read_csv:

        dataset.main()

        mock_read_csv.assert_not_called()

    assert output_path.read_text() == "existing dataset"


def test_force_download(repo_root, sample_dataframe):
    """Test forced dataset download when the file already exists."""

    output_dir = repo_root / "data" / "raw"
    output_dir.mkdir(parents=True)

    output_path = output_dir / "MN-DS-news-classification.csv"
    output_path.write_text("old dataset")

    with patch.object(
        dataset.pd,
        "read_csv",
        return_value=sample_dataframe,
    ) as mock_read_csv:

        dataset.main(force=True)

        mock_read_csv.assert_called_once_with(dataset.URL)

    result = pd.read_csv(output_path)

    pd.testing.assert_frame_equal(result, sample_dataframe)


def test_download_if_existing_file_is_empty(repo_root, sample_dataframe):
    """Test download when the existing dataset file is empty."""

    output_dir = repo_root / "data" / "raw"
    output_dir.mkdir(parents=True)

    output_path = output_dir / "MN-DS-news-classification.csv"
    output_path.touch()

    with patch.object(
        dataset.pd,
        "read_csv",
        return_value=sample_dataframe,
    ) as mock_read_csv:

        dataset.main()

        mock_read_csv.assert_called_once_with(dataset.URL)

    assert output_path.stat().st_size > 0

    result = pd.read_csv(output_path)

    pd.testing.assert_frame_equal(result, sample_dataframe)