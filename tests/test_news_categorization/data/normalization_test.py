from pathlib import Path

import pandas as pd
import pytest

from news_categorization.data import normalization


def test_normalize_text_basic():
    """Test basic lowercasing, punctuation/underscore removal and whitespace collapsing."""
    text = "The QUICK,   brown_foxes 123 & a cat!\n\t"
    result = normalization.normalize_text(text)

    assert result == "the quick brown foxes 123 a cat"


def test_normalize_text_html_and_urls():
    """Test HTML entity unescaping, HTML tag stripping, and URL removal."""
    text = (
        "<p>Breaking &amp; News:</p> Visit https://example.com/news?id=1 "
        "or www.test.org for <b>more</b> info!"
    )
    result = normalization.normalize_text(text)

    assert result == "breaking news visit or for more info"


@pytest.mark.parametrize(
    "text, expected",
    [
        (None, ""),
        (float("nan"), ""),
        (pd.NA, ""),
        ("", ""),
        ("   \t\n  ", ""),
        ("!!! @#$ _-", ""),
        (123, "123"),
    ],
)
def test_normalize_text_edge_cases(text, expected):
    """Test normalization of null, empty, punctuation-only, and numeric values."""
    assert normalization.normalize_text(text) == expected


def test_normalize_dataset_success(tmp_path: Path):
    """Test end-to-end CSV dataset normalization on title and content columns."""
    input_path = tmp_path / "raw" / "news.csv"
    output_path = tmp_path / "processed" / "news_normalized.csv"
    input_path.parent.mkdir(parents=True)

    df = pd.DataFrame(
        {
            "title": [
                "<b>Breaking</b> News &amp; Updates!",
                "Check https://example.com now",
            ],
            "content": [
                "The QUICK, brown_foxes!",
                None,
            ],
            "category": ["Politics", "Tech"],
        }
    )
    df.to_csv(input_path, index=False)

    normalization.normalize_dataset(input_path=input_path, output_path=output_path)

    assert output_path.is_file()
    result_df = pd.read_csv(output_path, keep_default_na=False)

    assert result_df["title"].tolist() == [
        "breaking news updates",
        "check now",
    ]
    assert result_df["content"].tolist() == [
        "the quick brown foxes",
        "",
    ]
    # Le colonne non testuali devono rimanere invariate
    assert result_df["category"].tolist() == ["Politics", "Tech"]


def test_normalize_dataset_file_not_found(tmp_path: Path):
    """Test FileNotFoundError when input dataset does not exist."""
    missing_path = tmp_path / "non_existent.csv"
    output_path = tmp_path / "out.csv"

    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        normalization.normalize_dataset(input_path=missing_path, output_path=output_path)


def test_normalize_dataset_missing_columns(tmp_path: Path):
    """Test ValueError when required TEXT_COLUMNS are missing."""
    input_path = tmp_path / "invalid.csv"
    output_path = tmp_path / "out.csv"

    # Manca la colonna 'title'
    df = pd.DataFrame({"content": ["Some text"], "category": ["A"]})
    df.to_csv(input_path, index=False)

    with pytest.raises(ValueError, match=r"Missing columns: \['title'\]"):
        normalization.normalize_dataset(input_path=input_path, output_path=output_path)