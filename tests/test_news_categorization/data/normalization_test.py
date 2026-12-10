from unittest.mock import Mock, call, patch

import pandas as pd
import pytest
from nltk.corpus import wordnet

from news_categorization.data import normalization


def test_normalization():
    """Test text normalization without lemmatization."""

    text = "The QUICK, brown foxes 123 & a cat!"

    result = normalization.normalize_text(
        text=text,
        stop_words={"the", "a"},
        lemmatizer_type="none",
    )

    assert result == "quick brown foxes cat"


def test_normalization_with_lemmatization():
    """Test text normalization with WordNet lemmatization."""

    lemmatizer = Mock()
    lemmatizer.lemmatize.side_effect = ["run", "cat"]

    with patch.object(
        normalization.nltk,
        "pos_tag",
        return_value=[
            ("running", "VBG"),
            ("cats", "NNS"),
        ],
    ):
        result = normalization.normalize_text(
            text="The running cats!",
            stop_words={"the"},
            lemmatizer_type="wordnet",
            lemmatizer=lemmatizer,
        )

    assert result == "run cat"

    assert lemmatizer.lemmatize.call_args_list == [
        call("running", wordnet.VERB),
        call("cats", wordnet.NOUN),
    ]


@pytest.mark.parametrize(
    "text",
    [
        None,
        float("nan"),
        123,
        "",
        "!!! 123 @#$",
    ],
)
def test_normalization_empty_values(text):
    """Test normalization of null, numeric and empty values."""

    result = normalization.normalize_text(
        text=text,
        stop_words=set(),
        lemmatizer_type="none",
    )

    assert result == ""


def test_normalization_stopwords():
    """Test stopword removal and filtering of short tokens."""

    result = normalization.normalize_text(
        text="The cat is on a mat",
        stop_words={"the", "is", "on"},
        lemmatizer_type="none",
    )

    assert result == "cat mat"


def test_normalization_dataframe():
    """Test normalization of a DataFrame."""

    df = pd.DataFrame(
        {
            "content": [
                "The QUICK foxes!",
                "Machine learning is useful.",
            ],
            "category": ["A", "B"],
        }
    )

    result = normalization.normalize_dataset(
        df=df,
        text_col="content",
        stop_words={"the", "is"},
        lemmatizer_type="none",
        lemmatizer=None,
    )

    assert result["content"].tolist() == [
        "quick foxes",
        "machine learning useful",
    ]

    assert result["category"].tolist() == ["A", "B"]

    # Original DataFrame must remain unchanged.
    assert df["content"].tolist() == [
        "The QUICK foxes!",
        "Machine learning is useful.",
    ]


def test_normalization_invalid_lemmatizer():
    """Test rejection of unsupported lemmatizer types."""

    with pytest.raises(ValueError, match="Unsupported lemmatizer type"):
        normalization.normalize_text(
            text="Some example text",
            stop_words=set(),
            lemmatizer_type="invalid",
        )