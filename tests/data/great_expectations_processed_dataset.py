"""Validate the normalized MN-DS train/test datasets with Great Expectations.

The script validates the output produced by normalization.py:
- data/interim/normalization/train.csv
- data/interim/normalization/test.csv

It runs an ephemeral Great Expectations Checkpoint for both splits, writes all
JSON and HTML Data Docs outputs into reports/gx_normalized/ without creating a
gx/ folder, and opens the report in the local browser.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys
from typing import Any

import great_expectations as gx
from great_expectations.checkpoint import UpdateDataDocsAction
from great_expectations.core.validation_definition import ValidationDefinition
import great_expectations.expectations as gxe
import nltk
from nltk.corpus import stopwords
import pandas as pd


SUITE_NAME = "normalized_news_dataset_suite"
DATA_SOURCE_NAME = "normalized_news_pandas_source"
DATA_ASSET_NAME = "normalized_news_dataframe"
BATCH_DEFINITION_NAME = "normalized_news_whole_dataframe"
DATA_DOCS_SITE_NAME = "reports_normalized_data_docs"

NORMALIZED_COLUMN = "content"
REQUIRED_COLUMNS = [
    "title",
    "content",
    "category_level_1",
    "category_level_2",
]

NORMALIZED_TEXT_REGEX = r"^[a-z]{2,}(?: [a-z]{2,})*$"


def get_repo_root() -> Path:
    """Return the repository root, assuming this file is in tests/data."""
    return Path(__file__).resolve().parents[2]


def load_english_stopwords() -> set[str]:
    """Load NLTK English stopwords, downloading the corpus when necessary."""
    try:
        return set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        return set(stopwords.words("english"))


def build_stopword_regex(stop_words: set[str]) -> str:
    """Build a word-boundary regex for stopwords that can survive normalization."""
    valid_stopwords = sorted(
        {
            word.lower()
            for word in stop_words
            if re.fullmatch(r"[a-z]{2,}", word.lower())
        },
        key=lambda word: (-len(word), word),
    )
    alternatives = "|".join(re.escape(word) for word in valid_stopwords)
    return rf"\b(?:{alternatives})\b"


def build_expectation_suite(
    context: Any,
    normalized_column: str,
    stopword_regex: str,
) -> Any:
    """Create expectations for the normalized train/test datasets."""
    suite = gx.ExpectationSuite(name=SUITE_NAME)

    for column in REQUIRED_COLUMNS:
        suite.add_expectation(gxe.ExpectColumnToExist(column=column))

    suite.add_expectation(gxe.ExpectTableRowCountToBeBetween(min_value=1))

    # The fields needed by the downstream classification task must be present.
    for column in REQUIRED_COLUMNS:
        suite.add_expectation(
            gxe.ExpectColumnValuesToNotBeNull(column=column)
        )
        suite.add_expectation(
            gxe.ExpectColumnValuesToNotMatchRegex(
                column=column,
                regex=r"^\s*$",
            )
        )

    # These are postconditions of normalize_text(): lower-case ASCII letters,
    # single spaces, and tokens of at least two characters.
    suite.add_expectation(
        gxe.ExpectColumnValuesToMatchRegex(
            column=normalized_column,
            regex=NORMALIZED_TEXT_REGEX,
        )
    )

    # normalize_text() removes NLTK English stopwords before saving the text.
    suite.add_expectation(
        gxe.ExpectColumnValuesToNotMatchRegex(
            column=normalized_column,
            regex=stopword_regex,
        )
    )

    return context.suites.add_or_update(suite)


def get_or_create_batch_definition(context: Any) -> Any:
    """Create the pandas Data Source, Asset and Batch Definition."""
    data_source = context.data_sources.add_pandas(name=DATA_SOURCE_NAME)
    data_asset = data_source.add_dataframe_asset(name=DATA_ASSET_NAME)
    return data_asset.add_batch_definition_whole_dataframe(
        BATCH_DEFINITION_NAME
    )


def configure_data_docs_in_reports(context: Any, output_dir: Path) -> None:
    """Configure a Data Docs site pointing to the target output directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    site_config = {
        "class_name": "SiteBuilder",
        "site_index_builder": {"class_name": "DefaultSiteIndexBuilder"},
        "store_backend": {
            "class_name": "TupleFilesystemStoreBackend",
            "base_directory": str(output_dir.resolve()),
        },
    }

    if DATA_DOCS_SITE_NAME in context.get_site_names():
        context.delete_data_docs_site(DATA_DOCS_SITE_NAME)

    context.add_data_docs_site(
        site_name=DATA_DOCS_SITE_NAME,
        site_config=site_config,
    )


def _text_statistics(values: pd.Series) -> dict[str, Any]:
    """Return descriptive length statistics for a text column."""
    text_values = values.dropna().astype(str)
    lengths = text_values.str.len()
    token_counts = text_values.str.split().str.len()

    if lengths.empty:
        return {
            "non_null_count": 0,
            "length_min": None,
            "length_mean": None,
            "length_median": None,
            "length_p95": None,
            "length_max": None,
            "tokens_mean": None,
            "tokens_min": None,
            "tokens_max": None,
            "duplicate_rows_after_first_occurrence": 0,
            "duplicate_percentage": 0.0,
        }

    duplicate_rows = int(text_values.duplicated().sum())
    return {
        "non_null_count": int(lengths.count()),
        "length_min": int(lengths.min()),
        "length_mean": round(float(lengths.mean()), 2),
        "length_median": float(lengths.median()),
        "length_p95": float(lengths.quantile(0.95)),
        "length_max": int(lengths.max()),
        "tokens_mean": round(float(token_counts.mean()), 2),
        "tokens_min": int(token_counts.min()),
        "tokens_max": int(token_counts.max()),
        "duplicate_rows_after_first_occurrence": duplicate_rows,
        "duplicate_percentage": round(
            100 * duplicate_rows / len(text_values), 2
        ),
    }


def build_dataset_profile(
    dataframe: pd.DataFrame,
    normalized_column: str,
    stopword_regex: str,
) -> dict[str, Any]:
    """Collect category and text diagnostics without adding arbitrary thresholds."""
    profile: dict[str, Any] = {
        "row_count": int(len(dataframe)),
        "column_count": int(len(dataframe.columns)),
        "columns": list(dataframe.columns),
        "category_distributions": {},
        "text_statistics": {},
        "normalized_text_diagnostics": {},
    }

    for column in ("category_level_1", "category_level_2"):
        if column in dataframe.columns:
            counts = dataframe[column].value_counts(dropna=False)
            profile["category_distributions"][column] = {
                str(value): int(count) for value, count in counts.items()
            }

    for column in ("title", "content"):
        if column in dataframe.columns:
            profile["text_statistics"][column] = _text_statistics(
                dataframe[column]
            )

    if normalized_column in dataframe.columns:
        values = dataframe[normalized_column].fillna("").astype(str)
        valid_format = values.str.fullmatch(NORMALIZED_TEXT_REGEX, na=False)
        contains_stopword = values.str.contains(stopword_regex, regex=True, na=False)
        profile["normalized_text_diagnostics"] = {
            "column": normalized_column,
            "invalid_format_rows": int((~valid_format).sum()),
            "rows_containing_stopwords": int(contains_stopword.sum()),
            "empty_rows": int(values.str.strip().eq("").sum()),
            "format_regex": NORMALIZED_TEXT_REGEX,
        }

    return profile


def find_category_hierarchy_conflicts(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, int]:
    """Find level-2 labels associated with multiple level-1 labels across both splits."""
    required = {"category_level_1", "category_level_2"}
    if not required.issubset(train_df.columns) or not required.issubset(test_df.columns):
        return {}

    combined = pd.concat(
        [
            train_df[["category_level_1", "category_level_2"]],
            test_df[["category_level_1", "category_level_2"]],
        ],
        ignore_index=True,
    ).dropna()

    associations = combined.groupby("category_level_2")[
        "category_level_1"
    ].nunique()
    conflicts = associations[associations > 1]
    return {str(label): int(count) for label, count in conflicts.items()}


def main() -> int:
    """Load, validate and profile normalized train/test CSV files."""
    repo_root = get_repo_root()
    input_dir = repo_root / "data" / "interim" / "normalization"
    train_input = input_dir / "train.csv"
    test_input = input_dir / "test.csv"
    output_dir = repo_root / "reports" / "gx_normalized"

    for csv_path in (train_input, test_input):
        if not csv_path.is_file():
            raise FileNotFoundError(f"Normalized CSV not found: {csv_path}")

    train_df = pd.read_csv(train_input)
    test_df = pd.read_csv(test_input)

    stop_words = load_english_stopwords()
    stopword_regex = build_stopword_regex(stop_words)

    # Ephemeral context runs completely in memory without creating a gx/ directory.
    context = gx.get_context(mode="ephemeral")
    configure_data_docs_in_reports(context, output_dir)

    suite = build_expectation_suite(
        context=context,
        normalized_column=NORMALIZED_COLUMN,
        stopword_regex=stopword_regex,
    )
    batch_definition = get_or_create_batch_definition(context)

    dataframes = {"train": train_df, "test": test_df}
    validation_results: dict[str, Any] = {}
    profiles: dict[str, dict[str, Any]] = {}

    for split_name, dataframe in dataframes.items():
        validation_def = context.validation_definitions.add_or_update(
            ValidationDefinition(
                name=f"normalized_news_{split_name}_validation_def",
                data=batch_definition,
                suite=suite,
            )
        )
        checkpoint = context.checkpoints.add_or_update(
            gx.Checkpoint(
                name=f"normalized_news_{split_name}_checkpoint",
                validation_definitions=[validation_def],
                actions=[
                    UpdateDataDocsAction(
                        name=f"update_{split_name}_data_docs",
                        site_names=[DATA_DOCS_SITE_NAME],
                    )
                ],
            )
        )
        checkpoint_result = checkpoint.run(
            batch_parameters={"dataframe": dataframe}
        )
        validation_results[split_name] = next(
            iter(checkpoint_result.run_results.values())
        )
        profiles[split_name] = build_dataset_profile(
            dataframe=dataframe,
            normalized_column=NORMALIZED_COLUMN,
            stopword_regex=stopword_regex,
        )

    schema_consistent = list(train_df.columns) == list(test_df.columns)
    hierarchy_conflicts = find_category_hierarchy_conflicts(train_df, test_df)

    validation_path = output_dir / "normalized_news_dataset_validation.json"
    profile_path = output_dir / "normalized_news_dataset_profile.json"

    validation_payload = {
        "suite_name": SUITE_NAME,
        "normalized_column": NORMALIZED_COLUMN,
        "schema_consistent_between_splits": schema_consistent,
        "category_hierarchy_conflicts": hierarchy_conflicts,
        "splits": {
            split_name: result.describe_dict()
            for split_name, result in validation_results.items()
        },
    }
    with validation_path.open("w", encoding="utf-8") as file:
        json.dump(
            validation_payload,
            file,
            indent=4,
            ensure_ascii=False,
            default=str,
        )

    profile_payload = {
        "normalized_column": NORMALIZED_COLUMN,
        "schema_consistent_between_splits": schema_consistent,
        "splits": profiles,
    }
    with profile_path.open("w", encoding="utf-8") as file:
        json.dump(profile_payload, file, indent=4, ensure_ascii=False)

    print("\nGREAT EXPECTATIONS — NORMALIZED DATASET VALIDATION")
    print("-" * 55)
    print(f"Suite: {SUITE_NAME}")
    print(f"Normalized column: {NORMALIZED_COLUMN}")

    all_success = True
    for split_name, result in validation_results.items():
        status = "PASS" if result.success else "FAIL"
        all_success = all_success and result.success
        print(
            f"{split_name.capitalize()}: {status} "
            f"(rows: {len(dataframes[split_name]):,}, "
            f"columns: {len(dataframes[split_name].columns)})"
        )

    print(f"Train/test schema consistency: {'PASS' if schema_consistent else 'FAIL'}")
    if hierarchy_conflicts:
        print("Category hierarchy: FAIL")
        for label, count in hierarchy_conflicts.items():
            print(f"  - {label}: associated with {count} level-1 categories")
    else:
        print("Category hierarchy: PASS")

    print(f"\nReports saved in {output_dir}:")
    print(f"  - {validation_path}")
    print(f"  - {profile_path}")
    print(f"  - {output_dir / 'index.html'}")

    # Open the generated HTML Data Docs in the default local browser.
    context.open_data_docs(site_name=DATA_DOCS_SITE_NAME)

    overall_success = all_success and schema_consistent and not hierarchy_conflicts
    return 0 if overall_success else 1


if __name__ == "__main__":
    sys.exit(main())