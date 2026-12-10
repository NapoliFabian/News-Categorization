"""Validate the MN-DS news dataset with a Great Expectations suite.

The script runs an ephemeral Great Expectations Checkpoint against
data/raw/MN-DS-news-classification.csv, writes all JSON and HTML Data Docs
outputs into reports/gx_raw/ without creating a gx/ folder, and opens the
report in the local browser.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import great_expectations as gx
from great_expectations.checkpoint import UpdateDataDocsAction
from great_expectations.core.validation_definition import ValidationDefinition
import great_expectations.expectations as gxe
import pandas as pd


SUITE_NAME = "news_dataset_suite"
DATA_SOURCE_NAME = "news_dataset_pandas_source"
DATA_ASSET_NAME = "news_dataset_dataframe"
BATCH_DEFINITION_NAME = "news_dataset_whole_dataframe"
VALIDATION_DEF_NAME = "news_dataset_validation_def"
CHECKPOINT_NAME = "news_dataset_checkpoint"
DATA_DOCS_SITE_NAME = "reports_data_docs"

EXPECTED_COLUMNS = [
    "data_id",
    "id",
    "date",
    "source",
    "title",
    "content",
    "author",
    "url",
    "published",
    "published_utc",
    "collection_utc",
    "category_level_1",
    "category_level_2",
]

REQUIRED_NON_EMPTY_COLUMNS = [
    "category_level_1",
    "category_level_2",
    "title",
    "content",
]


def get_repo_root() -> Path:
    """Return the repository root, assuming this file is in news_categorization/data."""
    return Path(__file__).resolve().parents[2]


def build_expectation_suite(context: Any) -> Any:
    """Create the expectations for the raw news dataset."""
    suite = gx.ExpectationSuite(name=SUITE_NAME)

    # Schema: all columns expected in the original MN-DS CSV must be present.
    for column in EXPECTED_COLUMNS:
        suite.add_expectation(gxe.ExpectColumnToExist(column=column))

    # Dataset must not be empty.
    suite.add_expectation(gxe.ExpectTableRowCountToBeBetween(min_value=1))

    # data_id is required, but it is deliberately not required to be unique.
    suite.add_expectation(
        gxe.ExpectColumnValuesToNotBeNull(column="data_id")
    )

    # The two labels and the text fields are essential for the classification task.
    for column in REQUIRED_NON_EMPTY_COLUMNS:
        suite.add_expectation(
            gxe.ExpectColumnValuesToNotBeNull(column=column)
        )
        suite.add_expectation(
            gxe.ExpectColumnValuesToNotMatchRegex(
                column=column,
                regex=r"^\s*$",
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


def build_dataset_profile(dataframe: pd.DataFrame) -> dict[str, Any]:
    """Collect descriptive statistics without imposing arbitrary thresholds."""
    profile: dict[str, Any] = {
        "row_count": int(len(dataframe)),
        "column_count": int(len(dataframe.columns)),
        "category_distributions": {},
        "text_statistics": {},
        "text_duplicates": {},
    }

    for column in ("category_level_1", "category_level_2"):
        if column in dataframe.columns:
            counts = dataframe[column].value_counts(dropna=False)
            profile["category_distributions"][column] = {
                str(value): int(count) for value, count in counts.items()
            }

    for column in ("title", "content"):
        if column not in dataframe.columns:
            continue

        values = dataframe[column].dropna().astype(str)
        lengths = values.str.len()
        if lengths.empty:
            length_statistics = {
                "count": 0,
                "min": None,
                "mean": None,
                "median": None,
                "p95": None,
                "max": None,
            }
        else:
            length_statistics = {
                "count": int(lengths.count()),
                "min": int(lengths.min()),
                "mean": round(float(lengths.mean()), 2),
                "median": float(lengths.median()),
                "p95": float(lengths.quantile(0.95)),
                "max": int(lengths.max()),
            }

        duplicate_rows = int(values.duplicated().sum())
        profile["text_statistics"][column] = length_statistics
        profile["text_duplicates"][column] = {
            "duplicate_rows_after_first_occurrence": duplicate_rows,
            "duplicate_percentage": round(
                100 * duplicate_rows / len(values), 2
            )
            if len(values)
            else 0.0,
        }

    return profile


def find_category_hierarchy_conflicts(dataframe: pd.DataFrame) -> dict[str, int]:
    """Find level-2 labels associated with more than one level-1 category."""
    required = {"category_level_1", "category_level_2"}
    if not required.issubset(dataframe.columns):
        return {}

    pairs = dataframe[
        ["category_level_1", "category_level_2"]
    ].dropna()
    associations = pairs.groupby("category_level_2")[
        "category_level_1"
    ].nunique()
    conflicts = associations[associations > 1]
    return {str(label): int(count) for label, count in conflicts.items()}


def main() -> int:
    """Load, validate and profile the MN-DS dataset."""
    repo_root = get_repo_root()
    csv_path = (
        repo_root
        / "data"
        / "raw"
        / "MN-DS-news-classification.csv"
    )

    if not csv_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")

    dataframe = pd.read_csv(csv_path)

    # Ephemeral context runs completely in memory without creating a gx/ directory.
    context = gx.get_context(mode="ephemeral")

    output_dir = repo_root / "reports" / "gx_raw"
    configure_data_docs_in_reports(context, output_dir)

    suite = build_expectation_suite(context)
    batch_definition = get_or_create_batch_definition(context)

    validation_def = context.validation_definitions.add_or_update(
        ValidationDefinition(
            name=VALIDATION_DEF_NAME,
            data=batch_definition,
            suite=suite,
        )
    )

    checkpoint = context.checkpoints.add_or_update(
        gx.Checkpoint(
            name=CHECKPOINT_NAME,
            validation_definitions=[validation_def],
            actions=[
                UpdateDataDocsAction(
                    name="update_reports_data_docs",
                    site_names=[DATA_DOCS_SITE_NAME],
                )
            ],
        )
    )

    checkpoint_result = checkpoint.run(
        batch_parameters={"dataframe": dataframe}
    )
    validation_results = next(iter(checkpoint_result.run_results.values()))

    validation_path = output_dir / "news_dataset_validation.json"
    with validation_path.open("w", encoding="utf-8") as file:
        json.dump(
            validation_results.describe_dict(),
            file,
            indent=4,
            ensure_ascii=False,
            default=str,
        )

    profile = build_dataset_profile(dataframe)
    profile_path = output_dir / "news_dataset_profile.json"
    with profile_path.open("w", encoding="utf-8") as file:
        json.dump(profile, file, indent=4, ensure_ascii=False)

    hierarchy_conflicts = find_category_hierarchy_conflicts(dataframe)

    print("\nGREAT EXPECTATIONS VALIDATION")
    print("-" * 40)
    print(f"Suite: {SUITE_NAME}")
    print(f"Rows: {len(dataframe):,}")
    print(f"Columns: {len(dataframe.columns)}")
    print(f"GX result: {'PASS' if validation_results.success else 'FAIL'}")

    if hierarchy_conflicts:
        print("\nCATEGORY HIERARCHY: FAIL")
        print(
            "Level-2 categories associated with multiple level-1 categories:"
        )
        for label, count in hierarchy_conflicts.items():
            print(f"  - {label}: {count} level-1 categories")
    else:
        print("CATEGORY HIERARCHY: PASS")

    print("\nCATEGORY DISTRIBUTIONS")
    for column, counts in profile["category_distributions"].items():
        print(f"\n{column}:")
        for label, count in counts.items():
            print(f"  {label}: {count:,}")

    print("\nTEXT PROFILE")
    for column in ("title", "content"):
        if column in profile["text_statistics"]:
            print(f"\n{column}:")
            print(f"  Length statistics: {profile['text_statistics'][column]}")
            print(f"  Duplicates: {profile['text_duplicates'][column]}")

    print("\nReports saved in reports/gx_raw:")
    print(f"  - {validation_path}")
    print(f"  - {profile_path}")
    print(f"  - {output_dir / 'index.html'}")

    # Open the generated HTML Data Docs in the default local browser.
    context.open_data_docs(site_name=DATA_DOCS_SITE_NAME)

    success = validation_results.success and not hierarchy_conflicts
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())