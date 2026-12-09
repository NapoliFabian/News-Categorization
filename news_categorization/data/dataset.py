import argparse
from pathlib import Path

import pandas as pd

URL = "https://zenodo.org/record/7394851/files/MN-DS-news-classification.csv?download=1"


def main(force: bool = False) -> None:

    # dataset.py è in <root>/news-categorization/data/dataset.py
    repo_root = Path(__file__).resolve().parents[2]
    output_dir = repo_root / "data" / "raw"
    output_path = output_dir / "MN-DS-news-classification.csv"

    # Verifica se il file esiste già e non è vuoto (st_size > 0)
    if not force and output_path.exists() and output_path.stat().st_size > 0:
        print(f"Dataset already in {output_path}. Skip download.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading dataset from Zenodo...")
    df = pd.read_csv(URL)

    df.to_csv(output_path, index=False)
    print(
        f"Dataset saved in: {output_path} (rows: {len(df)}, columns: {len(df.columns)})"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Scarica il dataset MN-DS in data/raw/."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Forza il riscaricamento anche se il file esiste già.",
    )
    args = parser.parse_args()
    main(force=args.force)
