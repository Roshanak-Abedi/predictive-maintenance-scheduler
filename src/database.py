from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import pandas as pd

from data_loader import DEFAULT_DATABASE_PATH, SUBSETS, get_subset_paths, load_cmapss_data, load_rul_file


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"


def create_connection(database_path: Path = DEFAULT_DATABASE_PATH) -> sqlite3.Connection:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(database_path)


def write_dataframe(
    dataframe: pd.DataFrame,
    table_name: str,
    database_path: Path = DEFAULT_DATABASE_PATH,
    if_exists: str = "replace",
) -> None:
    connection = create_connection(database_path)
    try:
        dataframe.to_sql(table_name, connection, if_exists=if_exists, index=False)
    finally:
        connection.close()


def ingest_subset_to_sqlite(
    subset: str,
    data_dir: Path = DATA_DIR,
    database_path: Path = DEFAULT_DATABASE_PATH,
) -> None:
    paths = get_subset_paths(data_dir, subset)
    train_df = load_cmapss_data(paths["train"])
    test_df = load_cmapss_data(paths["test"])
    rul_df = load_rul_file(paths["rul"])

    train_df["dataset_subset"] = subset
    test_df["dataset_subset"] = subset
    rul_df["dataset_subset"] = subset

    write_dataframe(train_df, f"train_{subset.lower()}", database_path=database_path)
    write_dataframe(test_df, f"test_{subset.lower()}", database_path=database_path)
    write_dataframe(rul_df, f"rul_{subset.lower()}", database_path=database_path)


def ingest_all_subsets(
    data_dir: Path = DATA_DIR,
    database_path: Path = DEFAULT_DATABASE_PATH,
) -> None:
    for subset in SUBSETS:
        ingest_subset_to_sqlite(subset=subset, data_dir=data_dir, database_path=database_path)


def main() -> None:
    arguments = parse_args()
    if arguments.subset.lower() == "all":
        ingest_all_subsets(data_dir=arguments.data_dir, database_path=arguments.database_path)
        print(f"Ingested all subsets into {arguments.database_path}")
        return

    ingest_subset_to_sqlite(
        subset=arguments.subset.upper(),
        data_dir=arguments.data_dir,
        database_path=arguments.database_path,
    )
    print(f"Ingested {arguments.subset.upper()} into {arguments.database_path}")


def save_predictions_to_sqlite(
    predictions: pd.DataFrame,
    schedule: pd.DataFrame,
    subset: str,
    database_path: Path = DEFAULT_DATABASE_PATH,
) -> None:
    predictions_to_store = predictions.copy()
    schedule_to_store = schedule.copy()
    predictions_to_store["dataset_subset"] = subset
    schedule_to_store["dataset_subset"] = subset

    write_dataframe(
        predictions_to_store,
        f"predictions_{subset.lower()}",
        database_path=database_path,
    )
    write_dataframe(
        schedule_to_store,
        f"schedule_{subset.lower()}",
        database_path=database_path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load NASA text files into a local SQLite database."
    )
    parser.add_argument(
        "--subset",
        default="all",
        help="Subset to load: FD001, FD002, FD003, FD004, or all.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="Folder containing the NASA text files.",
    )
    parser.add_argument(
        "--database-path",
        type=Path,
        default=DEFAULT_DATABASE_PATH,
        help="Where to create the SQLite database.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
