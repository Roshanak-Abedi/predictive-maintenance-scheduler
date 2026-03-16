from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import List

import pandas as pd


OPERATIONAL_SETTINGS: List[str] = ["setting_1", "setting_2", "setting_3"]
SENSOR_COLUMNS: List[str] = [f"sensor_{index}" for index in range(1, 22)]
DATA_COLUMNS: List[str] = ["engine_id", "cycle"] + OPERATIONAL_SETTINGS + SENSOR_COLUMNS
SUBSETS: List[str] = ["FD001", "FD002", "FD003", "FD004"]
DATA_SPLITS: List[str] = ["train", "test"]
DEFAULT_DATABASE_PATH = Path(__file__).resolve().parents[1] / "data" / "predictive_maintenance.db"


def validate_subset(subset: str) -> str:
    normalized = subset.upper()
    if normalized not in SUBSETS:
        raise ValueError(f"Unsupported subset '{subset}'. Expected one of: {', '.join(SUBSETS)}")
    return normalized


def get_subset_paths(data_dir: str | Path, subset: str) -> dict[str, Path]:
    data_root = Path(data_dir)
    normalized_subset = validate_subset(subset)
    return {
        "train": data_root / f"train_{normalized_subset}.txt",
        "test": data_root / f"test_{normalized_subset}.txt",
        "rul": data_root / f"RUL_{normalized_subset}.txt",
    }


def load_cmapss_data(file_path: str | Path) -> pd.DataFrame:
    """Load the NASA C-MAPSS text file into a tidy dataframe."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path.resolve()}")

    dataframe = pd.read_csv(path, sep=r"\s+", header=None, engine="python")

    # Some C-MAPSS files contain trailing empty columns caused by spacing.
    if dataframe.shape[1] > len(DATA_COLUMNS):
        dataframe = dataframe.iloc[:, : len(DATA_COLUMNS)]

    dataframe.columns = DATA_COLUMNS
    return dataframe


def load_rul_file(file_path: str | Path) -> pd.DataFrame:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"RUL file not found at {path.resolve()}")

    dataframe = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    dataframe = dataframe.dropna(axis=1, how="all")
    dataframe.columns = ["rul"]
    dataframe["engine_id"] = range(1, len(dataframe) + 1)
    return dataframe[["engine_id", "rul"]]


def load_cmapss_subset(data_dir: str | Path, subset: str) -> dict[str, pd.DataFrame]:
    paths = get_subset_paths(data_dir, subset)
    return {
        "train": load_cmapss_data(paths["train"]),
        "test": load_cmapss_data(paths["test"]),
        "rul": load_rul_file(paths["rul"]),
    }


def load_subset_frame(
    subset: str,
    split: str = "train",
    source: str = "text",
    data_dir: str | Path = Path(__file__).resolve().parents[1] / "data",
    database_path: str | Path = DEFAULT_DATABASE_PATH,
) -> pd.DataFrame:
    normalized_subset = validate_subset(subset)
    normalized_split = split.lower()
    if normalized_split not in DATA_SPLITS:
        raise ValueError(f"Unsupported split '{split}'. Expected one of: {', '.join(DATA_SPLITS)}")

    if source == "sqlite":
        return load_from_sqlite(
            f"{normalized_split}_{normalized_subset.lower()}",
            database_path=database_path,
        )

    return load_cmapss_subset(data_dir, normalized_subset)[normalized_split]


def load_from_sqlite(
    table_name: str, database_path: str | Path = DEFAULT_DATABASE_PATH
) -> pd.DataFrame:
    connection = sqlite3.connect(Path(database_path))
    try:
        return pd.read_sql_query(f"SELECT * FROM {table_name}", connection)
    finally:
        connection.close()
