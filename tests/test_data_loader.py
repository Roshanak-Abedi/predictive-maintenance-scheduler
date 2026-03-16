from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from data_loader import get_subset_paths, load_subset_frame, validate_subset


def test_validate_subset_accepts_case_insensitive_values():
    assert validate_subset("fd001") == "FD001"


def test_get_subset_paths_builds_expected_filenames():
    paths = get_subset_paths(Path("data"), "FD003")

    assert paths["train"].name == "train_FD003.txt"
    assert paths["test"].name == "test_FD003.txt"
    assert paths["rul"].name == "RUL_FD003.txt"


def test_load_subset_frame_rejects_unknown_split():
    try:
        load_subset_frame("FD001", split="validation")
    except ValueError as error:
        assert "Unsupported split" in str(error)
    else:
        raise AssertionError("Expected ValueError for unsupported split")
