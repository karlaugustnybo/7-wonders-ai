"""Where the playbook scripts find the repository, y5 and their data.

Data (pickles from the collect scripts, report outputs, generated sections) lives in
`data/playbook/` at the repository root, or in $PLAYBOOK_DATA. The bulky record files
(`*.pkl.gz`, `*.npz`) are regenerated, not committed; the small outputs (facts, tables) are.
"""
import gzip
import os
import pickle
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = Path(os.environ.get("PLAYBOOK_DATA", REPO / "data" / "playbook"))
Y5_PATH = REPO / "checkpoints_hub" / "y5-heavy-forks" / "best.pt"


def read_records(path):
    """Load a gzip-compressed pickle written by write_records (records compress 6-20x)."""
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def write_records(records, path):
    assert str(path).endswith(".pkl.gz"), f"record files are gzip pickles: {path}"
    with gzip.open(path, "wb", compresslevel=6) as f:
        pickle.dump(records, f, protocol=pickle.HIGHEST_PROTOCOL)
