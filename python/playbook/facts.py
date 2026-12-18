"""Named numbers for the playbook: reports save them, gen_doc fills them into doc/part1.md.

A report builds one `Facts`, adds every number the guide quotes, and saves it as
DATA/facts/REPORT.json. Keys are "REPORT.name"; a value per player count is a dict keyed by n.
The template refers to them as F["REPORT.name"] and formats them with the helpers in fmt.py,
so no number in the guide is typed by hand.
"""
import json

import numpy as np
from paths import DATA

FACTS_DIR = DATA / "facts"


class Facts:
    def __init__(self, report):
        self.report = report
        self.values = {}

    def add(self, name, value, n=None):
        """Store `value` under `name`, or under `name` for player count `n`. Each slot is written once."""
        value = _plain(value)
        if n is None:
            assert name not in self.values, f"{self.report}.{name} added twice"
            self.values[name] = value
            return
        per_count = self.values.setdefault(name, {})
        assert isinstance(per_count, dict), f"{self.report}.{name} is not per count"
        assert n not in per_count, f"{self.report}.{name} added twice for {n}p"
        per_count[n] = value

    def save(self):
        FACTS_DIR.mkdir(parents=True, exist_ok=True)
        path = FACTS_DIR / f"{self.report}.json"
        path.write_text(json.dumps(self.values, indent=1, sort_keys=True, default=str))
        print(f"saved {len(self.values)} facts to {path}")


def _plain(value):
    """numpy scalars and tuples to JSON-friendly Python values."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _keys_to_int(d):
    if isinstance(d, dict):
        return {(int(k) if isinstance(k, str) and k.isdigit() else k): _keys_to_int(v) for k, v in d.items()}
    return d


def load_all():
    """Every saved fact as {"REPORT.name": value}."""
    out = {}
    for path in sorted(FACTS_DIR.glob("*.json")):
        for name, value in json.loads(path.read_text()).items():
            out[f"{path.stem}.{name}"] = _keys_to_int(value)
    return out
