"""Which split a BGA table belongs to: train, val or test, forever.

The bucket depends only on the table id (docs/roadmap.md, "The test set is
sealed"), so converter fixes and new games never move a table between
splits. Every reader of BGA tables filters by split, and nothing reads test
outside a phase's final evaluation. Phase 0 grows this module into the
dataset builder: eligibility, round counts and the manifest.
"""

from __future__ import annotations

import hashlib

SALT = "7w-split-v1:"
BUCKETS = 100
TRAIN_BUCKET_END = 80  # buckets [0, 80) are train
VAL_BUCKET_END = 90  # [80, 90) are validation, [90, 100) test
SPLITS = ("train", "val", "test")


def bucket(table_id: int | str) -> int:
    digest = hashlib.sha256(f"{SALT}{table_id}".encode()).hexdigest()
    return int(digest, 16) % BUCKETS


def split_of(table_id: int | str) -> str:
    index = bucket(table_id)
    if index < TRAIN_BUCKET_END:
        return "train"
    if index < VAL_BUCKET_END:
        return "val"
    return "test"
