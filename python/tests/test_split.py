"""The split rule and the test-set guard (docs/roadmap.md, "The test set is sealed").

    cd python && uv run python -m pytest tests/test_split.py
"""

import pytest

from py7wonders_ml import split

# Table ids found to hash into each bucket under SALT "7w-split-v1:".
BUCKET_IDS = {0: 1000225, 79: 1000209, 80: 1000051, 89: 1000069, 90: 1000039, 99: 1000050}


def test_bucket_boundaries():
    for index, table in BUCKET_IDS.items():
        assert split.bucket(table) == index
    assert split.split_of(BUCKET_IDS[0]) == "train"
    assert split.split_of(BUCKET_IDS[79]) == "train"
    assert split.split_of(BUCKET_IDS[80]) == "val"
    assert split.split_of(BUCKET_IDS[89]) == "val"
    assert split.split_of(BUCKET_IDS[90]) == "test"
    assert split.split_of(BUCKET_IDS[99]) == "test"


def test_split_is_a_function_of_the_id_alone():
    # Pinned: a change to the salt or the rule would move tables between
    # splits, which must never happen once the test set is sealed. A string
    # id and an int id are the same table.
    assert split.bucket("123") == 58
    assert split.bucket(812345678) == 10
    assert split.split_of("1000039") == split.split_of(1000039) == "test"


def test_select_takes_exact_count_in_hash_order():
    ids = [str(n) for n in range(500)]
    chosen, reserve = split.select(ids, 100)
    assert len(chosen) == 100
    assert len(reserve) == 400
    assert chosen == sorted(ids, key=split.digest)[:100]
    # More tables later can push tables into the reserve, never reorder them.
    grown, grown_reserve = split.select(ids + [str(n) for n in range(500, 2000)], 100)
    old = set(ids)
    assert [t for t in grown + grown_reserve if t in old] == chosen + reserve


def test_select_refuses_too_few():
    with pytest.raises(ValueError):
        split.select(["1", "2"], 3)
    chosen, reserve = split.select(["1", "2", "3"], 3)
    assert len(chosen) == 3 and reserve == []


def test_test_split_is_sealed():
    dataset = {"splits": {"train": ["1"], "val": ["2"], "test": ["3"]}}
    assert split.tables(dataset, "train") == ["1"]
    assert split.tables(dataset, "val") == ["2"]
    with pytest.raises(split.SealedSplit):
        split.tables(dataset, "test")
    assert split.tables(dataset, "test", final_test=True) == ["3"]
    with pytest.raises(ValueError):
        split.tables(dataset, "validation")
