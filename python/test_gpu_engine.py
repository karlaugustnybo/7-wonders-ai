"""The GPU engine plays exactly as Rust: a small lockstep run per configuration.

The full 100k-game run is `python -m py7wonders_ml.gpu_diff --games 100000`
on molab; this keeps every player count and side choice covered locally.
"""

import pytest

from py7wonders_ml.gpu_diff import lockstep
from py7wonders_ml.gpu_engine import SIDES, Content


@pytest.fixture(scope="module")
def content():
    return Content("cpu")


@pytest.mark.parametrize("sides", SIDES)
@pytest.mark.parametrize("players", [3, 4, 5, 6, 7])
def test_lockstep_matches_rust(content, players, sides):
    # 48 tables over 96 games: every table is re-dealt at least once.
    stats = lockstep(
        players,
        sides,
        games=96,
        num_envs=48,
        seed=players * 1000,
        device="cpu",
        content=content,
    )
    assert stats["games"] >= 96
