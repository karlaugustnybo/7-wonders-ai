"""The fidelity simulator measures seats as bga_eda does a real game.

    cd python && uv run python -m pytest tests/test_fidelity.py
"""

import numpy as np

from py7wonders_ml import fidelity
from py7wonders_ml.bga_eda import AGES, COLOURS, describe
from py7wonders_ml.search_arena import load_field

TURNS = 3 * fidelity.TURNS_PER_AGE


def test_every_turn_is_counted_once_in_its_age():
    seats = fidelity.simulate(load_field("tuned", "cpu"), players=3, tables=6, sides="night")
    moves = sum(seats[f"cards_{colour}_age{age}"] for colour in COLOURS for age in AGES)
    moves = moves + sum(seats[f"{kind}_age{age}"] for kind in ("discard", "wonder") for age in AGES)
    # Extra turns (Babylon, Halikarnassos) add moves; none go missing.
    assert (moves >= TURNS).all()
    assert (moves <= TURNS + 3).all()  # at most one extra move per age
    # Age III deals no brown or grey cards, and guilds come only in age III.
    assert not seats["cards_brown_age3"].any()
    assert not seats["cards_purple_age1"].any()
    assert (seats["won"].sum() <= 6) and (seats["won"].sum() >= 1)
    assert np.allclose(seats["points_relative"].reshape(6, 3).sum(1), 0)
    assert (seats["night"] == 1).all()


def test_compare_scores_identical_distributions_zero():
    values = np.arange(100, dtype=float)
    real = {"seats": 100, "points_total": describe(values), "won": describe(values % 2), "points_guild": describe(values)}
    rows = {row["measure"]: row for row in fidelity.compare({"points_total": values, "won": values % 2}, real)}
    assert rows["points_total"]["w1_sd"] == 0
    assert rows["won"]["w1_sd"] is None  # binary: compared by mean only
    shifted = {row["measure"]: row for row in fidelity.compare({"points_total": values + 10, "won": values % 2}, real)}
    assert shifted["points_total"]["w1_sd"] > 0.3

