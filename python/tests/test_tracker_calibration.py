"""The win chance the app shows for a move's share of won worlds.

    cd python && uv run python -m pytest tests/test_tracker_calibration.py
"""

import numpy as np
import pytest

from py7wonders_ml.tracker_api import calibrated_win


def test_matches_the_fitted_map():
    # The values EXPERIMENTS.md quotes for the map (c2, a = 0.77, b = -0.04).
    shown = calibrated_win(np.array([0.05, 0.20, 0.50, 0.80, 0.95]), 256)
    assert np.allclose(shown, [0.09, 0.25, 0.49, 0.74, 0.90], atol=0.01)


def test_certain_shares_keep_a_chance_and_the_order():
    shares = np.array([0.0, 0.25, 0.75, 1.0])
    shown = calibrated_win(shares, 256)
    assert 0.0 < shown[0] < 0.02, "a move that won no world still shows a small chance"
    assert 0.98 < shown[-1] < 1.0, "a move that won every world is not certain"
    assert np.all(np.diff(shown) > 0), "the map keeps the moves' order"


def test_needs_a_world():
    with pytest.raises(AssertionError):
        calibrated_win(np.array([0.5]), 0)
