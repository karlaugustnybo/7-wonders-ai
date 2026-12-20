"""The performance rating that own_rating and val_rating report."""

import numpy as np
import pytest

from py7wonders_ml.own_rating import performance, performance_weighted


def test_even_score_is_the_opponents_rating():
    assert performance([(1.0, 1600), (0.0, 1600)]) == pytest.approx(1600, abs=0.01)


def test_ten_to_one_is_400_points_above():
    # BGA's Elo: a 400-point gap expects 10/11 of the pairwise score.
    assert performance([(10 / 11, 1500)]) == pytest.approx(1900, abs=0.01)


def test_a_weight_counts_like_repeated_pairs():
    scores, ratings = np.array([1.0, 0.0, 0.5]), np.array([1500.0, 1700.0, 1600.0])
    repeated = performance([(1.0, 1500), (1.0, 1500), (0.0, 1700), (0.5, 1600)])
    assert performance_weighted(scores, ratings, np.array([2.0, 1.0, 1.0])) == pytest.approx(repeated, abs=0.01)


def test_no_weight_has_no_rating():
    with pytest.raises(AssertionError):
        performance_weighted(np.array([1.0]), np.array([1500.0]), np.array([0.0]))
