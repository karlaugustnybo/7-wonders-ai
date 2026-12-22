"""Every seat's chance of winning, as the search reports it, and what the
people model expected of a play."""

import numpy as np
import pytest

from py7wonders_ml.tracker_api import expect_play, seat_chances


def test_the_others_split_what_the_viewer_leaves_by_their_wins():
    assert seat_chances(np.array([0.3, 0.6, 0.1]), 1, 0.5) == pytest.approx([0.375, 0.5, 0.125])


def test_others_without_a_win_split_it_evenly():
    assert seat_chances(np.array([0.0, 1.0, 0.0]), 1, 0.98) == pytest.approx([0.01, 0.98, 0.01])


def test_a_face_down_play_counts_every_card_it_could_be():
    actions = [{"kind": k, "card": c, "probability": p} for k, c, p in (("build", 1, 0.3), ("build", 1, 0.1), ("wonder", 1, 0.25), ("wonder", 2, 0.25), ("discard", 1, 0.1))]
    stage = expect_play({"seat": 1, "kind": "wonder", "card": None}, actions)
    assert stage["predicted"] and stage["probability"] == pytest.approx(0.5)
    build = expect_play({"seat": 1, "kind": "build", "card": 1}, actions)
    assert not build["predicted"] and build["probability"] == pytest.approx(0.4)  # both ways to pay
    assert build["likeliest"]["kind"] == "wonder" and build["likeliest"]["card"] is None
