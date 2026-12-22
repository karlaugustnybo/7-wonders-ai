"""Tables dealt with the additional wonders: Carthage's stages that offer two
effects are two moves to the network."""

import numpy as np
import py7wonders
import pytest

WONDER = 1  # the action features' column that marks a stage build


def stage_choices(additional_wonders: bool, leaders: str) -> int:
    """How often, over whole games, a seat could build one stage with one card
    in two ways. Canonical payments leave one way to pay for each."""
    venv = py7wonders.VecEnv(num_envs=32, players=4, seed=3, wonder_sides="random", canonical_payments=True, leaders=leaders, additional_wonders=additional_wonders)
    found = 0
    for _ in range(18):
        counts, _, features, ids = venv.observe()
        counts = np.frombuffer(counts, np.int32)
        features = np.frombuffer(features, np.float32).reshape(-1, venv.action_size)
        ids = np.frombuffer(ids, np.int32)
        ends = np.cumsum(counts)
        for start, end in zip(ends - counts, ends):
            stages = features[start:end][features[start:end, WONDER] > 0]
            cards = ids[start:end][features[start:end, WONDER] > 0]
            _, ways = np.unique(cards, return_counts=True)
            if ways.size and ways.max() > 1:
                assert (ways == 2).all(), "every card builds the same stage"
                assert len(np.unique(stages, axis=0)) > 1, "the network must see which effect it takes"
                found += 1
        venv.step(venv.agent_choices("tuned"))
    return found


@pytest.mark.parametrize("leaders", ["off", "random"])
def test_carthages_two_effects_are_two_moves(leaders):
    assert stage_choices(True, leaders) > 0
    assert stage_choices(False, leaders) == 0
