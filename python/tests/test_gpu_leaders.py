"""The Leaders expansion on the GPU engine, against Rust."""

from types import SimpleNamespace

import numpy as np
import py7wonders
import pytest
import torch

from py7wonders_ml import trainer
from py7wonders_ml.action_net import ActionScoringNet
from py7wonders_ml.gpu_diff import lockstep
from py7wonders_ml.gpu_leaders import LeadersContent


@pytest.fixture(scope="module")
def content():
    return LeadersContent("cpu")


def network(seed: int) -> ActionScoringNet:
    venv = py7wonders.VecEnv(num_envs=1, players=3, leaders="expert")
    torch.manual_seed(seed)
    return ActionScoringNet(venv.observation_size, venv.action_size, venv.card_vocab_size, canonical_payments=True).eval()


@pytest.mark.parametrize("players", [3, 4, 5, 6, 7])
def test_lockstep_matches_rust(content, players):
    stats = lockstep(players, "random", games=160, num_envs=80, seed=players * 1000, device="cpu", content=content, leaders="random")
    assert stats["games"] >= 160
    assert stats["discard_build_steps"] > 0
    assert stats["leader_power_steps"] > 0


@pytest.mark.parametrize("players", [3, 5, 7])
def test_lockstep_matches_rust_with_carthage(players):
    stats = lockstep(players, "random", games=160, num_envs=80, seed=players * 1000, device="cpu", leaders="random", additional_wonders=True)
    assert stats["games"] >= 160
    assert stats["second_effect_seats"] > 0


@pytest.mark.parametrize("additional_wonders", [False, True])
def test_a_network_picks_the_same_moves(additional_wonders):
    stats = lockstep(4, "random", games=48, num_envs=24, seed=5, device="cpu", model=network(1), leaders="expert", additional_wonders=additional_wonders)
    assert stats["policy_disagreements"] == 0


@pytest.mark.parametrize(("players", "additional_wonders"), [(3, False), (7, False), (3, True)])
def test_search_rollouts_match_cpu(players, additional_wonders):
    """The same worlds valued on both devices, from the first draft round to
    the middle of Age I, so roots draft, recruit and play cards."""
    model = network(players)
    rng = np.random.default_rng(players)
    venv = py7wonders.VecEnv(num_envs=8, players=players, seed=players, wonder_sides="random", canonical_payments=True, leaders="expert", additional_wonders=additional_wonders)
    args = SimpleNamespace(rollout="network", rollout_depth=0, value_model=None, rollout_sample=False, rollout_opponent_temperature=0.0)
    for _ in range(9):
        counts = np.frombuffer(venv.observe(None)[0], np.int32)
        roots = rng.choice(np.flatnonzero(counts > 0), size=32)
        forced = rng.integers(counts[roots])
        seeds = rng.integers(2**40, size=32).tolist()
        tables, seats = (roots // players).tolist(), roots % players
        values = [
            trainer.rollout_values(
                model, venv.branch(tables, seats.tolist(), seeds), seats, forced, counts[roots], SimpleNamespace(**vars(args), rollout_device=device)
            )
            for device in ("cpu", "gpu")
        ]
        np.testing.assert_array_equal(*values)
        pick = np.floor(rng.random(len(counts)) * np.maximum(counts, 1)).astype(np.int32)
        venv.step(np.where(counts > 0, pick, -1).astype(np.int32).tobytes())
