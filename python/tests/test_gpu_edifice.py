"""The Edifice expansion on the GPU engine, against Rust."""

from types import SimpleNamespace

import numpy as np
import py7wonders
import pytest
import torch

from py7wonders_ml import trainer
from py7wonders_ml.action_net import ActionScoringNet
from py7wonders_ml.gpu_diff import lockstep
from py7wonders_ml.gpu_edifice import EdificeContent


@pytest.fixture(scope="module")
def content():
    return EdificeContent("cpu")


def network(seed: int) -> ActionScoringNet:
    venv = py7wonders.VecEnv(num_envs=1, players=3, edifice=True)
    torch.manual_seed(seed)
    return ActionScoringNet(venv.observation_size, venv.action_size, venv.card_vocab_size, canonical_payments=True).eval()


@pytest.mark.parametrize("players", [3, 4, 5, 6, 7])
def test_lockstep_matches_rust(content, players):
    stats = lockstep(players, "random", games=240, num_envs=80, seed=players * 1000, device="cpu", content=content, edifice=True)
    assert stats["games"] >= 240
    assert stats["discard_build_steps"] > 0
    assert stats["pawn_pick_steps"] > 0
    assert stats["penalty_pick_steps"] > 0
    assert stats["second_effect_seats"] > 0


@pytest.mark.parametrize("players", [3, 6])
def test_a_network_picks_the_same_moves(content, players):
    stats = lockstep(players, "random", games=60, num_envs=30, seed=5, device="cpu", content=content, model=network(1), edifice=True)
    assert stats["policy_disagreements"] == 0


@pytest.mark.parametrize("players", [3, 7])
def test_search_rollouts_match_cpu(players):
    """The same worlds valued on both devices through a whole game, so roots
    draft, join, and pick a pawn's Age and what a penalty takes."""
    model = network(players)
    rng = np.random.default_rng(players)
    venv = py7wonders.VecEnv(num_envs=16, players=players, seed=players, wonder_sides="random", canonical_payments=True, edifice=True)
    args = SimpleNamespace(rollout="network", rollout_depth=0, value_model=None, rollout_sample=False, rollout_opponent_temperature=0.0)
    for _ in range(20):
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
