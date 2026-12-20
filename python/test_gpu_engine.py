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


@pytest.mark.parametrize("divisor", [2, 3, 4, 5, 6, 7, 10, 20, 50])
def test_ratio_rounds_as_rust(divisor):
    """Schema-v3 divides small integers and halves; Rust rounds the f32
    quotient once. CUDA computes a division by a scalar as a multiply by
    the reciprocal, so the float64 route must round right even that way."""
    import numpy as np
    import torch

    from py7wonders_ml.gpu_engine import _ratio

    x = np.arange(-400, 2001, dtype=np.float32) / np.float32(2)  # -200 to 1000 in halves
    rust = x / np.float32(divisor)
    by_reciprocal = (torch.from_numpy(x).double() * (1 / divisor)).float().numpy()
    np.testing.assert_array_equal(by_reciprocal.view(np.int32), rust.view(np.int32))
    np.testing.assert_array_equal(_ratio(torch.from_numpy(x), divisor).numpy().view(np.int32), rust.view(np.int32))
    # The f32 reciprocal, what CUDA did before, is off for some values.
    if divisor & (divisor - 1):
        assert ((x * (np.float32(1) / np.float32(divisor))) != rust).any()


@pytest.mark.parametrize("players", [3, 7])
def test_search_rollouts_match_cpu(players):
    """`--rollout-device gpu` values the same worlds as the VecEnv path:
    random roots and forced moves at several depths into Age I and II."""
    from types import SimpleNamespace

    import numpy as np
    import torch

    import py7wonders
    from py7wonders_ml import trainer
    from py7wonders_ml.action_net import ActionScoringNet

    torch.manual_seed(players)
    model = ActionScoringNet(309, 46, 150, canonical_payments=True).eval()
    rng = np.random.default_rng(players)
    venv = py7wonders.VecEnv(num_envs=8, players=players, seed=players, wonder_sides="random", canonical_payments=True)
    args = SimpleNamespace(rollout="network", rollout_depth=0, value_model=None, rollout_sample=False, rollout_opponent_temperature=0.0)
    for _ in range(9):
        counts = np.frombuffer(venv.observe(None)[0], np.int32)
        acting = np.flatnonzero(counts > 0)
        roots = rng.choice(acting, size=32)
        forced = rng.integers(counts[roots])
        seeds = rng.integers(2**40, size=32).tolist()
        tables, seats = (roots // players).tolist(), roots % players
        values = {}
        for device in ("cpu", "gpu"):
            branch = venv.branch(tables, seats.tolist(), seeds)
            if device == "gpu":
                # GPU rollouts play several branches as one batch.
                branch = [venv.branch(tables[:20], seats[:20].tolist(), seeds[:20]), venv.branch(tables[20:], seats[20:].tolist(), seeds[20:])]
            values[device] = trainer.rollout_values(
                model, branch, seats, forced, counts[roots], SimpleNamespace(**vars(args), rollout_device=device)
            )
        np.testing.assert_array_equal(values["cpu"], values["gpu"])
        pick = np.floor(rng.random(len(counts)) * np.maximum(counts, 1)).astype(np.int32)
        venv.step(np.where(counts > 0, pick, -1).astype(np.int32).tobytes())


def test_gpu_search_labels_match_cpu(monkeypatch):
    """GPU labelling forks a chunk in several branches and plays them as one
    batch; its labels match VecEnv's, which forks one branch per chunk."""
    from types import SimpleNamespace

    import numpy as np
    import torch

    import py7wonders
    from py7wonders_ml import offline_exit, trainer
    from py7wonders_ml.action_net import ActionScoringNet

    # 2 candidates x 4 worlds: VecEnv's chunk is 2 rows; the GPU's 6 rows in 3 branches.
    monkeypatch.setattr(trainer, "BRANCH_TABLES_MAX", 16)
    monkeypatch.setattr(trainer, "GPU_SEARCH_TABLES_MAX", 48)
    torch.manual_seed(4)
    model = ActionScoringNet(309, 46, 150, canonical_payments=True).eval()
    venv = py7wonders.VecEnv(num_envs=4, players=4, seed=4, wonder_sides="random", canonical_payments=True)
    rows, seat_index = trainer.observe_rows(venv, None, half=False)
    open_rows = np.arange(len(seat_index))
    labels = {}
    for device in ("cpu", "gpu"):
        args = SimpleNamespace(
            candidates=2,
            worlds=4,
            search_worlds_max=0,
            search_oracle=False,
            rollout="network",
            rollout_depth=0,
            rollout_sample=False,
            rollout_opponent_temperature=0.0,
            value_model=None,
            rollout_device=device,
        )
        labels[device] = offline_exit.search_labels(args, model, venv, rows, seat_index, open_rows, np.random.default_rng(4))
    assert len(open_rows) == 16
    for key in ("candidates", "mean", "z", "worlds_played"):
        np.testing.assert_array_equal(labels["cpu"][key], labels["gpu"][key])
