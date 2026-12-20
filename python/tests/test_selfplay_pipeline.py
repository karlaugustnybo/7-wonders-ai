"""Selfplay's batched bookkeeping and device-side acting match what they replaced.

    cd python && uv run python -m pytest tests/test_selfplay_pipeline.py
"""

from pathlib import Path

import numpy as np
import py7wonders
import torch

from py7wonders_ml import action_net, trainer
from py7wonders_ml.personas import Persona
from py7wonders_ml.trainer import Played, Rows, act_on_device, observe_rows, policy_act, segment_argmax, segment_logsumexp, settle_games

CHAMPION = str(Path(__file__).resolve().parents[2] / "bench" / "champion.pt")


def reference_gae(trajectory: list[tuple[Played, int]], reward: np.ndarray, aux: np.ndarray, seat: int, lam: float) -> None:
    """The per-seat loop ``settle_games`` replaced (trainer.finish_trajectories)."""
    next_value = float(reward[seat])
    next_potential = 0.0
    advantage = 0.0
    for p, i in reversed(trajectory):
        v = float(p.value[i])
        potential = float(p.potential[i])
        delta = float(p.reward[i]) + (next_potential - potential) + next_value - v
        advantage = delta + lam * advantage
        p.value_target[i] = advantage + v
        p.aux_target[i] = aux[seat]
        next_value, next_potential = v, potential


def random_batch(rng, tables: int, players: int, steps: int):
    """Steps with a random subset of seats acting, and tables finishing at
    random steps, some twice, some never."""
    played, finishes = [], {}
    for t in range(steps):
        seat_index = np.sort(rng.choice(tables * players, size=rng.integers(1, tables * players), replace=False))
        n = len(seat_index)
        values = [rng.random(n).astype(np.float32) for _ in range(3)]
        p = Played(None, np.ones(n, np.int64), seat_index, values[0], values[1], values[2], step=t)
        played.append(p)
        ended = np.nonzero(rng.random(tables) < 0.15)[0]
        if len(ended):
            scores = rng.integers(20, 70, size=(len(ended), players)).astype(np.float32)
            finishes[t] = (ended, rng.random((len(ended), players)).astype(np.float32), trainer.aux_targets(scores))
    return played, finishes


def test_settle_games_matches_the_per_seat_loop():
    rng = np.random.default_rng(3)
    tables, players, lam = 6, 3, 0.9
    played, finishes = random_batch(rng, tables, players, steps=40)
    settle_games(played, finishes, tables * players, players, lam)
    expected = [(np.full(len(p.seat_index), np.nan, np.float32), np.full((len(p.seat_index), action_net.AUX_OUTPUTS), np.nan, np.float32)) for p in played]
    reference = [Played(None, p.counts, p.seat_index, p.value, p.potential, p.reward, p.step, *e) for p, e in zip(played, expected)]
    pending: list[list[tuple[Played, int, int]]] = [[] for _ in range(tables)]
    for p in reference:
        for i, s in enumerate(p.seat_index.tolist()):
            pending[s // players].append((p, i, s % players))
        for e, reward, aux in zip(*finishes.get(p.step, ([], [], []))):
            rows, pending[e] = pending[e], []
            for seat in range(players):
                reference_gae([(q, i) for q, i, s in rows if s == seat], reward, aux, seat, lam)
    unfinished = 0
    for p, r in zip(played, reference):
        np.testing.assert_array_equal(p.value_target, r.value_target)
        np.testing.assert_array_equal(p.aux_target, r.aux_target)
        unfinished += int(np.isnan(p.value_target).sum())
    assert 0 < unfinished < sum(len(p.seat_index) for p in played), "the batch mixes finished and unfinished rows"


def test_segment_argmax_takes_the_first_best_and_logsumexp_matches():
    logits = torch.tensor([1.0, 3.0, 3.0, -2.0, 0.5, 0.5, 7.0])
    counts = torch.tensor([3, 1, 3])
    offsets = torch.cumsum(counts, 0) - counts
    row = torch.repeat_interleave(torch.arange(3), counts)
    assert segment_argmax(logits, row, offsets, 3).tolist() == [1, 0, 2]
    expected = torch.stack([torch.logsumexp(logits[o : o + c], 0) for o, c in zip(offsets.tolist(), counts.tolist())])
    torch.testing.assert_close(segment_logsumexp(logits, row, 3), expected)


def test_gumbel_draws_follow_the_softmax():
    torch.manual_seed(0)
    logits = torch.tensor([0.0, 1.0, -1.0, 2.0])
    draws = 20000
    row = torch.arange(draws).repeat_interleave(4)
    offsets = torch.arange(draws) * 4
    tiled = logits.repeat(draws)
    choice = segment_argmax(tiled + trainer.gumbel_noise(tiled), row, offsets, draws)
    frequency = torch.bincount(choice, minlength=4).float() / draws
    torch.testing.assert_close(frequency, torch.softmax(logits, 0), atol=0.015, rtol=0)


def test_act_on_device_scores_like_policy_act():
    model = action_net.load(CHAMPION)
    canonical = action_net.plays_canonical(model)
    venv = py7wonders.VecEnv(num_envs=16, players=4, seed=5, canonical_payments=canonical)
    rows, seat_index = observe_rows(venv, None, half=False)
    # Every other row plays a greedy league member, the rest the learner.
    owner = np.where(np.arange(len(rows)) % 2 == 0, -1, 0)
    choices = np.full(venv.num_envs * venv.players, -1, np.int32)
    torch.manual_seed(1)
    played = act_on_device(model, [Persona(model, 0.0)], rows, seat_index, owner, choices)
    learner = np.nonzero(owner < 0)[0]
    member = np.nonzero(owner == 0)[0]
    np.testing.assert_array_equal(played.seat_index, seat_index[learner])
    greedy, _, _ = policy_act(model, rows.select(torch.from_numpy(member)), sample=False)
    np.testing.assert_array_equal(choices[seat_index[member]], greedy.numpy())
    own = rows.select(torch.from_numpy(learner))
    with torch.no_grad():
        logits, value = trainer.flat_forward(model, own)
    padded = trainer.pad_logits(own, logits, torch.arange(len(own)))
    logp = torch.distributions.Categorical(logits=padded).log_prob(played.inputs.target)
    torch.testing.assert_close(played.inputs.logp, logp, atol=1e-5, rtol=0)
    np.testing.assert_allclose(played.value, value.numpy(), atol=1e-6)
    np.testing.assert_array_equal(choices[played.seat_index], played.inputs.target.numpy())
    assert (choices[seat_index] >= 0).all(), "every acting row got a move"


def test_agent_choices_seats_limit_the_work():
    venv = py7wonders.VecEnv(num_envs=8, players=5, seed=2)
    venv.observe(None)
    every = np.frombuffer(venv.agent_choices("tuned"), np.int32)
    seats = np.arange(len(every)) % 3 == 0
    some = np.frombuffer(venv.agent_choices("tuned", seats.astype(np.uint8).tobytes()), np.int32)
    np.testing.assert_array_equal(some[seats], every[seats])
    assert (some[~seats] == -1).all()


def test_redeal_started_puts_every_table_at_its_first_turn():
    venv = py7wonders.VecEnv(num_envs=6, players=3, seed=4)
    assert venv.redeal_started() == 0, "fresh deals have not started"
    for _ in range(3):
        venv.observe(None)
        venv.step(venv.agent_choices("tuned"))
    seeds = venv.seeds()
    assert venv.redeal_started() == 6
    assert not set(venv.seeds()) & set(seeds), "each re-deal takes a new seed"
    assert venv.redeal_started() == 0, "the re-dealt tables stand at their first turn"


def test_selfplay_iteration_trains_on_whole_games_with_sync_tables(tmp_path):
    torch.manual_seed(0)
    model = action_net.load(CHAMPION)
    args = trainer.parse_args(
        ["selfplay", "--out", str(tmp_path), "--init", CHAMPION, "--players", "3", "--num-envs", "16", "--games", "16", "--ppo-epochs", "1", "--device", "cpu", "--sync-tables", "--opponent", CHAMPION, "--opponent-share", "0.5", "--shaping", "0.5", "--self-play-share", "0"]
        + (["--canonical-payments"] if action_net.plays_canonical(model) else [])
    )
    venvs = trainer.make_venvs(args)
    opponents = trainer.initial_opponents(args, venvs[0])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-6)
    rng = np.random.default_rng(0)
    for _ in range(2):
        stats = trainer.selfplay_iteration(args, model, optimizer, venvs, rng, trainer.Stopwatch(), opponents)
        # One learner per table and every game whole: one row per learner turn.
        assert stats["games"] == 16
        assert 16 * 18 <= stats["rows"] <= 16 * 21
        assert np.isfinite(stats["pi_loss"]) and np.isfinite(stats["v_loss"])


def test_parallel_tables_play_every_count(tmp_path):
    """One thread per player count gathers the same games and rows per game."""
    torch.manual_seed(0)
    model = action_net.load(CHAMPION)
    args = trainer.parse_args(
        ["selfplay", "--out", str(tmp_path), "--init", CHAMPION, "--players", "3,4", "--num-envs", "8", "--games", "16", "--ppo-epochs", "1", "--device", "cpu", "--sync-tables", "--parallel-tables", "--opponent", CHAMPION, "--opponent-share", "0.5", "--self-play-share", "0"]
        + (["--canonical-payments"] if action_net.plays_canonical(model) else [])
    )
    venvs = trainer.make_venvs(args)
    opponents = trainer.initial_opponents(args, venvs[0])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-6)
    stats = trainer.selfplay_iteration(args, model, optimizer, venvs, np.random.default_rng(0), trainer.Stopwatch(), opponents)
    assert stats["games"] == 16
    assert 16 * 18 <= stats["rows"] <= 16 * 21


def test_host_and_device_acting_train_the_same_rows(tmp_path, monkeypatch):
    """The host path (forced) fills the same fields; its rows count the same per game."""
    torch.manual_seed(0)
    model = action_net.load(CHAMPION)
    args = trainer.parse_args(
        ["selfplay", "--out", str(tmp_path), "--init", CHAMPION, "--players", "3", "--num-envs", "8", "--games", "8", "--ppo-epochs", "1", "--device", "cpu", "--sync-tables", "--self-play-share", "1"]
        + (["--canonical-payments"] if action_net.plays_canonical(model) else [])
    )
    venvs = trainer.make_venvs(args)
    opponents = trainer.initial_opponents(args, venvs[0])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-6)
    monkeypatch.setattr(trainer, "acts_on_device", lambda *_: False)
    stats = trainer.selfplay_iteration(args, model, optimizer, venvs, np.random.default_rng(0), trainer.Stopwatch(), opponents)
    assert stats["games"] == 8
    assert 8 * 3 * 18 <= stats["rows"] <= 8 * 3 * 21
    assert isinstance(stats["kl"], float)


def test_rows_select_with_positions_matches_without():
    venv = py7wonders.VecEnv(num_envs=4, players=3, seed=1)
    rows, _ = observe_rows(venv, None, half=False)
    index = torch.tensor([0, 2, 5])
    positions = torch.from_numpy(trainer.ragged_positions(rows.offsets.numpy()[[0, 2, 5]], rows.counts.numpy()[[0, 2, 5]]))
    a, b = rows.select(index), rows.select(index, positions)
    for name in vars(a):
        torch.testing.assert_close(getattr(a, name), getattr(b, name), equal_nan=True)
    assert isinstance(a, Rows)


def test_greedy_act_matches_policy_act():
    """Rollouts' argmax: the same moves and values as the padded path, across several steps."""
    model = action_net.load(CHAMPION).eval()
    venv = py7wonders.VecEnv(num_envs=32, players=5, seed=3, canonical_payments=action_net.plays_canonical(model))
    for _ in range(4):
        rows, seat_index = trainer.observe_rows(venv, None, half=False, hand_slots=trainer.acting_hand_slots(model))
        choice, value = trainer.greedy_act(model, rows)
        expected, _, expected_value = trainer.policy_act(model, rows, sample=False)
        assert torch.equal(choice, expected)
        assert torch.allclose(value, expected_value, atol=1e-5)
        choices = np.full(32 * 5, -1, np.int32)
        choices[seat_index] = choice.numpy()
        trainer.step(venv, choices)


def test_interleave_takes_turns_and_keeps_order():
    trace = []

    def player(name: str, waits: int):
        for k in range(waits):
            trace.append((name, k))
            yield
        return name

    # The shorter player finishes first; results still come back in order.
    assert trainer.interleave([player("long", 3), player("short", 1)]) == ["long", "short"]
    assert trace == [("long", 0), ("short", 0), ("long", 1), ("long", 2)]
    assert trainer.drain(player("alone", 0)) == "alone"
