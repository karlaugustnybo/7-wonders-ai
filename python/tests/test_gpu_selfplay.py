"""``selfplay --rollout-device gpu`` gives the network what VecEnv gives it.

The GPU path's rows, logits and moves are checked against Rust's on CPU
torch: a model it trains is the same checkpoint as one trained on VecEnv.

    cd python && PYTHONPATH=. uv run pytest -q tests/test_gpu_selfplay.py
"""

import dataclasses
from pathlib import Path

import numpy as np
import py7wonders
import pytest
import torch

from py7wonders_ml import action_net, gpu_selfplay, trainer
from py7wonders_ml.gpu_diff import _compare, state_words_rust
from py7wonders_ml.gpu_engine import PHASE_OVER, Content, Engine
from py7wonders_ml.personas import Persona
from py7wonders_ml.trainer import act_on_device, flat_scores, learner_seats, observe_rows, opponent_table

BENCH = Path(__file__).resolve().parents[2] / "bench"
CHAMPION = str(BENCH / "champion.pt")
RIVAL = str(BENCH / "rival.pt")


def logits_of(model, rows) -> torch.Tensor:
    with torch.no_grad():
        return flat_scores(model, rows.obs, rows.action_features, rows.action_ids, rows.counts, rows.hands.long(), rows.counts.numpy())[0]


@pytest.mark.parametrize(("players", "sides"), [(3, "day"), (5, "random"), (7, "random"), (7, "night")])
def test_rows_logits_and_moves_match_vecenv(players, sides):
    """Lockstep with VecEnv over whole games: every step's rows equal
    ``observe_rows``' bit for bit, the logits match, and the GPU's sampled
    moves, played in both engines, keep their states identical. Seats go to
    the learner, a plain opponent and an anchored one, as training seats them."""
    tables, seed = 24, 31 * players
    torch.manual_seed(players)
    model = action_net.load(CHAMPION).eval()
    rival = action_net.load(RIVAL).eval()
    members = [Persona(rival, temperature=0.5), Persona(rival, temperature=1.0, anchor=model, anchor_weight=0.3)]
    venv = py7wonders.VecEnv(num_envs=tables, players=players, seed=seed, wonder_sides=sides, canonical_payments=True)
    engine = Engine(Content("cpu"), players, sides, "eager")
    state = engine.setup(list(range(seed, seed + tables)))
    seeds = np.arange(seed, seed + tables, dtype=np.uint64)
    learner = learner_seats(seeds, players, 0.4).reshape(-1)
    owner = np.where(learner, -1, np.repeat(opponent_table(seeds, 1.0, np.array([0.5, 0.5])), players))
    assert (owner == -1).any() and (owner == 0).any() and (owner == 1).any(), "every kind of seat plays"
    decisions = 0
    for _ in range(trainer.ROLLOUT_STEPS_MAX):
        # VecEnv re-deals a finished table; the GPU's stays over, so only
        # the tables the GPU still plays are compared.
        playing = state.phase.numpy() != PHASE_OVER
        observed = gpu_selfplay.observe(engine, state)
        if observed is None:
            assert not playing.any(), "the GPU has tables but no acting seats"
            break
        every, every_index = observe_rows(venv, None, half=False)
        keep = np.flatnonzero(playing[every_index // players])
        rust, index = every.select(torch.from_numpy(keep)), every_index[keep]
        _compare("seats", index, observed.seat_index)
        _compare("counts", rust.counts.numpy(), observed.rows.counts.numpy())
        _compare("observations", rust.obs.numpy(), observed.rows.obs.numpy())
        _compare("action features", rust.action_features.numpy(), observed.rows.action_features.numpy())
        _compare("card ids", rust.action_ids.numpy(), observed.rows.action_ids.numpy())
        torch.testing.assert_close(logits_of(model, observed.rows), logits_of(model, rust), rtol=0, atol=1e-5)
        choices = np.full(tables * players, -1, np.int32)
        choices[every_index] = 0  # Rust's re-dealt tables play anything
        act_on_device(model, members, observed.rows, observed.seat_index, owner[observed.seat_index], choices)
        decisions += len(index)
        done, rank_score, scores = venv.step(choices.tobytes())
        g_done, g_rank, g_scores = engine.step(state, observed.derived, observed.legal, observed.engine_choices(choices))
        done = np.frombuffer(done, np.uint8).astype(bool)
        _compare("done", done[playing], g_done.numpy()[playing])
        _compare("rank score", np.frombuffer(rank_score, np.float32).reshape(tables, players)[playing], g_rank.numpy()[playing])
        _compare("scores", np.frombuffer(scores, np.float32).reshape(tables, players)[playing], g_scores.numpy()[playing])
        still = playing & ~done
        _compare("state words", state_words_rust(venv, tables)[still], engine.to_words(state).numpy()[still])
    else:
        raise AssertionError("games did not end")
    assert decisions >= tables * players * 18 * 0.9, "whole games were played"


def test_sampling_matches_the_policy_over_rusts_legal_actions():
    """The GPU path's moves are drawn from softmax(logits / T) over Rust's
    legal actions (duplicates collapsed): one position's rows, repeated,
    sample each action as often as its probability says."""
    players, tables, draws = 7, 4, 3000
    model = action_net.load(CHAMPION).eval()
    engine = Engine(Content("cpu"), players, "random", "eager")
    state = engine.setup(list(range(5, 5 + tables)))
    venv = py7wonders.VecEnv(num_envs=tables, players=players, seed=5, wonder_sides="random", canonical_payments=True)
    for _ in range(3):  # a few moves in, so the hands differ from the deal
        observed = gpu_selfplay.observe(engine, state)
        choices = np.full(tables * players, -1, np.int32)
        choices[observed.seat_index] = 0
        engine.step(state, observed.derived, observed.legal, observed.engine_choices(choices))
        observe_rows(venv, None, half=False)
        venv.step(choices.tobytes())
    observed = gpu_selfplay.observe(engine, state)
    rust, _ = observe_rows(venv, None, half=False)
    for temperature, owner in ((1.0, -1), (0.5, 0)):
        rows = repeated(observed.rows, draws)
        seat_index = np.arange(len(rows))
        choices = np.full(len(rows), -1, np.int32)
        act_on_device(model, [Persona(model, temperature=temperature)], rows, seat_index, np.full(len(rows), owner), choices)
        logits = logits_of(model, rust)
        counts = rust.counts.numpy()
        for i, start in enumerate(rust.offsets.numpy()):
            p = torch.softmax(logits[start : start + counts[i]] / temperature, 0).numpy()
            seen = np.bincount(choices[i * draws : (i + 1) * draws], minlength=counts[i]) / draws
            # Five standard errors of a frequency, at the worst case p = 1/2.
            assert np.abs(seen - p).max() < 5 * 0.5 / np.sqrt(draws), f"row {i} at T={temperature}"


def repeated(rows, times: int):
    """Each of ``rows`` ``times`` times in a row, as acting reads them."""
    index = np.repeat(np.arange(len(rows)), times)
    counts = rows.counts.numpy()[index]
    positions = trainer.ragged_positions(rows.offsets.numpy()[index], counts)
    kept = torch.from_numpy(counts)
    return dataclasses.replace(
        rows,
        obs=rows.obs[index],
        action_features=rows.action_features[positions],
        action_ids=rows.action_ids[positions],
        counts=kept,
        offsets=torch.cumsum(kept, 0) - kept,
        hands=rows.hands[index],
    )


def test_iteration_trains_on_whole_games(tmp_path):
    """One iteration through the trainer's own entry: every table plays to
    its end and each learner turn is one row."""
    args = trainer.parse_args(
        ["selfplay", "--out", str(tmp_path), "--init", CHAMPION, "--players", "3,4", "--games", "16", "--ppo-epochs", "1", "--device", "cpu",
         "--canonical-payments", "--rollout-device", "gpu", "--shaping", "0.5", "--self-play-share", "0.5", "--opponent", RIVAL, "--opponent-share", "1"]
    )
    venvs = trainer.make_venvs(args)
    model = trainer.initial_model(args, venvs[0])
    opponents = trainer.initial_opponents(args, venvs[0])
    tables = gpu_selfplay.setup(args, model, opponents)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-6)
    stats = gpu_selfplay.iteration(args, model, optimizer, tables, np.random.default_rng(0), trainer.Stopwatch(), opponents)
    assert stats["games"] == 16
    seeds = [np.arange(t.seed_base, t.seed_base + t.count, dtype=np.uint64) for t in tables]
    learner_turns = sum(learner_seats(s, t.engine.players, 0.5).sum() for s, t in zip(seeds, tables))
    assert 18 * learner_turns <= stats["rows"] <= 21 * learner_turns
    assert np.isfinite(stats["pi_loss"]) and np.isfinite(stats["v_loss"])
    assert tables[0].dealt == 8, "the next iteration deals fresh tables"


@pytest.mark.parametrize(
    "flags",
    [
        ["--self-play-share", "1"],  # no --canonical-payments
        ["--canonical-payments", "--self-play-share", "0.5"],  # the teacher would fill seats
        ["--canonical-payments", "--self-play-share", "0.5", "--opponent", RIVAL, "--opponent-share", "0.5"],
        ["--canonical-payments", "--self-play-share", "1", "--memory"],
        ["--canonical-payments", "--self-play-share", "1", "--games", str(2 * gpu_selfplay.TABLES_MAX + 2)],
    ],
)
def test_refuses_what_it_does_not_play(tmp_path, flags):
    with pytest.raises(AssertionError):
        trainer.parse_args(["selfplay", "--out", str(tmp_path), "--init", CHAMPION, "--players", "3,7", "--rollout-device", "gpu", *flags])
