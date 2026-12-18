"""How much of a game is decided by what a seat can see at a given pick?

    cd python && uv run python -m py7wonders_ml.opening_luck --agent ckpt:PATH [--players 3] [--tables 200]

Self-play with a greedy action-scoring network in every seat. At the first
pick and at later checkpoints, each seat's position is copied ``--worlds``
times with everything that seat cannot see re-dealt: the other hands and the
later ages' decks (``VecEnv.branch``). The copies are played out. Holding
what the seat sees fixed, the spread of its results across copies is luck
still to come; the spread of the group means across seats and tables is what
was already decided. The report gives the decided share of the variance of
winning and of the rank score.

The "boards only" row copies each seat's position from its left
neighbour's view instead: every wonder board is the same, but the seat's
own opening hand is re-dealt (the neighbour's hand stays). Its gap to the
"own view" row at the first pick is what the opening hand adds.
"""

from __future__ import annotations

import argparse

import numpy as np
import py7wonders

from . import action_net, benchmark
from .resources import apply_limits
from .trainer import BRANCH_TABLES_MAX, ROLLOUT_STEPS_MAX, acting_hand_slots, observe_rows, policy_act, step

CHECKPOINT_PICKS = (0, 3, 6, 12)  # table steps before each measurement; 6 picks is an age at 3p


def main() -> None:
    apply_limits()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", required=True, help="ckpt:PATH of an action-scoring network")
    ap.add_argument("--players", type=int, default=3)
    ap.add_argument("--tables", type=int, default=200)
    ap.add_argument("--worlds", type=int, default=16)
    args = ap.parse_args()
    assert 3 <= args.players <= 7, "the base game seats 3 to 7 players"
    assert 0 < args.tables <= 2000, "tables must be in 1..2000"
    assert 2 <= args.worlds <= 64, "worlds must be in 2..64"
    model = benchmark.load_agent(args.agent).model
    model.eval()

    n = args.players
    venv = py7wonders.VecEnv(
        num_envs=args.tables,
        players=n,
        seed=benchmark.DEAL_BASE,
        canonical_payments=action_net.plays_canonical(model),
        pass_gain=action_net.uses_pass_gain(model),
    )
    print(f"{args.agent}: {n}p self-play, {args.tables} tables x {n} seats x {args.worlds} re-dealt worlds")
    print(f"{'what the seat knows':<34}{'decided share of variance':>28}")
    print(f"{'':<34}{'win':>14}{'rank score':>14}")
    picks = 0
    for checkpoint in CHECKPOINT_PICKS:
        while picks < checkpoint:
            play_step(model, venv)
            picks += 1
        if checkpoint == 0:
            report("boards only (own hand re-dealt)", branch_outcomes(model, venv, args.worlds, view_offset=1))
        report(f"own view after {checkpoint} picks", branch_outcomes(model, venv, args.worlds, view_offset=0))


def play_step(model, venv) -> None:
    """One greedy step of the main tables, which must not finish yet."""
    rows, seat_index = observe_rows(venv, None, half=False, hand_slots=acting_hand_slots(model))
    choices = np.full(venv.num_envs * venv.players, -1, np.int32)
    choices[seat_index] = policy_act(model, rows, sample=False)[0].numpy()
    done, _, _ = step(venv, choices)
    assert not done.any(), "a main table finished before the last checkpoint"


def branch_outcomes(model, venv, worlds: int, view_offset: int) -> np.ndarray:
    """Rank score [tables * players, worlds] of each seat in copies re-dealt
    from the view of the seat ``view_offset`` to its left."""
    n = venv.players
    seat_count = venv.num_envs * n
    outcome = np.full((seat_count, worlds), np.nan, np.float32)
    jobs = [(g, w) for g in range(seat_count) for w in range(worlds)]
    chunk = BRANCH_TABLES_MAX // 2
    for start in range(0, len(jobs), chunk):
        part = jobs[start : start + chunk]
        tables = [g // n for g, _ in part]
        viewers = [(g % n + view_offset) % n for g, _ in part]
        seeds = [7_000_003 * g + w for g, w in part]
        branch = venv.branch(tables, viewers, seeds, oracle=False)
        rank = play_out(model, branch)
        for i, (g, w) in enumerate(part):
            outcome[g, w] = rank[i, g % n]
    assert not np.isnan(outcome).any()
    return outcome


def play_out(model, branch) -> np.ndarray:
    copies, n = branch.num_envs, branch.players
    rank = np.full((copies, n), np.nan, np.float32)
    for _ in range(ROLLOUT_STEPS_MAX):
        if not np.isnan(rank[:, 0]).any():
            return rank
        rows, seat_index = observe_rows(branch, None, half=False, hand_slots=acting_hand_slots(model))
        choices = np.full(copies * n, -1, np.int32)
        choices[seat_index] = policy_act(model, rows, sample=False)[0].numpy()
        done, rank_score, _ = step(branch, choices)
        rank[done] = rank_score[done]
    raise AssertionError(f"copies did not finish in {ROLLOUT_STEPS_MAX} steps")


def decided_share(outcome: np.ndarray) -> float:
    """Between-group variance over total, with the group means' own noise removed."""
    worlds = outcome.shape[1]
    within = outcome.var(axis=1, ddof=1).mean()
    between = max(0.0, outcome.mean(axis=1).var(ddof=1) - within / worlds)
    return between / (between + within)


def report(label: str, outcome: np.ndarray) -> None:
    win = (outcome == 1.0).astype(np.float32)
    print(f"{label:<34}{decided_share(win):>14.0%}{decided_share(outcome):>14.0%}")


if __name__ == "__main__":
    main()
