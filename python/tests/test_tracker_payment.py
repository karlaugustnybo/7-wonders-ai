"""Whom to pay when either neighbour costs the same: the batch step's exact
splits, and the choice the search closes with.

    cd python && uv run python -m pytest tests/test_tracker_payment.py
"""

import numpy as np
import pytest

import py7wonders
from py7wonders_ml import trainer
from py7wonders_ml.tracker_api import MODEL_DEFAULT, Advisor, TwinNoise, describe_actions, other_split, search_pick

PLAYERS = 4
needs_model = pytest.mark.skipif(not MODEL_DEFAULT.is_file(), reason="fetch the app's checkpoints first (AGENTS.md)")


def tied_position(seeds: int = 200):
    """A table where seat 0 has a move that can pay either neighbour the
    same: the game as the app logs it, the state, the move's index and the
    other split. Seats play at random, builds with a trade first."""
    for seed in range(seeds):
        env = py7wonders.SevenWondersEnv(players=PLAYERS, seed=seed, wonder_sides="random")
        env.reset()
        rng = np.random.default_rng(seed)
        players = [{"name": f"p{s}", "wonder": int(env.observation(s)["self"]["wonder"])} for s in range(PLAYERS)]
        steps = []
        while not env.is_done():
            state = env.snapshot()
            hand = list(env.observation(0)["hand"])
            moves = describe_actions(state, PLAYERS, 0, True)
            for index, move in enumerate(moves):
                split = other_split(state, PLAYERS, 0, move)
                if split is not None:
                    return {"players": players, "viewer": 0, "steps": steps, "hand": hand}, state, index, move, split
            joint, plays, piled = [None] * PLAYERS, [], None
            for seat in range(PLAYERS):
                listed = describe_actions(state, PLAYERS, seat, True)
                if listed:
                    pick = int(rng.integers(len(listed)))
                    joint[seat] = env.legal_actions(seat, canonical=True)[pick]
                    chosen = listed[pick]
                    piled = {"type": "discard_build", "seat": seat, "card": chosen["card"]} if chosen["free"] == "discard" else piled
                    seen = seat == 0 or chosen["kind"] == "build"
                    plays.append({"seat": seat, "kind": chosen["kind"], "card": chosen["card"] if seen else None, "left": chosen["left"], "right": chosen["right"], "olympia": chosen["free"] == "wonder"})
            steps.append(piled or {"type": "turn", "hand": hand or None, "plays": plays})
            env.step(joint)
    raise AssertionError("no tied payment found")


def one_step(state, index: int, payments):
    """Everyone's coins and points after seat 0 plays ``index`` and the rest their first move."""
    venv = py7wonders.VecEnv(1, players=PLAYERS, seed=0, canonical_payments=True)
    venv.load(0, state)
    counts, *_ = venv.observe(None)
    choices = np.where(np.frombuffer(counts, np.int32) > 0, 0, -1)
    choices[0] = index
    branch = venv.branch([0], [0], [1])  # a copy keeps its table when it steps
    branch.observe(None)
    trainer.step(branch, choices, payments)
    words = np.frombuffer(branch.export_states(), np.int32)
    return words


def test_a_split_moves_only_the_neighbours_coins():
    _, state, index, move, (left, right) = tied_position()
    assert left + right == move["left"] + move["right"]
    listed = one_step(state, index, None)
    same = one_step(state, index, [(0, move["left"], move["right"])])
    assert (listed == same).all(), "naming the listed split changes nothing"
    changed = one_step(state, index, [(0, left, right)]) - listed
    moved = changed[changed != 0]
    assert sorted(moved.tolist()) == sorted([left - move["left"], right - move["right"]]), "one neighbour's coins, to the other"


@pytest.mark.parametrize("wrong", [(1, 0), (0, 1), (50, 50)])
def test_a_split_that_costs_otherwise_is_refused(wrong):
    _, state, index, move, _ = tied_position()
    with pytest.raises(ValueError, match="same cost"):
        one_step(state, index, [(0, move["left"] + wrong[0], move["right"] + wrong[1])])


def test_a_payment_for_a_row_that_does_not_exist_is_refused():
    _, state, index, move, _ = tied_position()
    with pytest.raises(ValueError, match="nothing to pay"):
        one_step(state, index, [(99, move["left"], move["right"])])


def test_twins_draw_the_same_noise_whatever_rows_ask():
    noise = TwinNoise(half=8)
    noise.rows = np.array([1, 5, 9, 13, 14])  # rows 9 and 13 are the twins of 1 and 5
    drawn = noise.gumbel((5, 3))
    assert (drawn[0] == drawn[2]).all() and (drawn[1] == drawn[3]).all()
    assert not (drawn[4] == drawn[0]).any()


def test_the_pick_is_gated_like_the_clients():
    actions = [{"probability": 0.7}, {"probability": 0.2}, {"probability": 0.1}]
    result = lambda score, z: {"score": score, "z": z}
    assert search_pick(actions, [result(0.5, 0.0), result(0.6, 1.0), None]) == 0, "z = 1 is not past the gate"
    assert search_pick(actions, [result(0.5, 0.0), result(0.6, 1.01), None]) == 1
    assert search_pick(actions, [result(0.7, 0.0), result(0.6, -1.0), None]) == 0


@needs_model
def test_the_search_closes_with_whom_to_pay(monkeypatch):
    game, _, index, move, other = tied_position()
    # Whatever the search likes best, look at the tied move.
    monkeypatch.setattr("py7wonders_ml.tracker_api.search_pick", lambda actions, results: index)
    monkeypatch.setattr("py7wonders_ml.tracker_api.save_game", lambda *args: None)
    events = list(Advisor(str(MODEL_DEFAULT)).search({"game": game, "worlds": 8}))
    listed = events[0]["actions"][index]
    assert (listed["kind"], listed["card"]) == (move["kind"], move["card"])
    last = events[-1]
    assert last["type"] == "payment" and last["move"] == index and last["gain"] >= 0
    splits = {(last["left"], last["right"]), (last["instead"]["left"], last["instead"]["right"])}
    assert splits == {(move["left"], move["right"]), other}
    assert all(event["type"] == "progress" for event in events[1:-1])
