"""Does the app's search judge real human moves correctly?

usage: cd python && uv run python -m py7wonders_ml.real_regret TABLES OUT.json --split train|val [--worlds 64] [--candidates 4] [--games N] [--skip N]
         [--continuation y5|people]

``--continuation`` picks who plays the judged seat after its searched move:
y5 greedy, as the app assumes (you follow the advice from then on), or the
rollout persona, as a person would go on playing. ``--worlds 0`` skips the
search and records only the moves, to annotate an earlier run.

Replays finished BGA base tables. At every human decision it searches, as
the app does (y5 advising, people-a@0.3 in the other seats, common random
numbers from that seat's view), the network's top moves plus the move the
person made. Per decision it saves each searched move's mean points, rank
score and win rate, which one the person played, the network's value, and
the seat's real final points and rank. Holds no names or table ids: games
are numbered, seats are indices. ``--split`` keeps the tables of one split
(``split.py``); test is never read here.
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import py7wonders

from py7wonders_ml import (
    action_net,
    bga_games,
    bga_own,
    bga_watch,
    resources,
    split,
    trainer,
)
from py7wonders_ml.people_label import played_moves
from py7wonders_ml.personas import Persona
from py7wonders_ml.tracker_api import REPO, network_moves, rollout

ap = argparse.ArgumentParser()
ap.add_argument("tables")
ap.add_argument("out")
ap.add_argument("--split", choices=("train", "val"), required=True)
ap.add_argument("--worlds", type=int, default=64)
ap.add_argument("--candidates", type=int, default=4)
ap.add_argument("--games", type=int, default=1_000_000)
ap.add_argument("--skip", type=int, default=0)
ap.add_argument("--model", default=str(REPO / "checkpoints_hub/y5-heavy-forks/best.pt"))
ap.add_argument("--rollouts", default=str(REPO / "checkpoints_hub/people-a/best.pt"))
ap.add_argument("--temperature", type=float, default=0.3)
ap.add_argument("--continuation", choices=["y5", "people"], default="y5")
args = ap.parse_args()
resources.apply_limits()


def rollout_people(opponents, branch, viewer, forced, count, rng):
    """tracker_api.rollout with every seat, the viewer's later moves too,
    played by ``opponents``; only the viewer's first move is forced."""
    players, tables = branch.players, branch.num_envs
    roots = np.arange(tables) * players + viewer
    slots = trainer.acting_hand_slots(opponents.model)
    rank = np.full(tables, np.nan, np.float32)
    points = np.full(tables, np.nan, np.float32)
    for t in range(trainer.ROLLOUT_STEPS_MAX):
        rows, seat_index = trainer.observe_rows(branch, None, half=False, hand_slots=slots)
        choices = np.full(tables * players, -1, np.int32)
        choices[seat_index] = opponents.act(rows, rng)
        if t == 0:
            row_of_seat = np.full(tables * players, -1)
            row_of_seat[seat_index] = np.arange(len(seat_index))
            assert (row_of_seat[roots] >= 0).all(), "the viewer does not act in a world"
            assert (rows.counts.numpy()[row_of_seat[roots]] == count).all(), "a world changed the viewer's moves"
            choices[roots] = forced
        done, rank_score, scores = trainer.step(branch, choices)
        finished = done & np.isnan(rank)
        rank[finished] = rank_score[finished, viewer]
        points[finished] = scores[finished, viewer]
        if not np.isnan(rank).any():
            return rank, points
    raise AssertionError(f"rollouts did not finish in {trainer.ROLLOUT_STEPS_MAX} steps")

model = action_net.load(args.model).eval()
opponents = Persona(action_net.load(args.rollouts).eval(), args.temperature)
canonical = action_net.plays_canonical(model)
own = bga_own.load()
rng = np.random.default_rng(0)

records = []  # one dict per searched decision
games_done = 0
paths = bga_watch.record_paths(Path(args.tables))
start = time.time()
for path in paths:
    record = bga_watch.read_record(path)
    if split.split_of(record["table"]["id"]) != args.split:
        continue
    if not bga_games.finished_base_game(record) or own.holds(record):
        continue
    try:
        game = bga_games.convert(record)
        bga_games.replay(game)
    except (bga_games.Skip, ValueError):
        continue
    games_done += 1
    if games_done <= args.skip:
        continue
    if games_done > args.skip + args.games:
        break
    players = len(game["wonders"])
    scores = np.array(game["scores"], float)
    ranks = np.array([1.0 + (scores > s).sum() for s in scores])  # 1 = best, ties share
    for k, step in enumerate(game["steps"]):
        if step["type"] != "turn":
            continue
        state = bga_games.replay(game, before=k)
        seats = [p["seat"] for p in step["plays"] if p["seat"] not in game["skipped"]]
        venv, moves = network_moves(model, state, players, seats)
        if venv is None:
            continue
        env = py7wonders.SevenWondersEnv(players=players, seed=0)
        env.reset()
        env.restore(state)
        for play in step["plays"]:
            seat = play["seat"]
            if seat not in seats:
                continue
            actions, value = moves[seat]
            count = len(actions)
            if count < 2:
                continue
            legal = env.legal_actions(seat, canonical=canonical)
            assert len(legal) == count, "the engine and the network list different moves"
            played = played_moves(legal, play, canonical)
            if not played:
                continue
            probability = np.array([a["probability"] for a in actions])
            human = max(played, key=lambda i: probability[i])  # the payment variant the network likes best
            order = np.argsort(-probability, kind="stable")
            searched = sorted(set(order[: args.candidates].tolist()) | {human})
            if args.worlds > 0:
                forced = np.repeat(searched, args.worlds)
                seed = int(rng.integers(2**40))
                seeds = (np.tile(np.arange(args.worlds), len(searched)) + seed).tolist()
                branch = venv.branch([0] * len(forced), [seat] * len(forced), seeds)
                if args.continuation == "y5":
                    rank, points = rollout(model, opponents, branch, seat, forced, count, rng)
                else:
                    rank, points = rollout_people(opponents, branch, seat, forced, count, rng)
                rank = rank.reshape(len(searched), args.worlds)
                points = points.reshape(len(searched), args.worlds)
            else:
                rank = points = np.zeros((len(searched), 0))
            records.append({
                "game": games_done, "seat": seat, "turn": k, "players": players, "elo": game["elo"][seat],
                "searched": searched, "human": searched.index(human), "top": searched.index(int(order[0])),
                "played_set": [searched.index(i) for i in played if i in searched],
                "probability": probability[searched].tolist(), "value": value,
                "moves": [{key: actions[i][key] for key in ("kind", "card", "stage", "free", "left", "right") if key in actions[i]} for i in searched],
                "rank": rank.tolist(), "points": points.tolist(),
                "final_points": float(scores[seat]), "final_rel": float(scores[seat] - scores.mean()),
                "final_rank": float(ranks[seat]),
            })
    print(f"game {games_done} ({players}p) done: {len(records)} decisions, {time.time() - start:.0f} s", flush=True)
    # Save after every game, so a stopped run keeps what it reached.
    # Atomic: a run stopped mid-write keeps the previous complete file.
    partial = args.out + ".tmp"
    with open(partial, "w") as f:
        json.dump({"args": vars(args), "decisions": records}, f)
    os.replace(partial, args.out)
