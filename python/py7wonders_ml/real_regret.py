"""Does the app's search judge real human moves correctly?

usage: cd python && uv run python -m py7wonders_ml.real_regret export \\
           --snapshot ../data/bga-snapshots/2026-12-18 --dataset base-v2 --split val --out GAMES.json.gz
       cd python && uv run python -m py7wonders_ml.real_regret judge --games GAMES.json.gz --out OUT.json \\
           [--worlds 64] [--candidates 4] [--games-max N] [--skip N] [--minutes M]
           [--model PATH] [--rollouts SPEC] [--continuation y5|people] [--device cpu|cuda]
       on molab: trainer real-regret --games hf:people/base-v2/base-v2-val-games.json.gz ... (--out is the run folder)

``export`` writes a dataset split's games as ``bga_games.convert`` returns
them: boards, every seat's plays, final scores, skipped seats and ratings,
with no names, player ids or table ids, so a train or validation file can go
to Hugging Face and the search can run on molab. Test is never exported.

``judge`` replays each game. At every human decision it searches, as the app
does (y5 advising, ``--rollouts`` in the other seats, common random numbers
from that seat's view), the network's top moves plus the move the person
made. Per decision it saves each searched move's per-world rank score and
points, which one the person played, the network's value, and the seat's real
final points and rank. Games are numbered, seats are indices.

``--rollouts`` is a field spec with one persona (``search_arena.load_field``:
``PATH@T`` or ``PATH@T^WEIGHT:ANCHOR``). ``--continuation`` picks who plays
the judged seat after its searched move: y5 greedy, as the app assumes (you
follow the advice from then on), or the rollout persona, as a person would go
on playing. ``--worlds 0`` skips the search and records only the moves.
"""
import argparse
import gzip
import json
import os
import time
from pathlib import Path

import numpy as np
import py7wonders
import torch

from py7wonders_ml import action_net, bga_games, bga_own, bga_watch, resources, search_arena, split, trainer
from py7wonders_ml.people_label import played_moves
from py7wonders_ml.tracker_api import REPO, network_moves, rollout


def main(argv: list[str] | None = None) -> None:
    resources.apply_limits()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    exporter = sub.add_parser("export")
    exporter.add_argument("--snapshot", required=True)
    exporter.add_argument("--dataset", required=True)
    exporter.add_argument("--split", choices=("train", "val"), required=True)
    exporter.add_argument("--out", required=True)
    judge_ap = sub.add_parser("judge")
    judge_ap.add_argument("--games", required=True, help="an export's file")
    judge_ap.add_argument("--out", required=True)
    judge_ap.add_argument("--worlds", type=int, default=64)
    judge_ap.add_argument("--candidates", type=int, default=4)
    judge_ap.add_argument("--games-max", type=int, default=1_000_000)
    judge_ap.add_argument("--skip", type=int, default=0)
    judge_ap.add_argument("--minutes", type=float, default=0.0, help="stop after the game that passes this (0: no limit)")
    judge_ap.add_argument("--model", default=str(REPO / "checkpoints_hub/y5-heavy-forks/best.pt"))
    judge_ap.add_argument("--rollouts", default=str(REPO / "checkpoints_hub/people-a/best.pt") + "@0.3")
    judge_ap.add_argument("--continuation", choices=["y5", "people"], default="y5")
    judge_ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    if args.command == "export":
        export(args)
    else:
        judge(args)


def export(args) -> None:
    """Write the split's games, anonymous, as gzipped JSON."""
    snapshot = Path(args.snapshot)
    dataset = split.load(snapshot / f"{args.dataset}.json")
    split.assert_converter_matches(dataset)
    own = bga_own.load()
    games = []
    for table in split.tables(dataset, args.split):
        record = bga_watch.read_record(snapshot / "tables" / f"{table}{bga_watch.RECORD_SUFFIX}")
        assert not own.holds(record), "a dataset holds one of the user's own tables"
        game = bga_games.convert(record)
        text = json.dumps(game)
        for player in record["table"]["players"]:
            assert f'"{player["name"]}"' not in text, "a converted game names a player"
        games.append(game)
    with gzip.open(args.out, "wt") as f:
        json.dump({"dataset": args.dataset, "split": args.split, "games": games}, f)
    print(f"real_regret export: {len(games)} {args.split} games of {args.dataset} to {args.out}", flush=True)


def judge(args) -> None:
    with gzip.open(args.games, "rt") as f:
        exported = json.load(f)
    assert exported["split"] in ("train", "val"), "test games are never judged here"
    model = action_net.load(args.model).to(args.device).eval()
    styles = search_arena.rollout_personas(args.rollouts, model, args.device, {})
    assert len(styles) == 1, "real_regret plays the rollouts with one persona"
    opponents = styles[0]
    rng = np.random.default_rng(0)
    records = []  # one dict per searched decision
    start = time.time()
    games = exported["games"][args.skip : args.skip + args.games_max]
    for number, game in enumerate(games, start=args.skip + 1):
        records.extend(judge_game(args, model, opponents, game, number, rng))
        print(f"game {number} ({len(game['wonders'])}p) done: {len(records)} decisions, {time.time() - start:.0f} s", flush=True)
        # Atomic, after every game: a stopped run keeps the last complete file.
        partial = args.out + ".tmp"
        with open(partial, "w") as f:
            json.dump({"args": vars(args), "split": exported["split"], "decisions": records}, f)
        os.replace(partial, args.out)
        if 0 < args.minutes <= (time.time() - start) / 60:
            print(f"stopping after {args.minutes} minutes", flush=True)
            break


def judge_game(args, model, opponents, game: dict, number: int, rng) -> list[dict]:
    """The searched decisions of one game, every seat's."""
    canonical = action_net.plays_canonical(model)
    bga_games.replay(game)  # raises on a game the engine cannot replay
    players = len(game["wonders"])
    scores = np.array(game["scores"], float)
    ranks = np.array([1.0 + (scores > s).sum() for s in scores])  # 1 = best, ties share
    records = []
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
            rank, points = search_moves(args, model, opponents, venv, seat, searched, count, rng)
            records.append({
                "game": number, "seat": seat, "turn": k, "players": players, "elo": game["elo"][seat],
                "searched": searched, "human": searched.index(human), "top": searched.index(int(order[0])),
                "played_set": [searched.index(i) for i in played if i in searched],
                "probability": probability[searched].tolist(), "value": value,
                "moves": [{key: actions[i][key] for key in ("kind", "card", "stage", "free", "left", "right") if key in actions[i]} for i in searched],
                "rank": rank.tolist(), "points": points.tolist(),
                "final_points": float(scores[seat]), "final_rel": float(scores[seat] - scores.mean()),
                "final_rank": float(ranks[seat]),
            })
    return records


def search_moves(args, model, opponents, venv, seat: int, searched: list[int], count: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Rank score and points [moves, worlds] of each searched move, the
    moves sharing worlds."""
    if args.worlds == 0:
        return np.zeros((len(searched), 0)), np.zeros((len(searched), 0))
    forced = np.repeat(searched, args.worlds)
    seed = int(rng.integers(2**40))
    seeds = (np.tile(np.arange(args.worlds), len(searched)) + seed).tolist()
    branch = venv.branch([0] * len(forced), [seat] * len(forced), seeds)
    if args.continuation == "y5":
        rank, points = rollout(model, opponents, branch, seat, forced, count, rng)
    else:
        rank, points = rollout_people(opponents, branch, seat, forced, count, rng)
    return rank.reshape(len(searched), args.worlds), points.reshape(len(searched), args.worlds)


def rollout_people(opponents, branch, viewer, forced, count, rng):
    """tracker_api.rollout with every seat, the viewer's later moves too,
    played by ``opponents``; only the viewer's first move is forced."""
    players, tables = branch.players, branch.num_envs
    roots = np.arange(tables) * players + viewer
    slots = max(trainer.acting_hand_slots(network) for network in opponents.networks())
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


if __name__ == "__main__":
    main()
