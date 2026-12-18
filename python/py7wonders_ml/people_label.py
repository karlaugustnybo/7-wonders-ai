"""Label finished BGA tables for ``people fit``: one row per human decision.

    cd python && uv run python -m py7wonders_ml.people_label \\
        --tables /tmp/bga-snapshot --model MODEL --out people.pt

Rebuilds each table with the table tracker (``bga_games``,
``py7wonders.track``), so it runs where that engine is built. See
``people`` for what a row means. Shards hold no names or table ids.
"""

from __future__ import annotations

from .resources import apply_limits

apply_limits()

import argparse
import hashlib
from pathlib import Path

import numpy as np
import py7wonders
import torch

from . import action_net, bga_games, bga_own, bga_watch
from .people import SHARD_VERSION
from .trainer import Rows, acting_hand_slots, concat, observe_rows, observe_threads


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tables", required=True, help="a snapshot of bga_watch's table records")
    ap.add_argument("--model", required=True, help="a network whose input flags (payments, pass gain, hands) the rows follow")
    ap.add_argument("--out", required=True, help="the shard to write")
    label(ap.parse_args(argv))


def label(args) -> None:
    model = action_net.load(args.model)
    flags = {
        "canonical": action_net.plays_canonical(model),
        "pass_gain": action_net.uses_pass_gain(model),
        "hand_slots": acting_hand_slots(model),
    }
    parts: list[Rows] = []
    games, halves, players, elos = [], [], [], []
    outcomes = {"games": 0, "skipped": 0, "own": 0, "unplayable": 0, "forced": 0, "skipped_seat": 0}
    own = bga_own.load()
    for path in bga_watch.record_paths(Path(args.tables)):
        record = bga_watch.read_record(path)
        if not bga_games.finished_base_game(record):
            continue
        if own.holds(record):
            outcomes["own"] += 1  # the user's own play is partly the AI's
            continue
        try:
            game = bga_games.convert(record)
            bga_games.replay(game)
        except (bga_games.Skip, ValueError):
            outcomes["skipped"] += 1
            continue
        index = outcomes["games"]
        outcomes["games"] += 1
        for rows, rating in game_rows(game, flags, outcomes):
            parts.append(rows)
            elos.append(np.array(rating))
            games.append(np.full(len(rows), index))
            halves.append(np.full(len(rows), table_half(record)))
            players.append(np.full(len(rows), len(game["wonders"])))
    rows = concat(parts)
    shard = {
        "version": torch.tensor(SHARD_VERSION),
        "obs": rows.obs,
        "action_features": rows.action_features,
        "action_ids": rows.action_ids.int(),
        "counts": rows.counts.int(),
        "hands": rows.hands,
        "played": rows.policy_target > 0,
        "game": torch.from_numpy(np.concatenate(games)).int(),
        "half": torch.from_numpy(np.concatenate(halves)).to(torch.int8),
        "players": torch.from_numpy(np.concatenate(players)).to(torch.int8),
        "elo": torch.from_numpy(np.concatenate(elos)).to(torch.int16),
        **{key: torch.tensor(value) for key, value in flags.items()},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(shard, args.out)
    half_rows = [int((shard["half"] == h).sum()) for h in (0, 1)]
    print(
        f"label: {len(rows)} decisions from {outcomes['games']} games (halves {half_rows[0]} / {half_rows[1]} rows); "
        f"skipped {outcomes['skipped']} tables and {outcomes['own']} of your own, {outcomes['forced']} one-move and "
        f"{outcomes['unplayable']} unmatched and {outcomes['skipped_seat']} timed-out-seat decisions; wrote {args.out}",
        flush=True,
    )


def game_rows(game: dict, flags: dict, outcomes: dict):
    """One ``(Rows, ratings)`` per turn: each seat's decision that had a
    choice, with ``policy_target`` spread over the moves that fit what it
    played, and the BGA rating of the seat behind each row."""
    count = len(game["wonders"])
    for k, step in enumerate(game["steps"]):
        if step["type"] != "turn":
            continue
        state = bga_games.replay(game, before=k)
        venv = py7wonders.VecEnv(1, players=count, seed=0, canonical_payments=flags["canonical"], pass_gain=flags["pass_gain"], threads=observe_threads())
        venv.load(0, state)
        observed, seats = observe_rows(venv, None, half=True, hand_slots=flags["hand_slots"])
        env = py7wonders.SevenWondersEnv(players=count, seed=0)
        env.reset()
        env.restore(state)
        kept, ratings = [], []
        for play in step["plays"]:
            if play["seat"] in game["skipped"]:
                outcomes["skipped_seat"] += 1
                continue
            assert play["seat"] in seats, "a seat played but does not act"
            position = list(seats).index(play["seat"])
            actions = env.legal_actions(play["seat"], canonical=flags["canonical"])
            offset, width = int(observed.offsets[position]), int(observed.counts[position])
            assert [a[1] for a in actions] == (observed.action_ids[offset : offset + width] - 1).tolist(), "the network's moves are in another order"
            played = played_moves(actions, play, flags["canonical"])
            if width == 1:
                outcomes["forced"] += 1
            elif not played:
                outcomes["unplayable"] += 1
            else:
                observed.policy_target[[offset + i for i in played]] = 1.0 / len(played)
                observed.target[position] = played[0]
                kept.append(position)
                ratings.append(game["elo"][play["seat"]])
        if kept:
            yield observed.select(torch.tensor(kept)), ratings


def played_moves(actions: list[tuple], play: dict, canonical: bool) -> list[int]:
    """Indices of the legal moves that fit ``play``: its kind, its card when
    it was seen, and the coins it paid each neighbour when moves differ by
    payment. Empty when none fits."""
    matches = [i for i, a in enumerate(actions) if a[0] == play["kind"] and play["card"] in (None, a[1])]
    if not canonical and play["kind"] != "discard":
        matches = [i for i in matches if payment(actions[i])[3:5] == (play["left"], play["right"])]
    assert len(matches) <= 1 or play["card"] is None, f"{len(matches)} legal moves fit one seen build"
    return matches


def payment(action: tuple) -> tuple:
    return tuple(action[2] if action[0] == "build" else action[3])


def table_half(record: dict) -> int:
    """0 or 1, fixed per table, so the split holds as the snapshot grows."""
    digest = hashlib.sha256(str(record["table"]["id"]).encode()).digest()
    return digest[0] & 1


if __name__ == "__main__":
    main()
