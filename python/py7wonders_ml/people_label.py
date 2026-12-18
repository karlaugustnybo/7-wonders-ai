"""Label a BGA dataset for ``people fit``: one row per human decision.

    cd python && uv run python -m py7wonders_ml.people_label \\
        --snapshot ../data/bga-snapshots/2026-12-18 --dataset base-v1 --split train \\
        --model MODEL --out OUT_DIR

Reads the tables of one split of a frozen dataset version (``split``); the
test split needs ``--final-test`` (docs/roadmap.md, "The test set is
sealed"). Rebuilds each table with the table tracker (``bga_games``,
``py7wonders.track``), so it runs where that engine is built, and writes
one shard per ``--games-per-shard`` games so memory stays bounded. See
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

from . import action_net, bga_games, bga_own, bga_watch, split
from .people import SHARD_VERSION
from .trainer import Rows, acting_hand_slots, concat, observe_rows, observe_threads

NIGHT_WONDERS = frozenset(bga_games.BOARDS[k] for k in range(len(bga_games.BOARD_ORDER) + 1, 2 * len(bga_games.BOARD_ORDER) + 1))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--snapshot", required=True, help="the snapshot folder holding tables/ and the dataset")
    ap.add_argument("--dataset", required=True, help="the dataset version in the snapshot, e.g. base-v1")
    ap.add_argument("--split", required=True, choices=split.SPLITS)
    ap.add_argument("--final-test", action="store_true", help="a phase's final evaluation: allows --split test")
    ap.add_argument("--model", required=True, help="a network whose input flags (payments, pass gain, hands) the rows follow")
    ap.add_argument("--out", required=True, help="the folder to write shards to")
    ap.add_argument("--games-per-shard", type=int, default=1000)
    label(ap.parse_args(argv))


def label(args) -> None:
    snapshot = Path(args.snapshot)
    dataset = split.load(snapshot / f"{args.dataset}.json")
    split.assert_converter_matches(dataset)
    ids = split.tables(dataset, args.split, final_test=args.final_test)
    model = action_net.load(args.model)
    flags = {
        "canonical": action_net.plays_canonical(model),
        "pass_gain": action_net.uses_pass_gain(model),
        "hand_slots": acting_hand_slots(model),
    }
    own = bga_own.load()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    assert args.games_per_shard > 0
    for part, start in enumerate(range(0, len(ids), args.games_per_shard)):
        chunk = ids[start : start + args.games_per_shard]
        path = out / f"{args.dataset}-{args.split}-{part:02d}.pt"
        shard, outcomes = label_tables(snapshot, chunk, flags, own)
        shard.update(split=args.split, dataset=args.dataset)
        torch.save(shard, path)
        print(
            f"label: {path.name}: {len(shard['counts'])} decisions from {outcomes['games']} games; "
            f"{outcomes['forced']} one-move, {outcomes['unplayable']} unmatched and {outcomes['skipped_seat']} timed-out-seat decisions",
            flush=True,
        )


def label_tables(snapshot: Path, ids: list[str], flags: dict, own: bga_own.Own) -> tuple[dict, dict]:
    """One shard's tensors for ``ids``, every one of which must replay: the
    dataset froze them as eligible at this converter."""
    parts: list[Rows] = []
    columns: dict[str, list[np.ndarray]] = {key: [] for key in ("game", "half", "players", "elo", "turn", "night", "score", "rank")}
    outcomes = {"games": 0, "unplayable": 0, "forced": 0, "skipped_seat": 0}
    for table in ids:
        record = bga_watch.read_record(snapshot / "tables" / f"{table}{bga_watch.RECORD_SUFFIX}")
        assert not own.holds(record), "a dataset holds one of the user's own tables"
        game = bga_games.convert(record)
        bga_games.replay(game)
        index = outcomes["games"]
        outcomes["games"] += 1
        ranks = seat_ranks(game["scores"])
        for rows, seats, turn in game_rows(game, flags, outcomes):
            n = len(rows)
            parts.append(rows)
            columns["game"].append(np.full(n, index))
            columns["half"].append(np.full(n, table_half(record)))
            columns["players"].append(np.full(n, len(game["wonders"])))
            columns["elo"].append(np.array([game["elo"][s] for s in seats]))
            columns["turn"].append(np.full(n, turn))
            columns["night"].append(np.array([game["wonders"][s] in NIGHT_WONDERS for s in seats]))
            columns["score"].append(np.array([game["scores"][s] for s in seats]))
            columns["rank"].append(np.array([ranks[s] for s in seats]))
    rows = concat(parts)
    dtypes = {"game": torch.int32, "half": torch.int8, "players": torch.int8, "elo": torch.int16, "turn": torch.int8, "night": torch.bool, "score": torch.int16, "rank": torch.int8}
    shard = {
        "version": torch.tensor(SHARD_VERSION),
        "obs": rows.obs,
        "action_features": rows.action_features,
        "action_ids": rows.action_ids.int(),
        "counts": rows.counts.int(),
        "hands": rows.hands,
        "played": rows.policy_target > 0,
        **{key: torch.from_numpy(np.concatenate(values)).to(dtypes[key]) for key, values in columns.items()},
        **{key: torch.tensor(value) for key, value in flags.items()},
    }
    for key in columns:
        assert len(shard[key]) == len(rows), f"{key} has {len(shard[key])} rows, the moves {len(rows)}"
    return shard, outcomes


def seat_ranks(scores: list[int]) -> list[int]:
    """1 for the best score; tied seats share the better rank (BGA breaks
    ties on coins, which the final score does not hold)."""
    return [1 + sum(other > score for other in scores) for score in scores]


def game_rows(game: dict, flags: dict, outcomes: dict):
    """One ``(Rows, seats, turn)`` per turn: each seat's decision that had a
    choice, with ``policy_target`` spread over the moves that fit what it
    played, the seat behind each row, and the turn's index (0-17; Babylon's extra
    turn shares the turn before it)."""
    count = len(game["wonders"])
    turn = -1
    for k, step in enumerate(game["steps"]):
        if step["type"] != "turn":
            continue
        if not babylon_extra(step, game["wonders"]):
            turn += 1
        assert 0 <= turn < bga_games.TURNS, f"turn {turn} out of range"
        state = bga_games.replay(game, before=k)
        venv = py7wonders.VecEnv(1, players=count, seed=0, canonical_payments=flags["canonical"], pass_gain=flags["pass_gain"], threads=observe_threads())
        venv.load(0, state)
        observed, seats = observe_rows(venv, None, half=True, hand_slots=flags["hand_slots"])
        env = py7wonders.SevenWondersEnv(players=count, seed=0)
        env.reset()
        env.restore(state)
        kept, seats_kept = [], []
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
                seats_kept.append(play["seat"])
        if kept:
            yield observed.select(torch.tensor(kept)), seats_kept, turn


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


def babylon_extra(step: dict, wonders: list[int]) -> bool:
    """Babylon (Night)'s extra turn: its seat alone plays the age's last
    card (the rule ``bga_games.babylon_last`` also uses)."""
    return len(step["plays"]) == 1 and wonders[step["plays"][0]["seat"]] == bga_games.BOARDS[9]


def table_half(record: dict) -> int:
    """0 or 1, fixed per table, so the split holds as the snapshot grows."""
    digest = hashlib.sha256(str(record["table"]["id"]).encode()).digest()
    return digest[0] & 1


if __name__ == "__main__":
    main()
