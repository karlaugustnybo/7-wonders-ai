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

A Leaders dataset (``bga_leaders``) adds a row per recruitment and leader
power; the draft is hidden, so nobody's picks are rows. An Edifice dataset
adds the picks that follow a turn: a pawn's Age, a card or tokens to give back.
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

NIGHT_WONDERS = frozenset(
    index
    for index, _name, side in [*py7wonders.catalog()[1], *py7wonders.additional_boards(), *py7wonders.leader_catalog()[1], *py7wonders.edifice_catalog()[1]]
    if side == "night"
)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--snapshot", required=True, help="the snapshot folder holding tables/ and the dataset")
    ap.add_argument("--dataset", required=True, help="the dataset version in the snapshot, e.g. base-v1, or a dataset's .json file")
    ap.add_argument("--split", required=True, choices=split.SPLITS)
    ap.add_argument("--final-test", action="store_true", help="a phase's final evaluation: allows --split test")
    ap.add_argument("--model", required=True, help="a network whose input flags (payments, pass gain, hands) the rows follow")
    ap.add_argument("--out", required=True, help="the folder to write shards to")
    ap.add_argument("--games-per-shard", type=int, default=1000)
    label(ap.parse_args(argv))


def label(args) -> None:
    snapshot = Path(args.snapshot)
    path = Path(args.dataset)
    dataset = split.load(path if path.suffix == ".json" else snapshot / f"{args.dataset}.json")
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
        path = out / f"{dataset['name']}-{args.split}-{part:02d}.pt"
        shard, outcomes = label_tables(snapshot, chunk, flags, own)
        shard.update(split=args.split, dataset=dataset["name"])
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
        games = split.converter(split.variant(record))
        game = games.convert(record)
        games.replay(game)
        index = outcomes["games"]
        outcomes["games"] += 1
        ranks = seat_ranks(game["scores"])
        for rows, seats, turn in game_rows(games, game, flags, outcomes):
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


def game_rows(games, game: dict, flags: dict, outcomes: dict):
    """One ``(Rows, seats, turn)`` per step that people choose in: each seat's
    decision that had a choice, with ``policy_target`` spread over the moves
    that fit what it played, the seat behind each row, and the turn's index
    (0-17). Babylon's extra turn, a board's leader power and an Edifice's pick
    share the turn before them, a recruitment the turn after it."""
    count = len(game["wonders"])
    leaders = "standard" if "expert" in game else "off"  # either deck reads the same
    edifice = "edifices" in game
    turn = -1
    for k, step in enumerate(game["steps"]):
        if step["type"] not in ("turn", "recruit", "leader_power", "choose"):
            continue
        if step["type"] == "turn" and not babylon_extra(step, game["wonders"]):
            turn += 1
        shown = turn + 1 if step["type"] == "recruit" else max(turn, 0)
        assert 0 <= shown < bga_games.TURNS, f"turn {shown} out of range"
        state = games.replay(game, before=k)
        venv = py7wonders.VecEnv(1, players=count, seed=0, canonical_payments=flags["canonical"], pass_gain=flags["pass_gain"], threads=observe_threads(), leaders=leaders, edifice=edifice)
        venv.load(0, state)
        observed, seats = observe_rows(venv, None, half=True, hand_slots=flags["hand_slots"])
        env = py7wonders.SevenWondersEnv(players=count, seed=0, leaders=leaders != "off", edifice=edifice)
        env.reset()
        env.restore(state)
        kept, seats_kept = [], []
        for play in step["picks"] if step["type"] == "choose" else step["plays"]:
            if play["seat"] in game["skipped"]:
                outcomes["skipped_seat"] += 1
                continue
            assert play["seat"] in seats, "a seat played but does not act"
            position = list(seats).index(play["seat"])
            offset, width = int(observed.offsets[position]), int(observed.counts[position])
            moves = slice(offset, offset + width)
            actions = env.legal_actions(play["seat"], canonical=flags["canonical"])
            assert action_ids(actions, step["type"], venv) == observed.action_ids[moves].tolist(), "the network's moves are in another order"
            if step["type"] == "turn":
                played = played_moves(actions, play, flags["canonical"])
            elif step["type"] == "choose":
                played = [actions.index(chosen(play))]
            else:
                played = played_leader_moves(actions, play)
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
            yield observed.select(torch.tensor(kept)), seats_kept, shown


def action_ids(actions: list[tuple], step: str, venv: py7wonders.VecEnv) -> list[int]:
    """The card ids the network reads for ``actions``, a seat's moves at a
    ``step`` of this type. The picks that name no card share one."""
    if step == "choose":
        content = py7wonders.edifice_content()
        return [content["first_removed_id"] + value if kind == "card" else content["pick_id"] for _, kind, value in actions]
    first_id = 1 if step == "turn" else venv.first_leader_id
    return [first_id + action[1] for action in actions]


def chosen(pick: dict) -> tuple:
    """A log's ``pick`` as the engine lists it among the legal moves. A pawn's
    Age is logged as 1-3."""
    if pick["kind"] == "age":
        return ("choose", "age", pick["picked"][0] - 1)
    if pick["kind"] == "card":
        return ("choose", "card", pick["picked"][0])
    return ("choose", "tokens", list(pick["picked"]))


def played_moves(actions: list[tuple], play: dict, canonical: bool) -> list[int]:
    """Indices of the legal moves that fit ``play``: its kind, its card when
    it was seen, and the coins it paid each neighbour when moves differ by
    payment. Empty when none fits."""
    matches = [i for i, a in enumerate(actions) if logged_kind(a) == play["kind"] and play["card"] in (None, a[1])]
    if not canonical and play["kind"] != "discard":
        matches = [i for i in matches if payment(actions[i])[3:5] == (play["left"], play["right"])]
    assert len(matches) <= 1 or play["card"] is None, f"{len(matches)} legal moves fit one seen build"
    return matches


def played_leader_moves(actions: list[tuple], play: dict) -> list[int]:
    """``played_moves`` for a leader step: a leader recruited or entombed is
    seen, one sold or built under a stage is not."""
    matches = [i for i, a in enumerate(actions) if logged_kind(a) == play["kind"] and play["leader"] in (None, a[1])]
    assert len(matches) <= 1 or play["leader"] is None, f"{len(matches)} legal moves fit one seen leader"
    return matches


def logged_kind(action: tuple) -> str:
    """What a log calls ``action``: a stage by the effect its builder picks
    and whether it joins the Age's Edifice."""
    kind = {"wonder_leader": "wonder", "discard_leader": "discard"}.get(action[0], action[0])
    if kind != "wonder":
        return kind
    *_, joins, option = action
    kind = "wonder_second" if option == 1 else kind
    return bga_games.JOIN_KINDS[kind] if joins else kind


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
