"""What real BGA games look like: the fidelity targets for people models.

    cd python && uv run python -m py7wonders_ml.bga_eda \\
        --snapshot ../data/bga-snapshots/2026-12-18 --dataset base-v2 \\
        --out ../bench/fidelity-base-v2.json

Replays every train table of a dataset version (never test; validation
only on request) and measures each seat: final points by category, cards
built by colour and age, discards and wonder stages per age, the board's
side, and the score relative to the table. The output holds aggregates
only (mean, sd and 21 quantiles per measure, per player count and rating
band), so it can be committed. Simulated games are judged against it by
W1/sd per measure (docs/roadmap.md, Phase 1a "Fidelity").
"""

from __future__ import annotations

from .resources import apply_limits

apply_limits()

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import py7wonders

from . import bga_games, bga_watch, people_label, split

CATEGORIES = ("civilian", "military", "treasury", "science", "commercial", "guild", "wonder")
COLOURS = ("brown", "grey", "blue", "yellow", "red", "green", "purple")
AGES = (1, 2, 3)
QUANTILES = np.linspace(0.0, 1.0, 21)
RATING_BANDS = ((0, 1400), (1400, 1500), (1500, 1600), (1600, 1700), (1700, 10_000))
CARD_COLOUR = {index: colour for index, _name, _age, colour, _effects in py7wonders.catalog()[0]}
CARD_AGE = {index: age for index, _name, age, _colour, _effects in py7wonders.catalog()[0]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="train", choices=("train", "val"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    snapshot = Path(args.snapshot)
    dataset = split.load(snapshot / f"{args.dataset}.json")
    split.assert_converter_matches(dataset)
    seats = []
    for table in split.tables(dataset, args.split):
        record = bga_watch.read_record(snapshot / "tables" / f"{table}{bga_watch.RECORD_SUFFIX}")
        seats.extend(game_seats(bga_games.convert(record)))
    summary = {"dataset": args.dataset, "split": args.split, "seats": len(seats), "groups": summarise(seats)}
    Path(args.out).write_text(json.dumps(summary, indent=1) + "\n")
    print(f"bga_eda: {len(seats)} seats from {len(dataset['splits'][args.split])} games; wrote {args.out}", flush=True)


def game_seats(game: dict) -> list[dict]:
    """One flat dict of measures per seat of a converted game."""
    count = len(game["wonders"])
    env = py7wonders.SevenWondersEnv(players=count, seed=0)
    env.restore(bga_games.replay(game))
    breakdowns = env.result()["breakdowns"]
    mean = sum(game["scores"]) / count
    ranks = people_label.seat_ranks(game["scores"])
    out = []
    for seat in range(count):
        measures = {f"points_{c}": breakdowns[seat][c] for c in CATEGORIES}
        measures.update(points_total=game["scores"][seat], points_relative=game["scores"][seat] - mean, won=float(ranks[seat] == 1))
        measures.update({f"cards_{colour}_age{age}": 0 for colour in COLOURS for age in AGES})
        measures.update({f"{kind}_age{age}": 0 for kind in ("discard", "wonder") for age in AGES})
        measures["night"] = float(game["wonders"][seat] in people_label.NIGHT_WONDERS)
        out.append({"players": count, "elo": game["elo"][seat], "measures": measures})
    count_moves(game, out)
    return out


def count_moves(game: dict, seats: list[dict]) -> None:
    """Add each seat's builds by colour and age, and its discards and wonder
    stages by age, to ``seats``."""
    turn = -1
    for step in game["steps"]:
        if step["type"] == "discard_build":
            card = step["card"]
            seats[step["seat"]]["measures"][f"cards_{CARD_COLOUR[card]}_age{CARD_AGE[card]}"] += 1
            continue
        if not people_label.babylon_extra(step, game["wonders"]):
            turn += 1
        age = turn // 6 + 1
        for play in step["plays"]:
            measures = seats[play["seat"]]["measures"]
            if play["kind"] == "build":
                measures[f"cards_{CARD_COLOUR[play['card']]}_age{CARD_AGE[play['card']]}"] += 1
            else:
                measures[f"{play['kind']}_age{age}"] += 1


def summarise(seats: list[dict]) -> dict:
    """Mean, sd and quantiles per measure for each player count, and for
    each rating band within it."""
    groups: dict[str, list[dict]] = collections.defaultdict(list)
    for seat in seats:
        groups[f"{seat['players']}p"].append(seat["measures"])
        groups["all"].append(seat["measures"])
        for low, high in RATING_BANDS:
            if low <= seat["elo"] < high:
                groups[f"{seat['players']}p/elo{low}-{high}"].append(seat["measures"])
    out = {}
    for name, rows in sorted(groups.items()):
        values = {key: np.array([row[key] for row in rows], dtype=float) for key in rows[0]}
        out[name] = {"seats": len(rows), **{key: describe(v) for key, v in values.items()}}
    return out


def describe(values: np.ndarray) -> dict:
    return {"mean": round(float(values.mean()), 3), "sd": round(float(values.std()), 3), "quantiles": [round(float(q), 2) for q in np.quantile(values, QUANTILES)]}


if __name__ == "__main__":
    main()
