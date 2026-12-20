"""Real strength of BGA's top base-game players: each one's performance
rating (own_rating's pairwise Elo) over their tables in a snapshot, with a
bootstrap-by-table 95% interval. Train and val tables only (the test split
is sealed), never the user's own. Prints aggregates only: no ids or names.

    cd python && uv run python -m py7wonders_ml.top_players ../data/bga-snapshots/2026-12-18

Players are ranked by their median rating over the tables, not their peak:
a peak follows a lucky run, so it overstates the player. The last lines
shrink each performance towards the group's mean by their spread
(DerSimonian-Laird), as most of the spread between top players is noise.
"""

from __future__ import annotations

import collections
import gzip
import json
import sys
from pathlib import Path

import numpy as np

from . import bga_games, bga_own, own_rating, resources, split

GAMES_MIN = 15
TOP = 25
DRAWS = 1000


def main() -> None:
    resources.apply_limits()
    snapshot = Path(sys.argv[1])
    own = bga_own.load()
    rows: dict[str, list] = collections.defaultdict(list)  # player -> [(pairs, own elo, players)]
    counts = collections.Counter()
    for path in sorted((snapshot / "tables").iterdir()):
        record = json.load(gzip.open(path))
        table = record["table"]
        if not record.get("complete"):
            counts["incomplete"] += 1
            continue
        if split.split_of(table["id"]) == "test":
            counts["test (sealed)"] += 1
            continue
        if own.holds(record):
            counts["own"] += 1
            continue
        if split.variant(record) != "base":
            counts["not base"] += 1
            continue
        if table.get("unranked") is not False:
            counts["unranked"] += 1
            continue
        players = table["players"]
        ids = [str(p["id"]) for p in players]
        notes = [note for packet in record["packets"] for note in packet["data"]]
        scores = bga_games.final_scores(notes, ids)
        if scores is None:
            counts["no final score"] += 1
            continue
        ratings = [int(p.get("elo") or -1) for p in players]
        counts["used"] += 1
        for seat, player in enumerate(ids):
            if players[seat].get("ai") or ratings[seat] <= 0:
                continue
            pairs = own_rating.pairs_of(scores, ratings, seat)
            if pairs:
                rows[player].append((pairs, ratings[seat], len(ids)))
    print("tables:", dict(counts))
    report(rows)


def report(rows: dict[str, list]) -> None:
    eligible = {player: games for player, games in rows.items() if len(games) >= GAMES_MIN}
    print(f"players with >= {GAMES_MIN} rated tables: {len(eligible)}")
    ranked = sorted(eligible.values(), key=lambda games: -np.median([elo for _, elo, _ in games]))[:TOP]
    rng = np.random.default_rng(0)
    points, errors = [], []
    print(f"{'#':>3} {'tables':>6} {'elo med':>7} {'elo max':>7} {'perf':>5} {'95%':>12}  {'perf-med':>8}")
    gaps = []
    for index, games in enumerate(ranked, 1):
        elos = np.array([elo for _, elo, _ in games])
        point = performance(games, np.ones(len(games)))
        draws = [performance(games, np.bincount(rng.integers(len(games), size=len(games)), minlength=len(games))) for _ in range(DRAWS)]
        low, high = np.percentile(draws, [2.5, 97.5])
        gaps.append(point - np.median(elos))
        points.append(point)
        errors.append((high - low) / 3.92)
        print(f"{index:>3} {len(games):>6} {np.median(elos):>7.0f} {elos.max():>7.0f} {point:>5.0f} [{low:4.0f}, {high:4.0f}]  {point - np.median(elos):>+8.0f}")
    print(f"mean perf - median elo over the top {len(ranked)}: {np.mean(gaps):+.0f}")
    shrink(np.array(points), np.array(errors))


def shrink(points: np.ndarray, errors: np.ndarray) -> None:
    """The group's pooled performance, the spread of true strength in it,
    and the strongest players' performances shrunk towards the pool."""
    weights = 1 / errors**2
    mean = (weights * points).sum() / weights.sum()
    q = (weights * (points - mean) ** 2).sum()
    spread = max(0.0, (q - (len(points) - 1)) / (weights.sum() - (weights**2).sum() / weights.sum()))
    print(f"pooled {mean:.0f}, true spread sd {np.sqrt(spread):.0f} (Q {q:.1f} on {len(points) - 1} df)")
    share = spread / (spread + errors**2)
    shrunk = mean + share * (points - mean)
    for index in np.argsort(-shrunk)[:5]:
        print(f"  #{index + 1}: shrunk {shrunk[index]:.0f} ± {1.96 * np.sqrt(share[index]) * errors[index]:.0f}")


def performance(games: list, weights: np.ndarray) -> float:
    scores, ratings, counts = [], [], []
    for (pairs, _, _), weight in zip(games, weights):
        for score, rating in pairs:
            scores.append(score)
            ratings.append(rating)
            counts.append(weight)
    return own_rating.performance_weighted(np.array(scores), np.array(ratings), np.array(counts, float))


if __name__ == "__main__":
    main()
