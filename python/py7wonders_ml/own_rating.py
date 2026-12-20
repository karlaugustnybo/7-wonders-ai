"""The app's real BGA performance rating at the user's own base-game tables.

BGA rates a multiplayer game as one two-player Elo game per pair of seats,
so the performance rating at a player count is the rating R at which the
expected pairwise score against the opponents met equals the score made.
It checks the arena's expected rating (``search_arena --field-rating``)
against real play; EXPERIMENTS.md, "Expected BGA rating", has the
prediction it is checked against.

Read a copy of the watcher's tables, never the live directory, and print
aggregates only: the tables hold player ids and names.

    cp -R ../data/bga-live/tables /tmp/own-tables   # or only the own ones
    cd python && uv run python -m py7wonders_ml.own_rating /tmp/own-tables --since 2026-12-21
"""

from __future__ import annotations

import argparse
import collections
import datetime
from pathlib import Path

import numpy as np

from . import bga_games, bga_own, bga_watch

RATING_SCALE = 400.0  # BGA's Elo: a 400-point gap is 10:1 odds
BISECTION_STEPS = 60
# The claim is checked at three pre-registered sizes (EXPERIMENTS.md,
# "Prediction for the app's next real games"), so its interval splits the
# 5% over three looks; checking after every game would need a wider one.
LOOKS = 3
BOOTSTRAP_DRAWS = 2000


def main() -> None:
    ap = argparse.ArgumentParser(prog="py7wonders_ml.own_rating")
    ap.add_argument("tables", type=Path, help="a copy of bga_watch's tables directory")
    ap.add_argument("--since", type=datetime.date.fromisoformat, help="only tables first seen on or after this date (local time)")
    args = ap.parse_args()
    since = None if args.since is None else datetime.datetime.combine(args.since, datetime.time()).timestamp()
    games, status = own_games(args.tables, bga_own.load(), since)
    print(dict(status))
    every_row = []
    for players in sorted(games):
        rows = games[players]
        every_row += rows
        print(summary(players, rows))
    if every_row:
        print(f"all  games {len(every_row)}  performance {intervals(every_row)}")


def own_games(directory: Path, own: bga_own.Own, since: float | None):
    """Per player count, each own finished base game as (pairs, own rating
    before it): a pair is (score against one opponent, their rating)."""
    games: dict[int, list] = collections.defaultdict(list)
    status: collections.Counter = collections.Counter()
    for path in bga_watch.record_paths(directory):
        record = bga_watch.read_record(path)
        if not own.holds(record):
            continue
        if since is not None and record.get("first_seen", 0.0) < since:
            status["before --since"] += 1
            continue
        if not record.get("complete"):
            status["unfinished"] += 1
            continue
        if (record.get("labels") or {}).get("expansions"):
            status["expansions"] += 1
            continue
        try:
            game = bga_games.convert(record)
        except (bga_games.Skip, ValueError, KeyError, AssertionError) as error:
            status[f"convert failed ({type(error).__name__})"] += 1
            continue
        notes = [note for packet in record["packets"] for note in packet["data"]]
        ring = [str(player) for player in bga_games.seat_ring(record, notes)]
        seat = next((k for k, player in enumerate(ring) if player in own.players), None)
        if game["scores"] is None or seat is None:
            status["no scores or seat"] += 1
            continue
        games[len(game["scores"])].append((pairs_of(game["scores"], game["elo"], seat), float(game["elo"][seat])))
        status["used"] += 1
    return games, status


def pairs_of(scores, ratings, seat: int) -> list[tuple[float, float]]:
    """The seat's pairwise results: 1 for beating an opponent on points, 0.5
    for a tie (BGA breaks those on coins, which the log does not keep), 0 for
    losing; opponents without a rating are left out."""
    return [
        (1.0 if scores[seat] > score else 0.5 if scores[seat] == score else 0.0, float(ratings[k]))
        for k, score in enumerate(scores)
        if k != seat and ratings[k] > 0
    ]


def performance(pairs: list[tuple[float, float]]) -> float:
    """The rating at which the expected pairwise score equals the scored one."""
    assert pairs, "a performance rating needs a pair"
    scores, ratings = np.array(pairs, float).T
    return performance_weighted(scores, ratings, np.ones(len(pairs)))


def performance_weighted(scores: np.ndarray, ratings: np.ndarray, weights: np.ndarray) -> float:
    """``performance`` over arrays of pairs, each counted ``weights`` times (a bootstrap's draw counts)."""
    assert scores.shape == ratings.shape == weights.shape, "one score, rating and weight per pair"
    assert weights.sum() > 0, "a performance rating needs a pair"
    scored = (weights * scores).sum()
    low, high = 0.0, 4000.0
    for _ in range(BISECTION_STEPS):
        middle = (low + high) / 2
        if (weights / (1 + 10 ** ((ratings - middle) / RATING_SCALE))).sum() < scored:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def intervals(rows: list) -> str:
    """The performance rating with bootstrap-by-game intervals: 95% for one
    look, and 95% shared over the ``LOOKS`` pre-registered ones."""
    point = performance([pair for game, _ in rows for pair in game])
    if len(rows) < 2:
        return f"{point:.0f}"
    rng = np.random.default_rng(0)
    draws = [performance([pair for k in rng.choice(len(rows), len(rows)) for pair in rows[k][0]]) for _ in range(BOOTSTRAP_DRAWS)]
    tail = 2.5 / LOOKS
    lo, hi, lo_looks, hi_looks = np.percentile(draws, [2.5, 97.5, tail, 100 - tail])
    return f"{point:.0f} [95%: {lo:.0f}, {hi:.0f}] [over {LOOKS} looks: {lo_looks:.0f}, {hi_looks:.0f}]"


def summary(players: int, rows: list) -> str:
    pairs = [pair for game, _ in rows for pair in game]
    per_game = np.array([np.mean([score for score, _ in game]) for game, _ in rows])
    half = 1.96 * per_game.std(ddof=1) / np.sqrt(len(per_game)) if len(per_game) > 1 else float("nan")
    wins = np.mean([all(score == 1.0 for score, _ in game) for game, _ in rows])
    return (
        f"{players}p games {len(rows):3d}  pairwise score {per_game.mean():.3f} ± {half:.3f}  win {wins:.0%}"
        f"  opponents' rating {np.mean([rating for _, rating in pairs]):.0f}  performance {intervals(rows)}"
    )


if __name__ == "__main__":
    main()
