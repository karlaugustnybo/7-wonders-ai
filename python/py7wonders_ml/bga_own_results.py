"""The user's real results at their own BGA tables (advised by the app):
per player count, win share, mean rank score, own points vs the table, and
opponents' ratings: the roadmap's measure of the arena gap. Prints no
ids or names. usage: cd python && uv run python -m py7wonders_ml.bga_own_results TABLES"""
import collections
import sys
from pathlib import Path

import numpy as np

from py7wonders_ml import bga_games, bga_own, bga_watch

own = bga_own.load()
rows = collections.defaultdict(list)
status = collections.Counter()
for path in bga_watch.record_paths(Path(sys.argv[1])):
    record = bga_watch.read_record(path)
    if not own.holds(record):
        continue
    status["own"] += 1
    if not record.get("complete"):
        status["unfinished"] += 1; continue
    exp = "+".join((record.get("labels") or {}).get("expansions", [])) or "base"
    try:
        game = bga_games.convert(record)
    except (bga_games.Skip, ValueError, KeyError, AssertionError) as error:  # expansion tables break the base converter in several ways
        status[f"convert failed ({type(error).__name__})"] += 1; continue
    scores = game["scores"]
    if scores is None:
        status["no scores"] += 1; continue
    ids = [str(p["id"]) for p in record["table"]["players"]]
    me_ids = [i for i in ids if i in own.players]
    cycle_elo = game["elo"]
    # convert returns seats in cycle order; find the user's seat by elo-independent id order
    notes = [note for packet in record["packets"] for note in packet["data"]]
    cycle = [str(pid) for pid in bga_games.seat_ring(record, notes)]
    seat = next((k for k, pid in enumerate(cycle) if pid in own.players), None)
    if seat is None:
        status["seat unknown"] += 1; continue
    n = len(scores); mine = scores[seat]
    others = [s for k, s in enumerate(scores) if k != seat]
    rank = (sum(mine > s for s in others) + 0.5 * sum(mine == s for s in others)) / (n - 1)
    opp_elo = [e for k, e in enumerate(cycle_elo) if k != seat and e > 0]
    rows[(exp, n)].append((mine > max(others), rank, mine, mine - np.mean(others), np.mean(opp_elo) if opp_elo else np.nan, cycle_elo[seat]))
print(dict(status))
for key in sorted(rows):
    a = np.array(rows[key], float)
    print(f"{key[0]:28s} {key[1]}p games {len(a):3d}  win {a[:,0].mean():.0%}  rank score {a[:,1].mean():.2f}  points {a[:,2].mean():.1f}  vs table {a[:,3].mean():+.1f}  opp elo {np.nanmean(a[:,4]):.0f}  own elo {np.nanmean(a[:,5]):.0f}")
