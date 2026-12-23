"""Does each kind of mistake cost real points? Seat-level regression of real
points relative to the table on the seat's regret per group (relative to the
table), bootstrapped by game. usage: cd python && uv run python -m py7wonders_ml.real_regret_transfer SEARCH.json MOVES.json"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import py7wonders

from py7wonders_ml.val_rating import stream_decisions

cards, _ = py7wonders.catalog()
colour = {c[0]: c[3] for c in cards}
search = list(stream_decisions(Path(sys.argv[1])))
moves = {(d["game"], d["seat"], d["turn"]): d for d in stream_decisions(Path(sys.argv[2]))}
rng = np.random.default_rng(0)

def advice_index(rank, points, top):
    score = rank + 1e-4 * points
    diff = score - score[top]
    mean, sd = diff.mean(1), diff.std(1, ddof=1)
    z = np.where(sd > 0, mean / np.maximum(sd / np.sqrt(diff.shape[1]), 1e-12), np.where(mean > 0, np.inf, 0))
    best = int(np.argmax(np.where(np.arange(len(mean)) == top, -np.inf, z)))
    return best if z[best] > 1 else top

def kind(m):
    return colour[m["card"]] if m["kind"] == "build" else m["kind"]

GROUPS = ["brown instead", "advised green", "advised wonder", "advised grey", "red instead", "other"]
def group(h, a):
    if kind(h) == "brown": return "brown instead"
    if kind(a) == "green": return "advised green"
    if kind(a) == "wonder": return "advised wonder"
    if kind(a) == "grey": return "advised grey"
    if kind(h) == "red": return "red instead"
    return "other"

seat = defaultdict(lambda: np.zeros(len(GROUPS)))
final = {}
for d in search:
    m = moves[(d["game"], d["seat"], d["turn"])]
    rank, points = np.array(d["rank"]), np.array(d["points"])
    half = rank.shape[1] // 2
    adv = advice_index(rank[:, :half], points[:, :half], d["top"])
    key = (d["game"], d["seat"])
    final[key] = d["final_rel"]
    _ = seat[key]
    if adv in d["played_set"]:
        continue
    regret = points[adv, half:].mean() - points[d["human"], half:].mean()
    seat[key][GROUPS.index(group(m["moves"][d["human"]], m["moves"][adv]))] += regret

games = defaultdict(list)
for key in seat:
    games[key[0]].append(key)
X, y, g = [], [], []
for game, keys in games.items():
    mean = np.mean([seat[k] for k in keys], 0)
    for k in keys:
        X.append(seat[k] - mean); y.append(final[k]); g.append(game)
X, y, g = np.array(X), np.array(y), np.array(g)

def fit(idx):
    coef, *_ = np.linalg.lstsq(X[idx], y[idx] - y[idx].mean(), rcond=None)
    return coef
coef = fit(np.arange(len(y)))
ids = np.unique(g); where = {i: np.nonzero(g == i)[0] for i in ids}
boots = np.array([fit(np.concatenate([where[i] for i in rng.choice(ids, len(ids))])) for _ in range(1000)])
lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
print(f"seats {len(y)}; real points per search point of regret, by group (expect -1 if fully real):")
for i, name in enumerate(GROUPS):
    print(f"  {name:16s} {coef[i]:+.2f} [{lo[i]:+.2f}, {hi[i]:+.2f}]   mean regret per seat {X[:, i].std():.1f} sd")
