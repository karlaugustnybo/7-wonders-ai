"""Where do people lose the most points against the app's advice?

usage: cd python && uv run python -m py7wonders_ml.real_regret_mistakes SEARCH.json MOVES.json [--elo-min 0] [--z 1]

SEARCH.json is a real_regret run; MOVES.json the same decisions recorded
with --worlds 0 (each searched move's kind and card). The advice is picked
on half the worlds and its regret measured on the other half, as in
real_regret_analysis. Mistakes are grouped by (what the person did -> what the
search advised), a move's type being its kind and, for builds, the card's
colour; then by card.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import py7wonders

from py7wonders_ml.val_rating import stream_decisions

ap = argparse.ArgumentParser()
ap.add_argument("search")
ap.add_argument("moves")
ap.add_argument("--elo-min", type=int, default=0)
ap.add_argument("--elo-max", type=int, default=99999)
ap.add_argument("--z", type=float, default=1.0)
ap.add_argument("--top", type=int, default=15)
args = ap.parse_args()

cards, _ = py7wonders.catalog()
name = {c[0]: c[1] for c in cards}
age = {c[0]: c[2] for c in cards}
colour = {c[0]: c[3] for c in cards}

search = list(stream_decisions(Path(args.search)))
moves = {(d["game"], d["seat"], d["turn"]): d for d in stream_decisions(Path(args.moves))}


def advice_index(rank, points, top, z_min):
    score = rank + 1e-4 * points
    diff = score - score[top]
    mean, sd = diff.mean(1), diff.std(1, ddof=1)
    z = np.where(sd > 0, mean / np.maximum(sd / np.sqrt(diff.shape[1]), 1e-12), np.where(mean > 0, np.inf, 0))
    best = int(np.argmax(np.where(np.arange(len(mean)) == top, -np.inf, z)))
    return best if z[best] > z_min else top


def move_type(m):
    if m["kind"] == "build":
        return f"build {colour[m['card']]}" + (" (chain)" if m.get("free") == "chain" else "")
    if m["kind"] == "wonder":
        return "wonder stage"
    return m["kind"]


def card_move(m):
    return f"{m['kind']} {name[m['card']]}"


pairs = defaultdict(lambda: [0.0, 0])  # (human type, advice type) -> [regret sum, count]
by_age = defaultdict(lambda: [0.0, 0])
skipped_cards = defaultdict(lambda: [0.0, 0])  # advised card+kind the person did not play
played_cards = defaultdict(lambda: [0.0, 0])  # card+kind the person played instead of the advice
total, decisions, matched = 0.0, 0, 0
for d in search:
    if not args.elo_min <= d["elo"] < args.elo_max:
        continue
    m = moves.get((d["game"], d["seat"], d["turn"]))
    assert m is not None and m["searched"] == d["searched"], "the two runs list different decisions"
    matched += 1
    decisions += 1
    rank, points = np.array(d["rank"]), np.array(d["points"])
    half = rank.shape[1] // 2
    adv = advice_index(rank[:, :half], points[:, :half], d["top"], args.z)
    if adv in d["played_set"]:
        continue
    h = d["human"]
    regret = points[adv, half:].mean() - points[h, half:].mean()
    total += regret
    human_move, advice_move = m["moves"][h], m["moves"][adv]
    same = (human_move["kind"], human_move["card"]) == (advice_move["kind"], advice_move["card"])
    key = ("same move, other payment", "") if same else (move_type(human_move), move_type(advice_move))
    for table, k in ((pairs, key), (by_age, age[human_move["card"]]), (skipped_cards, card_move(advice_move)), (played_cards, card_move(human_move))):
        table[k][0] += regret
        table[k][1] += 1

print(f"{decisions} decisions (rating {args.elo_min}-{args.elo_max}), regret {total:.0f} points in all, {total / decisions:.2f} per decision")
print("\nby age: share of all regret")
for a in sorted(by_age):
    s, n = by_age[a]
    print(f"  age {a}: {s / total:5.1%}  mistakes {n}  mean {s / n:.2f}")


def show(title, table):
    print(f"\n{title}")
    for k, (s, n) in sorted(table.items(), key=lambda kv: -kv[1][0])[: args.top]:
        label = k if isinstance(k, str) else (f"{k[0]:24s} -> {k[1]}" if k[1] else k[0])
        print(f"  {s / total:5.1%} of regret  {n:5d} times  {s / n:5.2f} each   {label}")


show("person did -> search advised (by share of all points lost):", pairs)
show("advised moves people skip most costly:", skipped_cards)
show("moves people make instead that cost the most:", played_cards)
