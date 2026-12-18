"""Coins left at the end by finishing rank, and how each neighbouring board changes your result
(your rel and points, your military points, its shields, and the board's own rel)."""
from collections import defaultdict

import numpy as np

import facts
import pb

F = facts.Facts("endcoins")
COIN_BUCKETS = ("0–2", "3–5", "6–8", "9–11", "12+")

for n in (3, 5, 7):
    S = pb.load(n)
    T = pb.tables(S)
    by_rank = defaultdict(list)
    for s in S:
        by_rank[min(s["rank"], 4)].append(s["final"]["coins"])
    for r, v in by_rank.items():
        F.add(f"rank{r}", np.mean(v), n)
    print(f"== {n}p coins at the end by rank: " + ", ".join(f"{r}{'+' if r == 4 else ''}: {np.mean(v):.1f}" for r, v in sorted(by_rank.items())))
    buckets = defaultdict(list)
    for s in S:
        c = s["final"]["coins"]
        buckets["0–2" if c <= 2 else "3–5" if c <= 5 else "6–8" if c <= 8 else "9–11" if c <= 11 else "12+"].append(s)
    for i, k in enumerate(COIN_BUCKETS):
        F.add(f"left{i}.share", len(buckets[k]) / len(S), n)
        F.add(f"left{i}.wins", pb.wins(buckets[k]), n)
        F.add(f"left{i}.points", pb.pts(buckets[k]), n)
    print("  rel by coins left: " + "; ".join(f"{k} {len(v) / len(S):.0%} rel {pb.rel(v):.2f} {pb.pts(v):.1f}" for k, v in buckets.items()))
    nb = defaultdict(list)
    military = defaultdict(list)
    shields = defaultdict(list)
    own = defaultdict(list)
    for s in S:
        own[pb.board(s)].append(s)
        for x in pb.neighbours(T[s["deal"]], s):
            nb[pb.board(x)].append(s)
            military[pb.board(x)].append(s["points"]["military"])
            shields[pb.board(x)].append(x["final"]["shields"])
    for b in pb.BOARDS:
        F.add(f"next_to.{b}.wins", pb.wins(nb[b]), n)
        F.add(f"next_to.{b}.points", pb.pts(nb[b]), n)
        F.add(f"next_to.{b}.military", np.mean(military[b]), n)
        F.add(f"next_to.{b}.shields", np.mean(shields[b]), n)
        F.add(f"own.{b}.wins", pb.wins(own[b]), n)
        F.add(f"own.{b}.points", pb.pts(own[b]), n)
    print("  my rel by a neighbour's board: " + "; ".join(f"{b} {pb.rel(v):.2f} {pb.pts(v):.1f}" for b, v in sorted(nb.items(), key=lambda kv: pb.rel(kv[1]))))
    print("  by a neighbour's board, my military points and its shields: "
          + "; ".join(f"{b} {np.mean(military[b]):+.1f} / {np.mean(shields[b]):.1f}" for b in pb.BOARDS))
    print("  each board's own rel, pts: " + "; ".join(f"{b} {pb.rel(own[b]):.2f} {pb.pts(own[b]):.1f}" for b in pb.BOARDS))
F.save()
