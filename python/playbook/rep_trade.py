"""Trade balance: coins paid to and received from neighbours per game, by style, and its link to winning."""
from collections import defaultdict

import numpy as np

import facts
import pb

BUCKETS = ((-99, -6, "≤ −6"), (-5, -1, "−5…−1"), (0, 0, "0"), (1, 5, "+1…+5"), (6, 99, "≥ +6"))
F = facts.Facts("trade")
RESOURCE_BUCKETS = ("0-1", "2-3", "4-5", "6+")

for n in (3, 4, 5, 6, 7):
    S = pb.load(n)
    T = pb.tables(S)
    styles = dict(zip(map(id, S), pb.assign_styles(S)))
    paid = {}
    for s in S:
        paid[id(s)] = (sum(d["paid_left"] for d in s["decisions"]), sum(d["paid_right"] for d in s["decisions"]))
    rows = defaultdict(list)
    bucket = defaultdict(list)
    for s in S:
        left, right = pb.neighbours(T[s["deal"]], s)
        received = paid[id(left)][1] + paid[id(right)][0]
        out = sum(paid[id(s)])
        net = received - out
        rows[styles[id(s)]].append((out, received, net, s))
        for lo, hi, name in BUCKETS:
            if lo <= net <= hi:
                bucket[name].append(s)
    print(f"== {n}p")
    for st in pb.STYLE_NAMES:
        r = rows[st]
        if not r:
            continue
        o, rc, nt = (np.mean([x[i] for x in r]) for i in range(3))
        F.add(f"{st}.paid", o, n)
        F.add(f"{st}.received", rc, n)
        F.add(f"{st}.net", nt, n)
        print(f"  {st:16s} paid {o:4.1f}  received {rc:4.1f}  net {nt:+5.1f}")
    for i, (_, _, name) in enumerate(BUCKETS):
        F.add(f"net{i}.share", len(bucket[name]) / len(S), n)
        F.add(f"net{i}.wins", pb.wins(bucket[name]), n)
        F.add(f"net{i}.points", pb.pts(bucket[name]), n)
    print("  by net:", "; ".join(f"{name}: {len(bucket[name]) / len(S):.0%}, rel {pb.rel(bucket[name]):.2f}, {pb.pts(bucket[name]):.1f} pts" for _, _, name in BUCKETS if bucket[name]))
    nets = np.array([x[2] for st in rows for x in rows[st]]); tots = np.array([x[3]["total"] for st in rows for x in rows[st]])
    F.add("corr", np.corrcoef(nets, tots)[0, 1], n)
    # Resource cards at the end of the game: does owning more of them (and selling them) win?
    resources = defaultdict(list)
    for s in S:
        k = pb.colour_count(s["final"], "brown") + pb.colour_count(s["final"], "grey")
        resources[RESOURCE_BUCKETS[min(k, 6) // 2]].append(s)
    for name in RESOURCE_BUCKETS:
        F.add(f"resources{name}.share", len(resources[name]) / len(S), n)
        F.add(f"resources{name}.wins", pb.wins(resources[name]) if len(resources[name]) >= 50 else None, n)
    print("  by browns+greys at the end:", "; ".join(f"{k}: {len(v) / len(S):.0%}, wins {pb.wins(v):.0%}" for k, v in resources.items() if v))
    print(f"  corr(net, points) {np.corrcoef(nets, tots)[0, 1]:+.2f}")
F.save()
