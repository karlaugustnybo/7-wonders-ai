"""End-of-game points of each guild and Age III yellow when y5 built it (computed from final tableaux).
usage: rep_value.py N [N...]

Saves per count: {card}.mean / median / p10 / p90 / n, and for the guilds rep_guilds can value at the
moment of building, growth.{guild} (final value minus value when built) and growth.all (every such guild).
decorators.complete is the share of Decorators builders that finish their wonder (7 points, else 0).
"""
import sys
from collections import defaultdict
from itertools import product

import numpy as np
import pb
import rep_guilds
from facts import Facts

NEIGHBOUR = {"Workers Guild": (("brown", 1),), "Craftsmens Guild": (("grey", 2),), "Traders Guild": (("yellow", 1),),
             "Philosophers Guild": (("green", 1),), "Spies Guild": (("red", 1),), "Magistrates Guild": (("blue", 1),)}
OWN = {"Shipowners Guild": (("brown", 1), ("grey", 1), ("purple", 1)), "Haven": (("brown", 1),),
       "Lighthouse": (("yellow", 1),), "Chamber of Commerce": (("grey", 2),), "Ludus": (("red", 1),)}
DAY_STAGES = 3  # every Day side has three stages; the d-N data is Day sides only
SEEN_MIN = 30


def main():
    facts = Facts("value")
    for n in [int(a) for a in sys.argv[1:]]:
        report(pb.load(n), n, facts)
    facts.save()


def report(S, n, facts):
    T = pb.tables(S)
    vals = defaultdict(list)
    growth = defaultdict(list)
    for s in S:
        left, right = pb.neighbours(T[s["deal"]], s)
        for c in s["final"]["built"]:
            name = pb.NAME[c]
            v = value(name, s, left, right)
            if v is None:
                continue
            vals[name].append(v)
            then = value_when_built(s, c, name)
            if then is not None:
                growth[name].append(v - then)
    print(f"== {n}p")
    for name, v in sorted(vals.items(), key=lambda kv: -np.mean(kv[1])):
        v = np.array(v)
        enough = len(v) >= SEEN_MIN
        for key, x in (("mean", v.mean()), ("median", np.median(v)), ("p10", np.percentile(v, 10)), ("p90", np.percentile(v, 90))):
            facts.add(f"{name}.{key}", float(x) if enough else None, n)
        facts.add(f"{name}.n", len(v), n)
        print(f"  {name:20s} {v.mean():5.1f}  median {np.median(v):4.0f}  p10–p90 {np.percentile(v, 10):.0f}–{np.percentile(v, 90):.0f}  n={len(v)}")
    print("  gain after building (final value − value when built):")
    for name, g in sorted(growth.items()):
        facts.add(f"growth.{name}", float(np.mean(g)) if len(g) >= SEEN_MIN else None, n)
        print(f"    {name:20s} {np.mean(g):+.2f}  n={len(g)}")
    pooled = [x for g in growth.values() for x in g]
    facts.add("growth.all", float(np.mean(pooled)), n)
    print(f"    all                  {np.mean(pooled):+.2f}  n={len(pooled)}")
    decorators = [s["final"]["stages"] == DAY_STAGES for s in S if any(pb.NAME[c] == "Decorators Guild" for c in s["final"]["built"])]
    facts.add("decorators.complete", float(np.mean(decorators)), n)
    print(f"  Decorators builders that finish the wonder: {np.mean(decorators):.0%} (n={len(decorators)})")


def value_when_built(s, card, name):
    """The guild's value from the snapshots at the decision that built it (None when rep_guilds can't value it)."""
    for d in s["decisions"]:
        if d["kind"] == "build" and d["card"] == card:
            return rep_guilds.value(name, d)
    return None


def science(counts, wild):
    best = 0
    for add in product(range(wild + 1), repeat=3):
        if sum(add) != wild:
            continue
        c = [x + a for x, a in zip(counts, add)]
        best = max(best, sum(x * x for x in c) + 7 * min(c))
    return best


def wildcards(s):
    target = s["points"]["science"]
    for w in range(4):
        if science(s["final"]["science"], w) == target:
            return w
    return None


def value(name, s, left, right):
    f = s["final"]
    if name in NEIGHBOUR:
        return sum(k * (pb.colour_count(left["final"], c) + pb.colour_count(right["final"], c)) for c, k in NEIGHBOUR[name])
    if name in OWN:
        return sum(k * pb.colour_count(f, c) for c, k in OWN[name])
    if name == "Builders Guild":
        return f["stages"] + left["final"]["stages"] + right["final"]["stages"]
    if name == "Arena":
        return f["stages"]
    if name == "Decorators Guild":
        return 7 if f["stages"] == DAY_STAGES else 0
    if name == "Scientists Guild":
        w = wildcards(s)
        return None if not w else science(f["science"], w) - science(f["science"], w - 1)
    return None


if __name__ == "__main__":
    main()
