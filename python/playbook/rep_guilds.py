"""Guild choice: take rate of each buildable guild by its value at the moment of choice. usage: rep_guilds.py N [N...]

Saves guilds.{guild}.{bucket} (take rate, None under 40 cases) and guilds.{guild}.mean per count.
"""
import sys
from collections import defaultdict

import numpy as np

import pb
from facts import Facts

BUCKETS = ((0, 2), (3, 4), (5, 6), (7, 8), (9, 99))
CASES_MIN = 40

# Neighbour-colour guilds score 1 per card (Craftsmens 2 per grey) in both neighbours' tableaux.
NEIGHBOUR_COLOUR = {
    "Workers Guild": ("brown", 1), "Craftsmens Guild": ("grey", 2), "Traders Guild": ("yellow", 1),
    "Philosophers Guild": ("green", 1), "Spies Guild": ("red", 1), "Magistrates Guild": ("blue", 1),
}


def value(name, d):
    """Points the guild would be worth now, from the snapshots at the decision (a lower bound)."""
    me, left, right = d["me"], d["left"], d["right"]
    if name in NEIGHBOUR_COLOUR:
        colour, k = NEIGHBOUR_COLOUR[name]
        return k * (left["colours"].get(colour, 0) + right["colours"].get(colour, 0))
    if name == "Builders Guild":
        return me["stages"] + left["stages"] + right["stages"]
    if name == "Shipowners Guild":
        return sum(me["colours"].get(c, 0) for c in ("brown", "grey", "purple"))
    return None


def main():
    facts = Facts("guilds")
    for n in [int(a) for a in sys.argv[1:]]:
        report(pb.load(n), n, facts)
    facts.save()


def report(S, n, facts):
    print(f"######## {n}p guild take rate by current value (when buildable; all seats; Age III)")
    rows = defaultdict(list)
    for s in S:
        for d in s["decisions"]:
            if d["age"] != "III":
                continue
            for c in d["builds"]:
                name = pb.NAME[c]
                if "Guild" not in name:
                    continue
                v = value(name, d)
                if v is None:
                    continue
                rows[name].append((v, d["kind"] == "build" and d["card"] == c, d["turn"]))
    for name, r in sorted(rows.items()):
        a = np.array(r, dtype=float)
        facts.add(f"{name}.mean", a[:, 0].mean(), n)
        cells = []
        for lo, hi in BUCKETS:
            m = (a[:, 0] >= lo) & (a[:, 0] <= hi)
            label = f"{lo}-{hi if hi < 99 else '+'}"
            take = a[m, 1].mean() if m.sum() >= CASES_MIN else None
            facts.add(f"{name}.{label}", take, n)
            if take is not None:
                cells.append(f"{label}: {take:.0%} (n={int(m.sum())})")
        print(f"  {name:19s} mean value {a[:, 0].mean():.1f} | " + ", ".join(cells))


if __name__ == "__main__":
    main()
