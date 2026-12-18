"""Halikarnassos' discard-pile builds: how many, what colours and cards, and how often a green, by final style."""
import collections

import numpy as np
import facts
import pb
from paths import DATA, read_records

F = facts.Facts("halik")
for n in (3, 5, 7):
    S = read_records(DATA / f"d-{n}.pkl.gz")  # raw: pb.load drops exactly the builds counted here
    dealt = pb.age_cards(S)
    styles = dict(zip(map(id, S), pb.assign_styles(S)))
    colours = collections.Counter()
    names = collections.Counter()
    options = []
    builds = 0
    greens = collections.Counter()
    by_style = collections.Counter()
    for s in S:
        for d in s["decisions"]:
            # A discard-pile build is a build that is not a regular pick from the hand.
            if pb.regular(d, dealt) or d["kind"] != "build":
                continue
            builds += 1
            colours[pb.COLOUR[d["card"]]] += 1
            names[pb.NAME[d["card"]]] += 1
            options.append(len(d["builds"]))
            style = styles[id(s)]
            by_style[style] += 1
            greens[style] += pb.COLOUR[d["card"]] == "green"
    F.add("builds", builds, n)
    F.add("options_median", np.median(options), n)
    F.add("colours", {c: v / builds for c, v in colours.items()}, n)
    F.add("top_cards", [a for a, _ in names.most_common(8)], n)
    F.add("cards", {a: v / builds for a, v in names.items()}, n)
    for x in pb.STYLE_NAMES:
        F.add(f"{x}.green", greens[x] / by_style[x] if by_style[x] else None, n)
    print(f"{n}p: {builds} discard-pile builds, options median {np.median(options):.0f}; colours "
          + ", ".join(f"{c} {v / builds:.0%}" for c, v in colours.most_common()))
    print("   top cards: " + ", ".join(f"{a} {v / builds:.0%}" for a, v in names.most_common(8)))
    print("   green share by final style: "
          + ", ".join(f"{x} {greens[x] / by_style[x]:.0%} (n={by_style[x]})" for x in pb.STYLE_NAMES if by_style[x]))
F.save()
