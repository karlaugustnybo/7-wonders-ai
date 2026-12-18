"""The first pick of the game: what y5 takes, how those games end, and green-vs-double when both are on offer."""
from collections import Counter, defaultdict

import facts
import pb

F = facts.Facts("opening")


def kind(d):
    if d["kind"] != "build":
        return d["kind"]
    c = d["card"]
    if c in pb.DOUBLE_IDS:
        return "double"
    return pb.COLOUR[c]


for n in (3, 4, 5, 6, 7):
    S = pb.load(n)
    styles = dict(zip(map(id, S), pb.assign_styles(S)))
    groups = defaultdict(list)
    both = defaultdict(list)
    for s in S:
        d = next(d for d in s["decisions"] if d["age"] == "I" and d["turn"] == 1)
        k = kind(d)
        groups[k].append(s)
        has_green = any(pb.COLOUR[c] == "green" for c in d["builds"])
        has_double = any(c in pb.DOUBLE_IDS for c in d["builds"])
        if has_green and has_double:
            both[k if k in ("green", "double") else "other"].append(s)
    print(f"== {n}p first pick")
    for k, seats in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        st = Counter(styles[id(s)] for s in seats)
        top = ", ".join(f"{name} {st[name] / len(seats):.0%}" for name in pb.STYLE_NAMES)
        F.add(f"{k}.share", len(seats) / len(S), n)
        F.add(f"{k}.wins", pb.wins(seats), n)
        F.add(f"{k}.points", pb.pts(seats), n)
        F.add(f"{k}.scientist", st["Scientist"] / len(seats), n)
        print(f"  {k:8s} {len(seats) / len(S):4.0%}  rel {pb.rel(seats):.2f}  {pb.pts(seats):.1f} pts | {top}")
    tot = sum(len(v) for v in both.values())
    F.add("both.share", tot / len(S), n)
    for k, v in both.items():
        F.add(f"both.{k}.share", len(v) / tot, n)
        F.add(f"both.{k}.wins", pb.wins(v), n)
        F.add(f"both.{k}.points", pb.pts(v), n)
    print("  green and double both buildable (" + f"{tot / len(S):.0%} of seats): " + "; ".join(
        f"took {k} {len(v) / tot:.0%}, rel {pb.rel(v):.2f}, {pb.pts(v):.1f} pts" for k, v in both.items()))
F.save()
