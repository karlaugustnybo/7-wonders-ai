"""What the next green is worth (rules arithmetic) and how often y5 takes one at each value."""
from collections import Counter

import facts
import pb

F = facts.Facts("green")

SYMBOL = {"Apothecary": 0, "Dispensary": 0, "Lodge": 0, "Academy": 0, "Workshop": 1, "Laboratory": 1,
          "Observatory": 1, "Study": 1, "Scriptorium": 2, "Library": 2, "School": 2, "University": 2}
BUCKETS = ((1, 2, "1–2"), (3, 4, "3–4"), (5, 6, "5–6"), (7, 8, "7–8"), (9, 10, "9–10"), (11, 99, "11+"))


def score(c):
    return sum(x * x for x in c) + 7 * min(c)


def gain(counts, symbol):
    after = list(counts)
    after[symbol] += 1
    return score(after) - score(counts)


def instead_kind(d):
    """What a scientist took in Age III instead of an affordable green."""
    if d["kind"] != "build":
        return d["kind"]
    if pb.NAME[d["card"]] == "Scientists Guild":
        return "Scientists Guild"
    return pb.COLOUR[d["card"]]


for n in (3, 5, 7):
    S = pb.load(n)
    instead = Counter()
    styles = dict(zip(map(id, S), pb.assign_styles(S)))
    took = Counter(); seen = Counter()
    for s in S:
        group = "scientists" if styles[id(s)] == "Scientist" else "others"
        for d in s["decisions"]:
            greens = [c for c in d["builds"] if pb.NAME[c] in SYMBOL]
            if not greens:
                continue
            counts = d["me"]["science"]
            best = max(gain(counts, SYMBOL[pb.NAME[c]]) for c in greens)
            label = next(name for lo, hi, name in BUCKETS if lo <= best <= hi)
            key = (group, d["age"], label)
            seen[key] += 1
            took[key] += d["kind"] == "build" and pb.NAME[d["card"]] in SYMBOL
            if group == "scientists" and d["age"] == "III" and not (d["kind"] == "build" and pb.NAME[d["card"]] in SYMBOL):
                instead[instead_kind(d)] += 1
    total = sum(instead.values())
    F.add("scientists.III.instead", {k: v / total for k, v in instead.items()}, n)
    print(f"  scientists passing an affordable green in Age III take: " + ", ".join(f"{k} {v / total:.0%}" for k, v in instead.most_common()))
    print(f"== {n}p: P(build a green | the best affordable green is worth X points now)")
    for group in ("scientists", "others"):
        for age in pb.AGES:
            for _, _, name in BUCKETS:
                F.add(f"{group}.{age}.{name}", took[group, age, name] / seen[group, age, name] if seen[group, age, name] >= 80 else None, n)
            cells = [f"{name}: {took[group, age, name] / seen[group, age, name]:.0%}" if seen[group, age, name] >= 80 else f"{name}: —" for _, _, name in BUCKETS]
            print(f"  {group:10s} Age {age:3s} " + "  ".join(cells))
F.save()
