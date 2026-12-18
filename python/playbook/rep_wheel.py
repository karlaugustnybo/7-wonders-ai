"""Wheeling: which cards survive a lap round the table (3-5p, where a hand comes back)."""
from collections import Counter, defaultdict

import numpy as np

import facts
import pb

F = facts.Facts("wheel")

for n in (3, 4, 5):
    S = pb.load(n)
    seen = Counter(); kept = Counter()          # by (age, colour)
    seen_card = Counter(); kept_card = Counter()  # by card name (all ages)
    deferred = Counter(); returns = Counter()   # return-pick builds that were affordable at first sight
    first_take = Counter(); first_count = Counter()
    bad = 0
    for s in S:
        by_turn = {(d["age"], d["turn"]): d for d in s["decisions"]}
        for (age, t), d in by_turn.items():
            back = by_turn.get((age, t + n))
            if back is None:
                continue
            left = Counter(d["hand"]); left[d["card"]] -= 1
            later = Counter(back["hand"])
            if any(later[c] > left[c] for c in later):
                bad += 1
                continue
            for c, k in left.items():
                for j in range(k):
                    col = pb.COLOUR[c]
                    seen[age, col] += 1; seen_card[c] += 1
                    if j < later[c]:
                        kept[age, col] += 1; kept_card[c] += 1
            if back["kind"] == "build":
                returns[age] += 1
                if back["card"] in d["builds"] and back["card"] != d["card"]:
                    deferred[age] += 1
    print(f"== {n}p (hand mismatches skipped: {bad})")
    print("survival of a passed card over one lap, by colour (Age I / II / III):")
    for col in pb.COLOURS:
        cells = [f"{kept[a, col] / seen[a, col]:.0%}" if seen[a, col] >= 200 else "—" for a in pb.AGES]
        for a in pb.AGES:
            F.add(f"{a}.{col}", kept[a, col] / seen[a, col] if seen[a, col] >= 200 else None, n)
        print(f"  {col:7s} " + " / ".join(cells))
    tot = {a: sum(kept[a, c] for c in pb.COLOURS) / max(1, sum(seen[a, c] for c in pb.COLOURS)) for a in pb.AGES}
    F.add("all", tot["I"], n)
    print("  all     " + " / ".join(f"{tot[a]:.0%}" for a in pb.AGES))
    for a in pb.AGES:
        F.add(f"deferred.{a}", deferred[a] / returns[a], n)
    print("return-pick builds that y5 could already afford the first time it saw them:",
          " / ".join(f"{deferred[a] / returns[a]:.0%}" if returns[a] else "—" for a in pb.AGES))
    rates = {c: kept_card[c] / seen_card[c] for c in seen_card if seen_card[c] >= 300}
    order = sorted(rates, key=rates.get)
    # Copies of a card (higher player counts add some) share one name, so the facts pool them.
    seen_name, kept_name = Counter(), Counter()
    for c in seen_card:
        seen_name[pb.NAME[c]] += seen_card[c]
        kept_name[pb.NAME[c]] += kept_card[c]
    for name, k in seen_name.items():
        if k >= 300:
            F.add(f"card.{name}", kept_name[name] / k, n)
    print("most often taken (lowest survival):", ", ".join(f"{pb.NAME[c]} {rates[c]:.0%}" for c in order[:8]))
    print("most often left (highest survival):", ", ".join(f"{pb.NAME[c]} {rates[c]:.0%}" for c in order[-8:][::-1]))
F.save()
