"""Card priorities: take rate when buildable, Bradley-Terry strength over the other buildable cards,
first picks, and what gets discarded or buried. usage: rep_cards.py N [N...]"""
import sys
from collections import Counter, defaultdict

import numpy as np

import facts
import pb

ITERATIONS_MAX = 200
APPEARANCES_MIN = 40


def bradley_terry(decisions):
    """MM fit; each build decision means the chosen card beat every other buildable card."""
    wins = Counter()
    pairs = Counter()
    for chosen, others in decisions:
        wins[chosen] += 1
        for o in others:
            pairs[frozenset((chosen, o))] += 1
    cards = {c for p in pairs for c in p}
    seen = Counter()
    for p, k in pairs.items():
        for c in p:
            seen[c] += k
    cards = [c for c in cards if seen[c] >= APPEARANCES_MIN]
    index = {c: i for i, c in enumerate(cards)}
    p = np.ones(len(cards))
    for _ in range(ITERATIONS_MAX):
        denom = np.zeros(len(cards))
        for pair, k in pairs.items():
            a, b = tuple(pair)
            if a in index and b in index:
                i, j = index[a], index[b]
                denom[i] += k / (p[i] + p[j])
                denom[j] += k / (p[i] + p[j])
        new = np.array([(wins[c] + 0.5) / max(denom[i], 1e-9) for c, i in index.items()])
        new /= np.exp(np.mean(np.log(new)))
        if np.allclose(new, p, rtol=1e-4):
            p = new
            break
        p = new
    return {c: p[index[c]] for c in cards}, seen


def main():
    F = facts.Facts("cards")
    for n in map(int, sys.argv[1:]):
        report(F, n)
    F.save()


def report(F, n):
    if True:
        S = pb.load(n)
        print(f"\n######## {n}p")
        for age in pb.AGES:
            for lane_filter in ("all", "science", "military"):
                decs = []
                taken, offered = Counter(), Counter()
                for s in S:
                    if lane_filter != "all" and pb.lane(s) != lane_filter:
                        continue
                    for d in s["decisions"]:
                        if d["age"] != age:
                            continue
                        for c in d["builds"]:
                            offered[pb.NAME[c]] += 1
                        if d["kind"] == "build":
                            taken[pb.NAME[d["card"]]] += 1
                            others = [pb.NAME[c] for c in d["builds"] if c != d["card"]]
                            decs.append((pb.NAME[d["card"]], others))
                strength, seen = bradley_terry(decs)
                ranked = sorted(strength, key=lambda c: -strength[c])
                F.add(f"{age}.{lane_filter}.ranked", ranked, n)
                F.add(f"{age}.{lane_filter}.take", {c: taken[c] / offered[c] for c in ranked}, n)
                print(f"\n## Age {age}, {lane_filter} seats: Bradley-Terry strength (take rate when buildable)")
                print("  " + "; ".join(f"{c} {strength[c]:.2f} ({taken[c] / offered[c]:.0%})" for c in ranked))
        # First picks per age and what the last card of each age does.
        for age in pb.AGES:
            first = Counter()
            last = Counter()
            for s in S:
                ds = [d for d in s["decisions"] if d["age"] == age]
                d0 = ds[0]
                first[pb.NAME[d0["card"]] if d0["kind"] == "build" else d0["kind"]] += 1
                dl = ds[-1]
                last[dl["kind"]] += 1
            F.add(f"{age}.first", {c: v / len(S) for c, v in first.items()}, n)
            F.add(f"{age}.last", {c: v / len(S) for c, v in last.items()}, n)
            print(f"\n## Age {age} first pick: " + ", ".join(f"{c} {v / len(S):.0%}" for c, v in first.most_common(12)))
            print(f"   Age {age} final pick: " + ", ".join(f"{c} {v / len(S):.0%}" for c, v in last.most_common()))
        buried = defaultdict(Counter)
        for s in S:
            for d in s["decisions"]:
                if d["kind"] in ("wonder", "discard"):
                    buried[(d["age"], d["kind"])][pb.COLOUR[d["card"]]] += 1
        for k, c in sorted(buried.items()):
            tot = sum(c.values())
            F.add(f"buried.{k[0]}.{k[1]}", {x: v / tot for x, v in c.items()}, n)
            print(f"   buried for {k[1]} in Age {k[0]} ({tot / len(S):.2f} per seat): " + ", ".join(f"{x} {v / tot:.0%}" for x, v in c.most_common()))


if __name__ == "__main__":
    main()
