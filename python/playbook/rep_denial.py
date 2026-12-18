"""Denial: does y5 take or bury the cards the seat it passes to needs? usage: rep_denial.py N [N...]"""
import sys
from collections import Counter

import numpy as np

import facts
import pb


def receiver_offsets(T, n):
    """Find the pass direction per age from the hands: the seat whose next hand is my hand minus my card."""
    votes = {a: Counter() for a in pb.AGES}
    for table in list(T.values())[:200]:
        for s in table:
            ds = {(d["age"], d["turn"]): d for d in s["decisions"]}
            for (age, turn), d in ds.items():
                left = Counter(d["hand"])
                left[d["card"]] -= 1
                left = +left
                for off in (1, n - 1):
                    r = table[(s["seat"] + off) % n]
                    nd = next((x for x in r["decisions"] if x["age"] == age and x["turn"] == turn + 1), None)
                    if nd is not None and Counter(nd["hand"]) == left:
                        votes[age][off] += 1
    return {a: votes[a].most_common(1)[0][0] for a in pb.AGES}


def main():
    F = facts.Facts("denial")
    for n in map(int, sys.argv[1:]):
        report(F, n, pb.load(n))
    F.save()


def report(F, n, S):
    T = pb.tables(S)
    off = receiver_offsets(T, n)
    print(f"######## {n}p denial (pass offset per age {off})")
    lane = {(s["deal"], s["seat"]): pb.lane(s) for s in S}
    # 1) Non-scientists: build a green when one is buildable, by the receiver's final lane.
    # 2) Buried (stage/discard) card colour when the hand holds a green, by the receiver's lane.
    for age in pb.AGES:
        built = {True: [], False: []}
        buried = {True: [], False: []}
        for s in S:
            if lane[(s["deal"], s["seat"])] == "science":
                continue
            r_sci = lane[(s["deal"], (s["seat"] + off[age]) % n)] == "science"
            for d in s["decisions"]:
                if d["age"] != age or len(d["hand"]) <= 1:
                    continue
                if any(pb.COLOUR[c] == "green" for c in d["builds"]):
                    built[r_sci].append(d["kind"] == "build" and pb.COLOUR[d["card"]] == "green")
                if d["kind"] in ("wonder", "discard") and any(pb.COLOUR[c] == "green" for c in d["hand"]):
                    buried[r_sci].append(pb.COLOUR[d["card"]] == "green")
        for receiver, key in ((True, "scientist"), (False, "other")):
            F.add(f"{age}.builds_green.{key}", np.mean(built[receiver]), n)
            F.add(f"{age}.buries_green.{key}", np.mean(buried[receiver]), n)
            F.add(f"{age}.buries_green.{key}.cases", len(buried[receiver]), n)
        print(f"  Age {age}: non-scientist builds an affordable green: receiver scientist {np.mean(built[True]):.0%} (n={len(built[True])}) vs not {np.mean(built[False]):.0%} (n={len(built[False])})")
        print(f"          buries a green (stage/discard, hand holds one): receiver scientist {np.mean(buried[True]):.0%} (n={len(buried[True])}) vs not {np.mean(buried[False]):.0%} (n={len(buried[False])})")
    # 3) Age III guilds and reds: soldiers bury reds when the receiver is a soldier?
    for age in ("III",):
        buried = {True: [], False: []}
        for s in S:
            r_mil = lane[(s["deal"], (s["seat"] + off[age]) % n)] == "military"
            for d in s["decisions"]:
                if d["age"] == age and d["kind"] in ("wonder", "discard") and any(pb.COLOUR[c] == "red" for c in d["hand"]):
                    buried[r_mil].append(pb.COLOUR[d["card"]] == "red")
        F.add("III.buries_red.soldier", np.mean(buried[True]), n)
        F.add("III.buries_red.other", np.mean(buried[False]), n)
        print(f"  Age III buries a red (hand holds one): receiver soldier {np.mean(buried[True]):.0%} (n={len(buried[True])}) vs not {np.mean(buried[False]):.0%} (n={len(buried[False])})")


if __name__ == "__main__":
    main()
