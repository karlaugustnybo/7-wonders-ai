"""Stage timing: P(stage | a stage is buildable) by age and pick, by stage price, per style. usage: rep_stage.py N [N...]"""
import sys
from collections import defaultdict

import numpy as np

import facts
import pb


def main():
    F = facts.Facts("stage")
    for n in map(int, sys.argv[1:]):
        report(F, n)
    F.save()


def report(F, n):
    S = pb.load(n)
    styles = pb.assign_styles(S)
    print(f"######## {n}p P(stage | stage buildable)")
    by_turn = defaultdict(list)
    by_price = defaultdict(list)
    by_style = defaultdict(list)
    by_left = defaultdict(list)
    for s, st in zip(S, styles):
        for d in s["decisions"]:
            if d["stage"] is None:
                continue
            took = d["kind"] == "wonder"
            by_turn[(d["age"], d["turn"])].append(took)
            by_price[(d["age"], min(d["stage"], 4))].append(took)
            by_style[(d["age"], st)].append(took)
            by_left[(d["age"], d["me"]["stages"])].append(took)
    for a in pb.AGES:
        turns = sorted(t for (x, t) in by_turn if x == a)
        for t in turns:
            F.add(f"{a}.pick{t}", np.mean(by_turn[(a, t)]), n)
        for p in range(5):
            F.add(f"{a}.price{p}", np.mean(by_price[(a, p)]) if len(by_price[(a, p)]) >= 50 else None, n)
        for k in range(4):
            F.add(f"{a}.built{k}", np.mean(by_left[(a, k)]) if len(by_left[(a, k)]) >= 50 else None, n)
        print(f"  Age {a} by pick: " + ", ".join(f"{t}: {np.mean(by_turn[(a, t)]):.0%}" for t in turns))
        print(f"  Age {a} by coins to neighbours: " + ", ".join(
            f"{p}{'+' if p == 4 else ''}: {np.mean(by_price[(a, p)]):.0%} (n={len(by_price[(a, p)])})"
            for p in range(5) if len(by_price[(a, p)]) >= 50))
        print(f"  Age {a} by stages already built: " + ", ".join(
            f"{k}: {np.mean(by_left[(a, k)]):.0%}" for k in range(4) if len(by_left[(a, k)]) >= 50))
        print(f"  Age {a} by style: " + ", ".join(f"{st}: {np.mean(by_style[(a, st)]):.0%}" for st in pb.STYLE_NAMES))


if __name__ == "__main__":
    main()
