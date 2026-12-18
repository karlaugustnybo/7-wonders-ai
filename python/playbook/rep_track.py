"""On-track checkpoints: winners' state after Age I and II per style, vs the rest. usage: rep_track.py N [N...]"""
import sys

import numpy as np

import facts
import pb

FIELDS = ("cards", "brown+grey", "green", "red", "blue", "yellow", "stages", "shields", "coins")


def snap_row(snap):
    c = snap["colours"]
    return {
        "cards": sum(c.values()),
        "brown+grey": c.get("brown", 0) + c.get("grey", 0),
        "green": c.get("green", 0), "red": c.get("red", 0), "blue": c.get("blue", 0),
        "yellow": c.get("yellow", 0), "stages": snap["stages"],
        "shields": snap["shields"], "coins": snap["coins"],
    }


def main():
    F = facts.Facts("track")
    for n in map(int, sys.argv[1:]):
        report(F, n, pb.load(n))
    F.save()


def report(F, n, S):
    styles = pb.assign_styles(S)
    print(f"######## {n}p on-track checkpoints (winners / rest)")
    for st in pb.STYLE_NAMES:
        seats = [s for s, x in zip(S, styles) if x == st]
        for age in ("I", "II"):
            rows = [(pb.win(s), snap_row(pb.state_after(s, age)[0])) for s in seats]
            w = [r for k, r in rows if k == 1]
            o = [r for k, r in rows if k == 0]
            cells = []
            for f in FIELDS:
                F.add(f"{st}.{age}.{f}.winners", np.mean([r[f] for r in w]), n)
                F.add(f"{st}.{age}.{f}.rest", np.mean([r[f] for r in o]), n)
                cells.append(f"{f} {np.mean([r[f] for r in w]):.1f}/{np.mean([r[f] for r in o]):.1f}")
            print(f"  {st:16s} after Age {age:2s}: " + ", ".join(cells))


if __name__ == "__main__":
    main()
