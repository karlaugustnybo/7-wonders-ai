"""Turn-by-turn script per style: what each pick of each age usually is, and when stages happen.
usage: rep_script.py N"""
import sys
from collections import Counter, defaultdict

import pb


def move(d):
    if d["kind"] == "build":
        return pb.COLOUR[d["card"]]
    return "stage" if d["kind"] == "wonder" else "discard"


def main():
    n = int(sys.argv[1])
    S = pb.load(n)
    styles = pb.assign_styles(S)
    by = defaultdict(list)
    for s, st in zip(S, styles):
        by[st].append(s)
    print(f"######## {n}p turn-by-turn script (share of seats; top moves per pick)")
    for st in pb.STYLE_NAMES:
        g = by[st]
        print(f"\n## {st} ({len(g) / len(S):.0%} of seats, rel {pb.rel(g):.2f}, {pb.pts(g):.1f} pts)")
        for age in pb.AGES:
            cells = []
            for turn in range(1, 7):
                c = Counter(move(d) for s in g for d in s["decisions"] if d["age"] == age and d["turn"] == turn)
                tot = sum(c.values()) or 1
                cells.append(f"{turn}: " + " ".join(f"{k} {v / tot:.0%}" for k, v in c.most_common(2)))
            print(f"  Age {age:3}| " + " | ".join(cells))
        # Most common exact card per pick in Age I (opening script).
        for age in pb.AGES:
            cells = []
            for turn in range(1, 7):
                c = Counter(pb.NAME[d["card"]] if d["kind"] == "build" else d["kind"] for s in g for d in s["decisions"] if d["age"] == age and d["turn"] == turn)
                tot = sum(c.values()) or 1
                cells.append(f"{turn}: " + ", ".join(f"{k} {v / tot:.0%}" for k, v in c.most_common(3)))
            print(f"  cards Age {age:3}| " + " | ".join(cells))
    # Winners vs losers within a style: the per-age colour count gap.
    print("\n## Winners minus non-winners within each style: builds per age by colour (+ means winners build more)")
    for st in pb.STYLE_NAMES:
        g = by[st]
        w = [s for s in g if s["rank"] == 1]
        l = [s for s in g if s["rank"] != 1]
        if len(w) < 30:
            continue
        line = []
        for age in pb.AGES:
            parts = []
            for col in pb.COLOURS + ("stage", "discard"):
                a = sum(move(d) == col for s in w for d in s["decisions"] if d["age"] == age) / len(w)
                b = sum(move(d) == col for s in l for d in s["decisions"] if d["age"] == age) / len(l)
                if abs(a - b) >= 0.15:
                    parts.append(f"{col} {a - b:+.1f}")
            line.append(f"Age {age}: " + (", ".join(parts) or "-"))
        print(f"  {st}: " + " | ".join(line))
        # Final-state gaps that matter.
        def avg(group, f):
            return sum(f(s) for s in group) / len(group)
        print(f"     winners: coins {avg(w, lambda s: s['final']['coins']):.1f} vs {avg(l, lambda s: s['final']['coins']):.1f}, "
              f"shields {avg(w, lambda s: s['final']['shields']):.1f} vs {avg(l, lambda s: s['final']['shields']):.1f}, "
              f"stages {avg(w, lambda s: s['final']['stages']):.2f} vs {avg(l, lambda s: s['final']['stages']):.2f}, "
              f"points {avg(w, lambda s: s['total']):.1f} vs {avg(l, lambda s: s['total']):.1f}")


if __name__ == "__main__":
    main()
