"""Adjacent seats that both hold a double after Age I: which lanes the pair takes, and how the pair and the outer seats do (collect.py data, via analyze.py)."""
from collections import defaultdict

import numpy as np

import analyze as A
import facts


def wins(seats):
    return float(np.mean([s["rank"] == 1 for s in seats])) if seats else None


def main():
    F = facts.Facts("pairs")
    for n in range(3, 8):
        report(F, n, A.tables(A.load(n, "day", "self")))
    F.save()


def report(F, n, T):
    groups = defaultdict(list)  # (lane, lane) -> list of (seat a, seat b, outer seats)
    for t in T.values():
        for p in range(n):
            a, b = t[p], t[(p + 1) % n]
            if not (A.dbl(a) > 0 and A.dbl(b) > 0):
                continue
            key = tuple(sorted((A.lane(a), A.lane(b))))
            # The seats flanking the pair: at 3p one seat touches both.
            outer = [t[(p - 1) % n], t[(p + 2) % n]] if n > 3 else [t[(p + 2) % n]]
            groups[key].append((a, b, outer))
    total = sum(len(v) for v in groups.values())
    F.add("deals", len(T), n)
    F.add("both_military.share", len(groups[("military", "military")]) / total, n)
    print(f"== {n}p: {total} adjacent double pairs; " + ", ".join(f"{'+'.join(k)} {len(v)/total:.0%}" for k, v in sorted(groups.items(), key=lambda kv: -len(kv[1]))))
    for key in (("military", "military"), ("military", "science")):
        g = groups[key]
        name = "+".join(key)
        pair = [s for a, b, _ in g for s in (a, b)]
        outer = [o for _, _, os in g for o in os]
        osci = [o for o in outer if A.lane(o) == "science"]
        F.add(f"{name}.wins", wins(pair), n)
        F.add(f"{name}.points", np.mean([s["total"] for s in pair]), n)
        F.add(f"{name}.military", np.mean([s["points"]["military"] for s in pair]), n)
        F.add(f"{name}.outer_science.share", len(osci) / len(outer), n)
        F.add(f"{name}.outer_science.wins", wins(osci), n)
        print(f"  pair {name}: n={len(g)} pair wins {wins(pair):.0%} pts {np.mean([s['total'] for s in pair]):.1f} "
              f"milpts {np.mean([s['points']['military'] for s in pair]):+.1f} | outer seats science {len(osci)/len(outer):.0%}, "
              f"outer wins {wins(outer):.0%}, outer scientist wins {wins(osci):.0%} pts {np.mean([o['total'] for o in osci]):.1f}")
        if key == ("military", "military"):
            shields = np.mean([s["strength"]["III"] for s in pair])
            gap = np.mean([abs(a["strength"]["III"] - b["strength"]["III"]) for a, b, _ in g])
            F.add("military+military.shields_III", shields, n)
            F.add("military+military.shield_gap_III", gap, n)
            print(f"    shields Age III: {shields:.1f} each, gap {gap:.1f}")
    scientists = [s for t in T.values() for s in t if A.lane(s) == "science"]
    F.add("scientists.wins", wins(scientists), n)
    print(f"  all scientists wins {wins(scientists):.0%}")


if __name__ == "__main__":
    main()
