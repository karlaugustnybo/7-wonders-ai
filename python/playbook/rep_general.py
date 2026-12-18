"""Lanes, styles, per-age builds per style, economy. usage: rep_general.py N [N...]

Prints the report and saves the numbers the guide quotes as facts "general.*" (facts.py).
Run it over all five counts at once, or the saved facts cover only the counts given.
"""
import sys
from collections import Counter, defaultdict

import numpy as np

import facts
import fmt
import pb

LANES = ("science", "military", "neither")
STAGE_COLUMNS = pb.COLOURS + ("stage", "discard")


def record(F, n, S):
    """Save general.* facts for one count. Seats already carry s["style"]."""
    F.add("deals", len(S) // n, n)
    F.add("points", pb.pts(S), n)
    F.add("seats", len(S), n)
    for ln in LANES:
        g = [s for s in S if pb.lane(s) == ln]
        F.add(f"lane.{ln}.share", len(g) / len(S), n)
        F.add(f"lane.{ln}.wins", pb.wins(g), n)
        F.add(f"lane.{ln}.points", pb.pts(g), n)
    for st in pb.STYLE_NAMES:
        g = [s for s in S if s["style"] == st]
        F.add(f"{st}.share", len(g) / len(S), n)
        F.add(f"{st}.wins", pb.wins(g), n)
        F.add(f"{st}.points", pb.pts(g), n)
        F.add(f"{st}.seats", len(g), n)
        for c in pb.COLOURS:
            F.add(f"{st}.final.{c}", np.mean([pb.colour_count(s["final"], c) for s in g]), n)
        for age in pb.AGES:
            a = per_age(g, age)
            for c in STAGE_COLUMNS + ("bought", "paid"):
                F.add(f"{st}.{age}.{c}", a.get(c, 0.0), n)
    for k in (0, 1, 2):
        gk = [s for s in S if min(pb.doubles(pb.state_after(s, "I")[0]), 2) == k]
        F.add(f"doubles{k}.share", len(gk) / len(S), n)
        for st in pb.STYLE_NAMES:
            g = [s for s in gk if s["style"] == st]
            F.add(f"doubles{k}.{st}.wins", pb.wins(g) if len(g) >= 25 else None, n)


def summarise(F):
    """Tables and cross-count summaries, from the per-count facts already added."""
    V = F.values
    counts = sorted(V["deals"])
    rows = []
    for st in pb.STYLE_NAMES:
        cells = []
        for n in counts:
            best = max(V[f"{x}.wins"][n] for x in pb.STYLE_NAMES)
            win = fmt.bold(fmt.pct(V[f"{st}.wins"][n]), V[f"{st}.wins"][n] == best)
            cells.append(f"{fmt.pct(V[f'{st}.share'][n])}, {win}, {fmt.num(V[f'{st}.points'][n])}")
        rows.append([f"**{st}**: share, wins, points"] + cells)
    rows.append(["lane science / military / neither"] + [" / ".join(f"{V[f'lane.{ln}.share'][n] * 100:.0f}" for ln in LANES) + "%" for n in counts])
    rows.append(["mean points"] + [fmt.num(V["points"][n]) for n in counts])
    F.add("table.styles", fmt.table(fmt.count_header(counts), rows))
    if 5 in counts:
        rows = []
        for st in pb.STYLE_NAMES:
            for age in pb.AGES:
                values = {c: V[f"{st}.{age}.{c}"][5] for c in STAGE_COLUMNS}
                top = max(values, key=values.get)
                cells = [fmt.bold(fmt.num(v), c == top) if v >= 0.05 else "" for c, v in values.items()]
                rows.append([st if age == "I" else "", age] + cells)
        F.add("table.per_age_5p", fmt.table(["Style", "Age", *STAGE_COLUMNS], rows))
        spread = max(abs(V[f"{st}.{age}.{c}"][n] - V[f"{st}.{age}.{c}"][5])
                     for st in pb.STYLE_NAMES for age in pb.AGES for c in STAGE_COLUMNS for n in counts)
        F.add("per_age.spread_max", spread)


def per_age(seats, age):
    """Mean per seat of build colours, stages, discards, chains, paid, coins at end of the age."""
    out = defaultdict(float)
    for s in seats:
        for d in s["decisions"]:
            if d["age"] != age:
                continue
            if d["kind"] == "build":
                out[pb.COLOUR[d["card"]]] += 1
                out["chain"] += d["reason"] == "chain"
                out["paid"] += d["paid_left"] + d["paid_right"]
                out["bought"] += (d["paid_left"] + d["paid_right"]) > 0
                out["left"] += d["paid_left"]
                out["right"] += d["paid_right"]
            elif d["kind"] == "wonder":
                out["stage"] += 1
                out["paid"] += d["paid_left"] + d["paid_right"]
            else:
                out["discard"] += 1
        me, _, _ = pb.state_after(s, age)
        out["coins_end"] += me["coins"]
        out["shields_end"] += me["shields"]
    return {k: v / len(seats) for k, v in out.items()}


def main():
    F = facts.Facts("general")
    for n in map(int, sys.argv[1:]):
        S = pb.load(n)
        styles = pb.assign_styles(S)
        for s, st in zip(S, styles):
            s["style"] = st
        record(F, n, S)
        lanes = Counter(pb.lane(s) for s in S)
        print(f"\n######## {n}p: {len(S) // n} deals, base win {1 / n:.0%}, mean points {pb.pts(S):.1f}")
        print("lanes: " + ", ".join(f"{k} {lanes[k] / len(S):.0%} (rel {pb.rel([s for s in S if pb.lane(s) == k]):.2f}, {pb.pts([s for s in S if pb.lane(s) == k]):.1f})" for k in ("science", "military", "neither")))
        for st in pb.STYLE_NAMES:
            g = [s for s in S if s["style"] == st]
            f = lambda c: np.mean([pb.colour_count(s["final"], c) for s in g])
            P = lambda c: np.mean([s["points"][c] for s in g])
            print(f"\n## {st}: {len(g) / len(S):.0%} of seats, rel {pb.rel(g):.2f}, points {pb.pts(g):.1f} (winners {np.mean([s['total'] for s in g if s['rank'] == 1]):.1f})")
            print("  final cards: " + ", ".join(f"{c} {f(c):.1f}" for c in pb.COLOURS) + f", stages {np.mean([s['final']['stages'] for s in g]):.2f}, coins {np.mean([s['final']['coins'] for s in g]):.1f}")
            print("  points: " + ", ".join(f"{c} {P(c):.1f}" for c in ("civilian", "military", "science", "commercial", "guild", "wonder", "treasury")))
            print("  boards: " + ", ".join(f"{b} {v / len(g):.0%}" for b, v in Counter(pb.board(s) for s in g).most_common()))
            for age in pb.AGES:
                a = per_age(g, age)
                cols = ", ".join(f"{c} {a.get(c, 0):.1f}" for c in pb.COLOURS if a.get(c, 0) >= 0.05)
                print(f"  Age {age:<3}: {cols} | stage {a.get('stage', 0):.2f} discard {a.get('discard', 0):.2f} | chains {a.get('chain', 0):.2f}, bought {a.get('bought', 0):.2f} cards for {a.get('paid', 0):.1f} coins (left {a.get('left', 0):.1f}, right {a.get('right', 0):.1f}) | end coins {a['coins_end']:.1f} shields {a['shields_end']:.1f}")
            top = Counter(pb.NAME[c] for s in g for c in s["final"]["built"]).most_common(16)
            print("  most built: " + ", ".join(f"{c} {v / len(g):.0%}" for c, v in top))
            guilds = Counter(pb.NAME[c] for s in g for c in s["final"]["built"] if pb.COLOUR[c] == "purple").most_common(5)
            print("  guilds: " + ", ".join(f"{c} {v / len(g):.0%}" for c, v in guilds))
        # Styles per table.
        T = pb.tables(S)
        per = Counter()
        for t in T.values():
            c = Counter(s["style"] for s in t)
            per[tuple(c[st] for st in pb.STYLE_NAMES)] += 1
        print("\ntable compositions (Sci, Guild, Civic, Merchant):")
        for k, v in per.most_common(8):
            print(f"  {k}: {v / len(T):.0%}")
        print("\nboard x style share (rel):")
        for b in pb.BOARDS:
            gb = [s for s in S if pb.board(s) == b]
            cells = []
            for st in pb.STYLE_NAMES:
                g = [s for s in gb if s["style"] == st]
                cells.append(f"{st[:8]} {len(g) / len(gb):.0%} ({pb.rel(g):.2f})" if len(g) >= 25 else f"{st[:8]} {len(g) / len(gb):.0%} (-)")
            print(f"  {b:<14} rel {pb.rel(gb):.2f} pts {pb.pts(gb):.1f} | " + " | ".join(cells))
        print("\ndoubles after Age I x style share (rel):")
        for k in (0, 1, 2):
            gk = [s for s in S if (pb.doubles(pb.state_after(s, 'I')[0]) >= 2 if k == 2 else pb.doubles(pb.state_after(s, 'I')[0]) == k)]
            cells = []
            for st in pb.STYLE_NAMES:
                g = [s for s in gk if s["style"] == st]
                cells.append(f"{st[:8]} {len(g) / len(gk):.0%} ({pb.rel(g):.2f})" if len(g) >= 25 else f"{st[:8]} {len(g) / len(gk):.0%} (-)")
            print(f"  {k}{'+' if k == 2 else ' '}: {len(gk) / len(S):.0%} of seats, rel {pb.rel(gk):.2f} | " + " | ".join(cells))
    summarise(F)
    F.save()


if __name__ == "__main__":
    main()
