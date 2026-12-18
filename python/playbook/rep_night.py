"""Per count: Day vs Night sides, and y5 against weaker fields (collect.py data). usage: rep_night.py

Saves per count, with wins as the share of seats that finished first:
night.{day|night}.points, night.{sides}.{style}.share / wins / points,
night.{sides}.board.{board}.wins / points / science, and for each weaker field
vs.{opp}.wins / points, vs.{opp}.{style}.share / wins / points, vs.{opp}.guild.{card} (share of y5 seats
that built it) and vs.{opp}.field.science / greens (the opponents' scientist share and greens per seat).
"""
import os

import numpy as np

import analyze as A
from facts import Facts

STYLES = ("Scientist", "Guild builder", "Civic soldier", "Merchant soldier")
OPPONENTS = ("self", "tuned", "heuristic", "greedy", "champion")
GUILDS = ("Magistrates Guild", "Philosophers Guild", "Decorators Guild")


def style(s):
    c = s["colours"]
    if c["green"] >= 4:
        return "Scientist"
    if c["purple"] >= 2:
        return "Guild builder"
    if c["blue"] >= c["yellow"]:
        return "Civic soldier"
    return "Merchant soldier"


def wins(seats):
    return float(np.mean([s["rank"] == 1 for s in seats]))


def add_styles(facts, prefix, seats, n):
    out = []
    for st in STYLES:
        g = [s for s in seats if style(s) == st]
        facts.add(f"{prefix}.{st}.share", len(g) / len(seats), n)
        facts.add(f"{prefix}.{st}.wins", wins(g), n)
        facts.add(f"{prefix}.{st}.points", A.pts(g), n)
        out.append(f"{st} {len(g) / len(seats):.0%} ({wins(g):.0%}, {A.pts(g):.1f})")
    return "; ".join(out)


def add_boards(facts, prefix, seats, n):
    out = []
    for i, b in enumerate(A.BOARDS):
        g = [s for s in seats if s["wonder"] // 2 == i]
        science = sum(s["colours"]["green"] >= 4 for s in g) / len(g)
        facts.add(f"{prefix}.board.{b}.wins", wins(g), n)
        facts.add(f"{prefix}.board.{b}.points", A.pts(g), n)
        facts.add(f"{prefix}.board.{b}.science", science, n)
        out.append(f"{b} {wins(g):.0%}/{A.pts(g):.1f}/sci {science:.0%}")
    return ", ".join(out)


def main():
    facts = Facts("night")
    vs = Facts("vs")
    for n in range(3, 8):
        print(f"######## {n}p (style: share (wins, points))")
        for sides in ("day", "night"):
            S = A.load(n, sides, "self")
            facts.add(f"{sides}.points", A.pts(S), n)
            print(f"  {sides}: {len(S) // n} deals, mean {A.pts(S):.1f} pts | {add_styles(facts, sides, S, n)}")
            print(f"    boards wins/pts/science share: {add_boards(facts, sides, S, n)}")
        for opp in OPPONENTS:
            path = f"{A.T}/c-{n}-day-{opp}.pkl.gz"
            if not os.path.exists(path):
                continue
            report_field(vs, opp, A.load(n, "day", opp), n)
    facts.save()
    vs.save()


def report_field(facts, opp, S, n):
    """y5's seats against one field: result, styles, guilds, and how much science the opponents play."""
    mine = S if opp == "self" else [s for s in S if s.get("y5")]
    field = S if opp == "self" else [s for s in S if not s.get("y5")]
    facts.add(f"{opp}.wins", wins(mine), n)
    facts.add(f"{opp}.points", A.pts(mine), n)
    line = add_styles(facts, opp, mine, n)
    for card in GUILDS:
        facts.add(f"{opp}.guild.{card}", float(np.mean([card in s["built"] for s in mine])), n)
    science = float(np.mean([s["colours"]["green"] >= 4 for s in field]))
    greens = float(np.mean([s["colours"]["green"] for s in field]))
    facts.add(f"{opp}.field.science", science, n)
    facts.add(f"{opp}.field.greens", greens, n)
    guilds = ", ".join(f"{c.split()[0]} {np.mean([c in s['built'] for s in mine]):.0%}" for c in GUILDS)
    print(f"  y5 vs {opp}: {len(mine)} seats, wins {wins(mine):.0%}, {A.pts(mine):.1f} pts | {line}")
    print(f"    guilds built: {guilds} | opponents: scientists {science:.0%}, greens {greens:.1f}")


if __name__ == "__main__":
    main()
